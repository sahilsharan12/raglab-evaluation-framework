"""Fetch public artifacts and verify cached bytes against acquisition receipts."""

import json
from datetime import UTC, datetime
from hashlib import file_digest
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep

import httpx

DATASETS = ("squad", "hotpotqa", "ragbench")


def checksum(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def json_bytes(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n").encode(
        "utf-8"
    )


def atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            with stream:
                stream.write(data)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def source_paths(root: Path, name: str, limit: int) -> tuple[dict, Path, Path]:
    if name not in DATASETS:
        raise ValueError(f"Unknown public dataset: {name}")
    if not 1 <= limit <= 100:
        raise ValueError("Acquisition limit must be between 1 and 100")
    catalog = json.loads((root / "manifests/sources.json").read_bytes())
    source = catalog[name]
    filename = source["filename"].format(limit=limit)
    return (
        source,
        root / "raw" / name / filename,
        root / "manifests/cache" / name / f"{filename}.json",
    )


def verified_download(root: Path, name: str, limit: int) -> tuple[Path, dict]:
    source, path, manifest = source_paths(root, name, limit)
    with manifest.open(encoding="utf-8") as stream:
        receipt = json.load(stream)
    urls = [url.format(limit=limit) for url in source["urls"]]
    if (
        receipt["dataset"] != name
        or receipt["version"] != source["version"]
        or receipt["url"] not in urls
        or receipt["sha256"] != checksum(path)
        or receipt["bytes"] != path.stat().st_size
        or receipt["sha256"] != source.get("sha256", receipt["sha256"])
    ):
        raise ValueError(f"Cached download verification failed: {path}")
    return path, receipt


def _check_revision(client: httpx.Client, source: dict) -> None:
    if "revision_url" in source:
        response = client.get(source["revision_url"])
        response.raise_for_status()
        if response.json().get("sha") != source["version"]:
            raise ValueError(
                "RAGBench revision changed. Review and update the source manifest."
            )


def acquire(
    client: httpx.Client,
    root: Path,
    name: str,
    *,
    limit: int = 12,
    offline: bool = False,
    attempts: int = 3,
) -> tuple[Path, dict]:
    if attempts < 1:
        raise ValueError("At least one download attempt is required")
    source, target, manifest = source_paths(root, name, limit)
    try:
        return verified_download(root, name, limit)
    except (FileNotFoundError, KeyError, ValueError) as exc:
        if offline:
            raise ValueError(f"No verified offline artifact for {name}: {exc}") from exc

    target.parent.mkdir(parents=True, exist_ok=True)
    failures = []
    for template in source["urls"]:
        url = template.format(limit=limit)
        for attempt in range(attempts):
            try:
                _check_revision(client, source)
                with NamedTemporaryFile(dir=target.parent, delete=False) as stream:
                    temporary = Path(stream.name)
                    try:
                        with stream, client.stream("GET", url) as response:
                            response.raise_for_status()
                            for chunk in response.iter_bytes():
                                stream.write(chunk)
                        payload = json.loads(temporary.read_bytes())
                        if name == "ragbench" and (
                            payload.get("partial")
                            or [row["row_idx"] for row in payload["rows"]]
                            != list(range(limit))
                            or any(
                                row.get("truncated_cells") for row in payload["rows"]
                            )
                        ):
                            raise ValueError(
                                "RAGBench returned incomplete or truncated rows"
                            )
                        _check_revision(client, source)
                        digest = checksum(temporary)
                        if digest != source.get("sha256", digest):
                            raise ValueError(
                                "Download checksum does not match source manifest"
                            )
                        receipt = {
                            "dataset": name,
                            "path": target.relative_to(root).as_posix(),
                            "url": url,
                            "resolved_url": str(response.url.copy_with(query=None))
                            if str(response.url) != url
                            else url,
                            "version": source["version"],
                            "split": source["split"],
                            "license": source["license"],
                            "upstream_license": source.get(
                                "upstream_license", source["license"]
                            ),
                            "sha256": digest,
                            "bytes": temporary.stat().st_size,
                            "acquired_at": datetime.now(UTC).isoformat(),
                        }
                        temporary.replace(target)
                        atomic_write(manifest, json_bytes(receipt))
                        return target, receipt
                    finally:
                        temporary.unlink(missing_ok=True)
            except (httpx.HTTPError, KeyError, ValueError) as exc:
                failures.append(f"{url}: {exc}")
                if attempt + 1 < attempts:
                    sleep(2**attempt)
    raise ValueError(f"Could not acquire {name}: " + " | ".join(failures))
