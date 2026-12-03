"""Acquire pinned CPU ONNX artifacts from their original Hugging Face publishers."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from raglab.datasets.acquisition import atomic_write, checksum, json_bytes

MODELS = {
    "ms-marco-MiniLM-L6-v2": (
        "cross-encoder/ms-marco-MiniLM-L6-v2",
        "9cc09816f0a7a8aaceefa40a3cfbb843c1bfa579",
        "apache-2.0",
    ),
    "bge-small-en-v1.5": (
        "BAAI/bge-small-en-v1.5",
        "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
        "mit",
    ),
    "bge-base-en-v1.5": (
        "BAAI/bge-base-en-v1.5",
        "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a",
        "mit",
    ),
    "e5-base-v2": (
        "intfloat/e5-base-v2",
        "f52bf8ec8c7124536f0efb74aca902b2995e5bcd",
        "mit",
    ),
}


def validate(path: Path, expected: dict) -> str:
    if path.stat().st_size != expected["size"]:
        raise ValueError(f"Unexpected artifact size: {path.name}")
    digest = checksum(path)
    if "lfs" in expected:
        verified = digest == expected["lfs"]["sha256"]
    else:
        data = path.read_bytes()
        verified = (
            hashlib.sha1(
                f"blob {len(data)}\0".encode() + data, usedforsecurity=False
            ).hexdigest()
            == expected["blobId"]
        )
    if not verified:
        raise ValueError(f"Artifact checksum mismatch: {path.name}")
    return digest


def acquire(name: str) -> dict:
    repo, revision, license_id = MODELS[name]
    directory = Path("models") / name
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / "manifest.json"
    try:
        cached = json.loads(manifest_path.read_bytes())
        if (
            (cached["repository"], cached["revision"], cached["license"])
            == (repo, revision, license_id)
            and set(cached["sha256"])
            == {"model.onnx", "tokenizer.json", "MODEL_CARD.md"}
            and all(
                checksum(directory / file) == digest
                for file, digest in cached["sha256"].items()
            )
        ):
            return cached
    except (OSError, KeyError, TypeError, ValueError):
        pass
    with httpx.Client(timeout=45, follow_redirects=True) as client:
        url = f"https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true"
        response = client.get(url)
        response.raise_for_status()
        info = response.json()
        if (
            info["sha"] != revision
            or info.get("cardData", {}).get("license") != license_id
        ):
            raise ValueError(f"Unexpected revision or license for {repo}")
        metadata = {item["rfilename"]: item for item in info["siblings"]}
        hashes = {}
        for remote, filename in (
            ("onnx/model.onnx", "model.onnx"),
            ("tokenizer.json", "tokenizer.json"),
            ("README.md", "MODEL_CARD.md"),
        ):
            path = directory / filename
            expected = metadata[remote]
            try:
                digest = validate(path, expected)
            except (OSError, ValueError):
                partial = path.with_suffix(path.suffix + ".partial")
                try:
                    digest = validate(partial, expected)
                except (OSError, ValueError):
                    size = partial.stat().st_size if partial.is_file() else 0
                    offset = size if 0 < size < expected["size"] else 0
                    headers = {"Range": f"bytes={offset}-"} if offset else {}
                    with client.stream(
                        "GET",
                        f"https://huggingface.co/{repo}/resolve/{revision}/{remote}?download=true",
                        headers=headers,
                    ) as download:
                        download.raise_for_status()
                        append = bool(offset and download.status_code == 206)
                        if append and not download.headers.get(
                            "Content-Range", ""
                        ).startswith(f"bytes {offset}-"):
                            raise ValueError(
                                f"Unexpected partial response for {filename}"
                            )
                        with partial.open("ab" if append else "wb") as stream:
                            for block in download.iter_bytes():
                                stream.write(block)
                    digest = validate(partial, expected)
                partial.replace(path)
            hashes[filename] = digest
    manifest = {
        "repository": repo,
        "revision": revision,
        "license": license_id,
        "sha256": hashes,
    }
    atomic_write(manifest_path, json_bytes(manifest))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", choices=MODELS)
    args = parser.parse_args()
    failures = {}
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = {
            name: executor.submit(acquire, name) for name in dict.fromkeys(args.models)
        }
        for name, future in futures.items():
            try:
                print(json.dumps({name: future.result()}), flush=True)
            except (OSError, KeyError, ValueError, httpx.HTTPError) as exc:
                failures[name] = str(exc)
    if failures:
        parser.exit(1, json.dumps(failures) + "\n")


if __name__ == "__main__":
    main()
