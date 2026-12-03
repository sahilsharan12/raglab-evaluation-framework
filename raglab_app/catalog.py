"""Curated public-facing metadata and approved local retrieval inputs."""

import json
from pathlib import Path
from urllib.parse import urlsplit

from raglab.datasets.acquisition import checksum
from raglab.evaluation.geoai import read_jsonl
from raglab.utilities.artifacts import fingerprint
from raglab_app.contracts import Catalog, Dataset
from raglab_app.settings import Settings, local_path

SAMPLES = {
    "sentinel2.txt": (
        "Sentinel-2",
        "https://sentinels.copernicus.eu/web/sentinel/missions/sentinel-2",
    ),
    "landsat8.txt": ("Landsat 8", "https://www.usgs.gov/landsat-missions/landsat-8"),
    "ndvi.txt": ("NDVI", None),
}
DATASETS = ("geoai", "squad", "hotpotqa", "ragbench")
NOTICE = "RAGBench is derived from HotpotQA. Report their metrics separately."


def read_object(path: Path) -> dict:
    if path.stat().st_size > 12_000_000:
        raise ValueError("Artifact is too large")
    result = json.loads(path.read_bytes())
    if not isinstance(result, dict):
        raise ValueError("Expected an object artifact")
    return result


def safe_url(value: str | None) -> str | None:
    if not value:
        return None
    parsed = urlsplit(value)
    return (
        value
        if parsed.scheme in {"http", "https"}
        and parsed.hostname
        and not parsed.username
        and not parsed.password
        else None
    )


class DataCatalog:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.data = local_path(settings.root, "data")
        self.prepared = local_path(self.data, "benchmarks/prepared/task005-v1")
        self.canonical = local_path(
            self.data, "processed/geoai/geoai-expanded-task005-v1"
        )
        self.geo_manifest = local_path(self.prepared, "geoai-retrieval-corpus.json")

    def retrieval_paths(self, corpus: str) -> list[Path]:
        if corpus == "sample":
            directory = local_path(self.data, "raw/sample")
            paths = [local_path(directory, name) for name in SAMPLES]
            if all(path.is_file() for path in paths):
                return paths
        elif corpus == "geoai" and self.geo_manifest.is_file():
            entries = read_object(self.geo_manifest)["documents"]
            paths = []
            for identifier, row in sorted(entries.items()):
                path = local_path(self.canonical, row["path"])
                if (
                    path.parent != local_path(self.canonical, "documents")
                    or path.suffix != ".txt"
                    or not path.is_file()
                    or checksum(path) != row["sha256"]
                ):
                    raise ValueError(
                        f"GeoAI source failed verification ({identifier[:10]})"
                    )
                paths.append(path)
            if 0 < len(paths) <= 100:
                return paths
        raise ValueError("The selected corpus is unavailable")

    def validation_path(self, name: str) -> Path:
        if name not in DATASETS:
            raise ValueError("Select an approved validation dataset")
        path = local_path(self.prepared, f"{name}/validation")
        if path.name != "validation" or not (path / "manifest.json").is_file():
            raise ValueError("Prepared validation is unavailable")
        manifest = read_object(local_path(path, "manifest.json"))
        if manifest.get("split") != "validation" or manifest.get("dataset") != name:
            raise ValueError("Prepared validation identity mismatch")
        return path

    def sources(self, corpus: str) -> dict[str, dict]:
        if corpus == "sample":
            return {
                name: {"title": title, "url": url, "source": name}
                for name, (title, url) in SAMPLES.items()
            }
        if not self.geo_manifest.is_file():
            return {}
        allowed = read_object(self.geo_manifest)["documents"]
        path = local_path(self.canonical, "metadata.jsonl")
        if not path.is_file():
            return {}
        return {
            row["processed_document_id"]: {
                "title": row.get("title", row["slug"]),
                "url": safe_url(row.get("url")),
                "source": row["slug"],
                "license": row.get("license"),
                "publisher": row.get("attribution"),
            }
            for row in read_jsonl(path)
            if row.get("processed_document_id") in allowed
        }

    def describe(self) -> Catalog:
        corpora = []
        for name, label in (
            ("sample", "Satellite sample"),
            ("geoai", "GeoAI documents"),
        ):
            try:
                paths = self.retrieval_paths(name)
                digest = fingerprint([(path.name, checksum(path)) for path in paths])
                geographic = read_object(self.geo_manifest) if name == "geoai" else {}
                corpora.append(
                    {
                        "id": name,
                        "label": label,
                        "available": True,
                        "documents": len(paths),
                        "fingerprint": geographic.get("corpus_fingerprint", digest),
                        "canonical_documents": geographic.get("canonical_documents"),
                        "rights_excluded": geographic.get("excluded_by_rights_gate"),
                        "sources": list(self.sources(name).values()),
                    }
                )
            except (OSError, ValueError, KeyError):
                corpora.append(
                    {"id": name, "label": label, "available": False, "documents": None}
                )
        datasets = []
        manifest = local_path(self.prepared, "manifest.json")
        counts = read_object(manifest).get("counts", {}) if manifest.is_file() else {}
        source_manifest = local_path(self.data, "manifests/sources.json")
        licenses = read_object(source_manifest) if source_manifest.is_file() else {}
        if local_path(
            self.settings.root, "tests/fixtures/task007_challenge.json"
        ).is_file():
            fixture = local_path(
                self.settings.root, "tests/fixtures/task007_challenge.json"
            )
            rows = json.loads(fixture.read_bytes())
            datasets.append(
                Dataset(
                    id="challenge",
                    counts={"development": len(rows)},
                    fingerprints={"development": checksum(fixture)},
                    corpus_fingerprints={},
                    notice="Synthetic development robustness cases",
                )
            )
        for name in DATASETS:
            row = counts.get(name, {})
            # Aggregate counts and hashes are public metadata. No held-out files are opened.
            datasets.append(
                Dataset(
                    id=name,
                    counts={key: item["cases"] for key, item in row.items()},
                    fingerprints={
                        key: item["dataset_fingerprint"] for key, item in row.items()
                    },
                    corpus_fingerprints={
                        key: item["corpus_fingerprint"] for key, item in row.items()
                    },
                    rights=licenses.get(name, {}).get("license"),
                    notice="Provisional AI-assisted labels. The original 30 development cases are separate."
                    if name == "geoai"
                    else NOTICE
                    if name in {"hotpotqa", "ragbench"}
                    else None,
                )
            )
        return Catalog(corpora=corpora, datasets=datasets)
