"""Offline DVC stages using the existing development fixture and RAGLab stages."""

import argparse
import json
from pathlib import Path

from raglab.chunking.strategies import chunk_corpus
from raglab.config import ChunkingConfig
from raglab.datasets.acquisition import atomic_write, checksum, json_bytes
from raglab.datasets.prepared import (
    Candidate,
    PassageDocument,
    load_prepared,
    write_split,
)
from raglab.evaluation.geoai import grouped_span_metrics
from raglab.evaluation.retrieval import ranking_metrics
from raglab.experiments.comparison import _challenge
from raglab.ingestion.text import load_text_documents
from raglab.retrieval.local import BM25
from raglab.schemas import Chunk
from raglab.utilities.artifacts import fingerprint

FIXTURE = Path("tests/fixtures/task007_challenge.json")
ROOT = Path("artifacts/task008-dvc")


def _json(path):
    return json.loads(path.read_bytes())


def corpus(root):
    texts = root / "corpus/documents"
    paths = {path for _, paths, _ in _challenge(FIXTURE, texts) for path in paths}
    documents = {path.name: checksum(path) for path in sorted(paths)}
    atomic_write(
        root / "corpus/manifest.json",
        json_bytes(
            {
                "source": FIXTURE.as_posix(),
                "source_sha256": checksum(FIXTURE),
                "documents": documents,
                "corpus_fingerprint": fingerprint(documents),
            }
        ),
    )


def dataset(root):
    corpus_dir = root / "corpus"
    manifest = _json(corpus_dir / "manifest.json")
    if manifest["source_sha256"] != checksum(FIXTURE) or any(
        checksum(corpus_dir / "documents" / name) != digest
        for name, digest in manifest["documents"].items()
    ):
        raise ValueError("Development corpus fingerprint inputs changed")
    candidates = []
    raw = {f"challenge-{row['id']}": row for row in _json(FIXTURE)}
    for case, paths, support in _challenge(FIXTURE, corpus_dir / "documents"):
        by_text = {text: name for name, text in raw[case.case_id]["documents"].items()}
        documents = tuple(
            PassageDocument(path.name, text, by_text[text], frozenset())
            for path in paths
            if (text := path.read_text(encoding="utf-8"))
        )
        candidates.append(Candidate("challenge", case, documents, support))
    write_split(root / "dataset", candidates, dataset="challenge", split="development")


def index(root):
    paths = {path for _, paths, _ in load_prepared(root / "dataset") for path in paths}
    docs = load_text_documents(sorted(paths))
    config = ChunkingConfig()
    chunks = chunk_corpus(docs, config)
    result = {
        "prepared_fingerprint": _json(root / "dataset/manifest.json")[
            "dataset_fingerprint"
        ],
        "chunking": config.model_dump(mode="json"),
        "chunks": [
            chunk.model_dump(mode="json")
            | {
                "metadata": chunk.metadata
                | {"source": Path(chunk.metadata["source"]).name},
            }
            for chunk in chunks
        ],
    }
    atomic_write(root / "index.json", json_bytes(result))


def evaluation(root):
    loaded = _json(root / "index.json")
    if (
        loaded["prepared_fingerprint"]
        != _json(root / "dataset/manifest.json")["dataset_fingerprint"]
    ):
        raise ValueError("Index and prepared dataset fingerprints differ")
    chunks = [Chunk.model_validate(row) for row in loaded["chunks"]]
    rows = []
    for case, paths, support in load_prepared(root / "dataset"):
        scope = {path.name for path in paths}
        retrieved = BM25(
            [chunk for chunk in chunks if chunk.metadata["source"] in scope]
        ).search(case.question, 3)
        spans, groups = [], []
        for group in support.evidence_groups:
            groups.append(list(range(len(spans), len(spans) + len(group))))
            spans.extend(group)
        rows.append(
            {
                "case_id": case.case_id,
                "retrieved": [row.chunk.id for row in retrieved],
                "metrics": ranking_metrics(
                    retrieved, case.expected_source_ids, case.expected_chunk_ids, 3
                )
                | grouped_span_metrics(spans, groups, [row.chunk for row in retrieved]),
            }
        )
    atomic_write(
        root / "evaluation.json",
        json_bytes(
            {
                "evaluation": "offline development retrieval",
                "llm_calls": 0,
                "dataset_fingerprint": loaded["prepared_fingerprint"],
                "cases": rows,
            }
        ),
    )


def snapshot(root):
    """Copy only the allowed retrieval corpus and prepared validation artifacts."""
    frozen = Path("data/benchmarks/prepared/task005-v1")
    clean_path = frozen / "geoai-retrieval-corpus.json"
    clean = _json(clean_path)
    raw = Path("data/processed/geoai/geoai-expanded-task005-v1")
    for row in clean["documents"].values():
        path = (raw / row["path"]).resolve()
        if (
            path.parent != raw.resolve() / "documents"
            or checksum(path) != row["sha256"]
        ):
            raise ValueError(f"Unexpected snapshot corpus file: {path.name}")
        atomic_write(root / "snapshot/corpus" / row["path"], path.read_bytes())
    atomic_write(root / "snapshot/corpus/manifest.json", clean_path.read_bytes())
    for path in (
        Path("data/manifests/sources.json"),
        *Path("data/manifests/geoai").glob("*.json"),
    ):
        atomic_write(root / "snapshot/manifests" / path.name, path.read_bytes())
    for dataset_name in ("geoai", "squad", "hotpotqa", "ragbench"):
        source = frozen / dataset_name / "validation"
        manifest = _json(source / "manifest.json")
        if manifest["split"] != "validation":
            raise ValueError("Snapshot cannot read held-out labels")
        verified = list(load_prepared(source))
        if manifest["cases"] != len(verified):
            raise ValueError("Snapshot expected a verified validation split")
        paths = (
            {item["path"] for item in manifest["documents"].values()}
            | set(manifest["files"])
            | {"manifest.json"}
        )
        for name in sorted(paths):
            atomic_write(
                root / "snapshot/validation" / dataset_name / name,
                (source / name).read_bytes(),
            )


def main():
    stages = {
        "corpus": corpus,
        "dataset": dataset,
        "index": index,
        "evaluation": evaluation,
        "snapshot": snapshot,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=stages)
    args = parser.parse_args()
    stages[args.stage](ROOT)


if __name__ == "__main__":
    main()
