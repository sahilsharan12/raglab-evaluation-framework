"""Report Hotpot-derived overlap without changing either prepared dataset."""

import argparse
import json
from pathlib import Path

from raglab.datasets.acquisition import (
    atomic_write,
    checksum,
    json_bytes,
    verified_download,
)
from raglab.datasets.prepared import _similar
from raglab.evaluation.geoai import normalized_words, read_jsonl
from raglab.utilities.artifacts import fingerprint


def questions(rows, id_field):
    return [
        (row[id_field], text, set(text.split()))
        for row in rows
        if (text := normalized_words(row["question"]))
    ]


def overlaps(left, right):
    return [
        {"ragbench": a_id, "hotpotqa": b_id, "match": "exact" if a == b else "near"}
        for a_id, a, aa in left
        for b_id, b, bb in right
        if _similar(a, b, aa, bb)
    ]


def load_split(directory: Path):
    manifest = json.loads((directory / "manifest.json").read_bytes())
    expected = manifest.pop("dataset_fingerprint")
    if (
        fingerprint(manifest) != expected
        or checksum(directory / "cases.jsonl") != manifest["files"]["cases.jsonl"]
    ):
        raise ValueError(f"Prepared manifest or cases changed: {directory}")
    manifest["dataset_fingerprint"] = expected
    return manifest


def check(data: Path):
    hotpot_path, hotpot_receipt = verified_download(data, "hotpotqa", 12)
    ragbench_path, ragbench_receipt = verified_download(data, "ragbench", 12)
    hotpot = json.loads(hotpot_path.read_bytes())
    ragbench = [
        record["row"] for record in json.loads(ragbench_path.read_bytes())["rows"]
    ]
    raw_questions = overlaps(questions(ragbench, "id"), questions(hotpot, "_id"))
    hotpot_by_id = {row["_id"]: row for row in hotpot}
    upstream = {
        row["id"]: sorted({title for title, _ in source["supporting_facts"]})
        for row in ragbench
        if (source := hotpot_by_id.get(row["id"]))
        and row["question"] == source["question"]
    }
    prepared = data / "benchmarks/prepared/task005-v1"
    findings = []
    prepared_fingerprints = {}
    for rag_split in ("validation", "held-out"):
        rag_dir = prepared / "ragbench" / rag_split
        rag_manifest = load_split(rag_dir)
        rag_groups = {
            group
            for doc in rag_manifest["documents"].values()
            for group in doc["split_groups"]
        }
        prepared_fingerprints[f"ragbench/{rag_split}"] = rag_manifest[
            "dataset_fingerprint"
        ]
        for hot_split in ("validation", "held-out"):
            hot_dir = prepared / "hotpotqa" / hot_split
            hot_manifest = load_split(hot_dir)
            hot_groups = {
                group
                for doc in hot_manifest["documents"].values()
                for group in doc["split_groups"]
            }
            prepared_fingerprints[f"hotpotqa/{hot_split}"] = hot_manifest[
                "dataset_fingerprint"
            ]
            findings.append(
                {
                    "ragbench_split": rag_split,
                    "hotpotqa_split": hot_split,
                    "questions": overlaps(
                        questions(read_jsonl(rag_dir / "cases.jsonl"), "case_id"),
                        questions(read_jsonl(hot_dir / "cases.jsonl"), "case_id"),
                    ),
                    "shared_source_groups": sorted(rag_groups & hot_groups),
                }
            )
    return {
        "raw_input_sha256": {
            "ragbench": ragbench_receipt["sha256"],
            "hotpotqa": hotpot_receipt["sha256"],
        },
        "raw_question_overlaps": raw_questions,
        "raw_linked_supporting_articles": upstream,
        "prepared_dataset_fingerprints": prepared_fingerprints,
        "prepared_overlaps": findings,
        "cross_split_leakage": any(
            (row["questions"] or row["shared_source_groups"])
            and row["ragbench_split"] != row["hotpotqa_split"]
            for row in findings
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    result = check(args.data_dir)
    atomic_write(
        args.data_dir / "benchmarks/prepared/task006-hotpot-ragbench-overlap.json",
        json_bytes(result),
    )
    print(json_bytes(result).decode(), end="")
    if result["cross_split_leakage"]:
        parser.exit(1, "Cross-split overlap requires explicit dataset review\n")


if __name__ == "__main__":
    main()
