"""Build versioned audit artifacts from the saved run and provisional notes."""

import argparse
import csv
import io
import json
from collections import Counter
from pathlib import Path
from statistics import fmean

from raglab.config import ChunkingConfig
from raglab.datasets.acquisition import atomic_write, checksum, json_bytes
from raglab.evaluation.answer_scoring import (
    abstention_scores,
    normalized_exact_match,
    numerical_match,
    token_f1,
)
from raglab.evaluation.geoai import read_jsonl, validate_pilot
from raglab.ingestion.text import load_text_documents

VERSION = "geoai-dev-v1-audit-v1"
INPUTS = (
    "cases.jsonl",
    "case-review.jsonl",
    "dense-results.jsonl",
    "dense-summary.json",
    "manifest.json",
    "pdf-review.json",
)


def _index(rows: list[dict], ids: set[str]) -> dict[str, dict]:
    by_id = {row["case_id"]: row for row in rows}
    if len(by_id) != len(rows) or by_id.keys() != ids:
        raise ValueError("Case IDs must occur exactly once in each audit input")
    return by_id


def audit(dataset: Path, corpus: Path, output: Path) -> dict:
    if output.resolve() == dataset.resolve() or output.resolve().is_relative_to(
        corpus.resolve()
    ):
        raise ValueError(
            "Audit output must be outside the corpus and original dataset directory"
        )
    csv_path = output / "review.csv"
    if csv_path.exists():
        with csv_path.open(encoding="utf-8", newline="") as handle:
            if any(
                row.get("reviewer_decision", "").strip()
                or row.get("review_status") != "provisional"
                for row in csv.DictReader(handle)
            ):
                raise ValueError(
                    "Review CSV has independent edits; preserve it before rebuilding"
                )
    hashes = {name: checksum(dataset / name) for name in INPUTS}
    run = json.loads((dataset / "dense-summary.json").read_bytes())
    cases, paths, verified = validate_pilot(
        corpus,
        dataset / "cases.jsonl",
        dataset / "pdf-review.json",
        ChunkingConfig.model_validate(run["configuration"]["dense"]["chunking"]),
    )
    manifest = json.loads((dataset / "manifest.json").read_bytes())
    if (
        manifest != verified["manifest"]
        or run["dataset_fingerprint"] != manifest["dataset_fingerprint"]
    ):
        raise ValueError(
            "Saved run and audited dataset do not share the verified fingerprint"
        )
    ids = {case.case_id for case in cases}
    saved = _index(read_jsonl(dataset / "dense-results.jsonl"), ids)
    _index(read_jsonl(dataset / "case-review.jsonl"), ids)
    notes_path = output / "assessment-notes.jsonl"
    notes = _index(read_jsonl(notes_path), ids)
    documents = {doc.id: doc for doc in load_text_documents(paths)}
    metadata = {
        row["processed_document_id"]: row
        for row in read_jsonl(corpus / "metadata.jsonl")
        if row["eligibility"] == "eligible"
    }
    rows, scores, corrections = [], [], []
    for case in cases:
        prediction = saved[case.case_id]
        if (
            prediction["question"] != case.question
            or prediction["reference_answer"] != case.reference_answer
        ):
            raise ValueError(f"Saved label or question differs for {case.case_id}")
        note = notes[case.case_id]
        answer = prediction["answer"]
        cited_ids = answer["cited_chunk_ids"] if answer else []
        retrieved = {}
        for result in prediction["retrieved"]:
            chunk = result["chunk"]
            source = documents[chunk["document_id"]]
            start, end = (chunk["metadata"][key] for key in ("start_char", "end_char"))
            if not (
                0 <= start < end <= len(source.text)
                and source.text[start:end] == chunk["text"]
                and chunk["id"] == f"{source.id}:{start}:{end}"
                and chunk["id"] not in retrieved
            ):
                raise ValueError(
                    f"Saved retrieval text differs from canonical text for {case.case_id}"
                )
            retrieved[chunk["id"]] = {
                "chunk_id": chunk["id"],
                "rank": result["rank"],
                "document_id": source.id,
                "url": metadata[source.id]["url"],
                "start_char": start,
                "end_char": end,
                "text": chunk["text"],
            }
        invalid_ids = sorted(set(cited_ids) - retrieved.keys())
        validity = "invalid" if invalid_ids else "valid" if cited_ids else "none"
        generated = answer["text"] if answer else ""
        rows.append(
            {
                "case_id": case.case_id,
                "question": case.question,
                "reference_answer": case.reference_answer,
                "generated_answer": generated,
                "evidence": json.dumps(
                    {
                        "gold": [
                            span.model_dump(mode="json")
                            | {"url": metadata[span.document_id]["url"]}
                            for span in case.evidence
                        ],
                        "cited": [
                            retrieved[key] for key in cited_ids if key in retrieved
                        ],
                        "retrieved_ranks": [
                            {k: v for k, v in item.items() if k != "text"}
                            for item in retrieved.values()
                        ],
                        "absence": case.absence.model_dump(mode="json")
                        if case.absence
                        else None,
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                ),
                "proposed_judgment": note["proposed_judgment"],
                "citation_validity": validity,
                "invalid_citation_ids": "; ".join(invalid_ids),
                "citation_support": note["citation_support"],
                "answer_completeness": note["answer_completeness"],
                "unsupported_claims": note["unsupported_claims"],
                "error_category": "; ".join(note["error_category"]),
                "rationale": note["rationale"],
                "ground_truth_audit": note["ground_truth_audit"],
                "reviewer_decision": "",
                "review_status": "provisional",
            }
        )
        if note["proposal"]:
            corrections.append(
                {"case_id": case.case_id, "status": "proposed"} | note["proposal"]
            )
        scores.append(
            {
                "case_id": case.case_id,
                "normalized_exact_match": normalized_exact_match(
                    generated, case.reference_answer
                )
                if case.evidence
                else None,
                "token_f1": token_f1(generated, case.reference_answer)
                if case.evidence
                else None,
                "numerical_match": numerical_match(generated, case.reference_answer)
                if case.evidence
                else None,
                "predicted_abstention": prediction["abstention_detected"] is True,
                "expected_abstention": case.kind == "unanswerable",
            }
        )

    if any(checksum(dataset / name) != digest for name, digest in hashes.items()):
        raise ValueError("Original audit inputs changed during the run")
    dist = Counter(row["proposed_judgment"] for row in rows)
    exact = [
        score["normalized_exact_match"]
        for score in scores
        if score["normalized_exact_match"] is not None
    ]
    numerical = [
        score["numerical_match"]
        for score in scores
        if score["numerical_match"] is not None
    ]
    summary = {
        "version": VERSION,
        "dataset_fingerprint": manifest["dataset_fingerprint"],
        "corpus_fingerprint": manifest["corpus_fingerprint"],
        "input_sha256": hashes,
        "case_count": len(rows),
        "independent_reviews": 0,
        "provisional": len(rows),
        "notes_sha256": checksum(notes_path),
        "proposed_correctness": dict(dist),
        "citation_validity": dict(Counter(row["citation_validity"] for row in rows)),
        "citation_support": dict(Counter(row["citation_support"] for row in rows)),
        "failure_categories": dict(
            Counter(
                category
                for note in notes.values()
                for category in note["error_category"]
            )
        ),
        "correction_count": len(corrections),
        "scoring": {
            "normalized_exact_matches": sum(exact),
            "answerable_cases": len(exact),
            "mean_token_f1": fmean(
                score["token_f1"] for score in scores if score["token_f1"] is not None
            ),
            "numerical_matches": sum(numerical),
            "numerical_applicable": len(numerical),
            "abstention": abstention_scores(
                [score["predicted_abstention"] for score in scores],
                [score["expected_abstention"] for score in scores],
            ),
        },
    }
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic_write(csv_path, buffer.getvalue().encode("utf-8"))
    atomic_write(
        output / "deterministic-scores.jsonl", b"".join(map(json_bytes, scores))
    )
    atomic_write(
        output / "proposed-corrections.jsonl", b"".join(map(json_bytes, corrections))
    )
    atomic_write(output / "review-summary.json", json_bytes(summary))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, default=Path("data/benchmarks/geoai-pilot-v1")
    )
    parser.add_argument(
        "--corpus", type=Path, default=Path("data/processed/geoai/geoai-pilot-v1")
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        summary = audit(
            args.dataset, args.corpus, args.output or args.dataset / "reviews" / VERSION
        )
    except (KeyError, OSError, ValueError) as exc:
        parser.exit(1, f"GeoAI audit: {exc}\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
