"""Validate and build the proposed GeoAI Dev v2 from the saved v1 audit."""

import argparse
import json
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

from raglab.config import ChunkingConfig
from raglab.datasets.acquisition import atomic_write, checksum, json_bytes
from raglab.evaluation.answer_scoring import numerical_match
from raglab.evaluation.geoai import (
    EvidenceSpan,
    GeoAICase,
    evidence_retrieval_metrics,
    read_jsonl,
    validate_pilot,
)
from raglab.ingestion.text import load_text_documents
from raglab.schemas import GeneratedAnswer, RetrievalResult

VERSION = "geoai-dev-v2"
AUDIT = "geoai-dev-v1-audit-v1"
QUESTIONS = {
    "012": "Which geometry input defines the extent to which gdalwarp crops with "
    "-crop_to_cutline, and what kind of data does ogr2ogr translate?",
    "013": "What is the default Earth Engine reprojection resampler, and what are "
    "the exact names Rasterio's resampling guide gives for the two methods it "
    "suggests for continuous data?",
    "025": "Using Rasterio's factor-of-two upsampling example, what are the output "
    "height and width, in that order and excluding the band axis, for an input "
    "height of 100 and width of 150?",
    "029": "What effective antenna length in metres is given for the NASA SAR "
    "schematic showing target P at along-track position x = 0?",
}
CONSTRUCTOR_ALIASES = ["unet and resnet50", "unet and ResNet-50", "U-Net and resnet50"]
IGNORE_INDEX = "ignore_index (int | None) – Optional integer class index to ignore in the loss and metrics."


def canonical_span(
    original: EvidenceSpan,
    text: str,
    sections: list[dict],
    quote: str,
    *,
    start: int,
    stop: int,
) -> EvidenceSpan:
    offset = text.index(quote, start, stop)
    if text.find(quote, offset + 1, stop) >= 0:
        raise ValueError(f"Evidence quote is ambiguous in range {start}:{stop}")
    end = offset + len(quote)
    (section,) = [
        row
        for row in sections
        if row["processed_document_id"] == original.document_id
        and row["start_char"] <= offset < end <= row["end_char"]
    ]
    return EvidenceSpan(
        document_id=original.document_id,
        source_document_id=section["source_document_id"],
        start_char=offset,
        end_char=end,
        text=text[offset:end],
        page=section["page"],
        anchor=section["anchor"],
        headings=section["headings"],
        verification="canonical_match",
    )


def revise_case(
    case: GeoAICase, texts: dict[str, str], sections: list[dict]
) -> GeoAICase:
    key = case.case_id.rsplit("-", 1)[-1]
    evidence = list(case.evidence)
    groups = [[index] for index in range(len(evidence))]
    updates = {"question": QUESTIONS.get(key, case.question)}
    if key == "008":
        updates["accepted_answer_aliases"] = CONSTRUCTOR_ALIASES
    if key in {"003", "010", "016", "022"}:
        index = 2 if key == "016" else 0
        primary = evidence[index]
        canonical = texts[primary.document_id]
        if key == "003":
            start = canonical.index("Polygon cutlines may be used")
            alternates = [
                (canonical[start : canonical.index("\n\n", start)], start, 22600)
            ]
        elif key == "010":
            alternates = [
                (
                    "Interior Least Tern Sandbar Nesting Habitat Measurements\n"
                    "from Landsat Thematic Mapper Imagery",
                    0,
                    1000,
                )
            ]
        elif key == "016":
            alternates = [
                ("saturation_mask = image.select('QA_RADSAT').eq(0)", 4800, 5800),
                (primary.text, 17600, 18600),
            ]
        else:
            evidence[index] = canonical_span(
                primary, canonical, sections, IGNORE_INDEX, start=1600, stop=2600
            )
            updates |= {
                "reference_answer": (
                    "It is an optional integer class index excluded from loss and metrics."
                ),
                "support_rationale": (
                    "The TorchGeo parameter definition names ignore_index and specifies "
                    "that the optional integer class index is ignored in loss and metrics."
                ),
            }
            alternates = []
        for quote, start, stop in alternates:
            groups[index].append(len(evidence))
            evidence.append(
                canonical_span(
                    primary, canonical, sections, quote, start=start, stop=stop
                )
            )
    return GeoAICase.model_validate(
        case.model_dump() | updates | {"evidence": evidence, "evidence_groups": groups}
    )


def review_dimensions(case: GeoAICase, prediction: dict, note: dict) -> dict:
    answer = GeneratedAnswer.model_validate(prediction["answer"])
    retrieved = [
        RetrievalResult.model_validate(row).chunk for row in prediction["retrieved"]
    ]
    cited_ids = set(answer.cited_chunk_ids)
    citations_valid = cited_ids <= {chunk.id for chunk in retrieved}
    outcome = note["proposed_judgment"]
    semantic = {
        "Correct": "correct",
        "Partially correct": "partial",
        "Incorrect": "incorrect",
    }.get(outcome)
    support = note["citation_support"]
    grounded = None
    if case.evidence:
        if (
            semantic == "correct"
            and support == "full"
            and citations_valid
            and cited_ids
        ):
            grounded = "correct"
        elif (
            semantic in {"correct", "partial"}
            and support in {"full", "partial"}
            and citations_valid
            and cited_ids
        ):
            grounded = "incomplete"
        else:
            grounded = "incorrect"
    return {
        "case_id": case.case_id,
        "original_provisional_outcome": outcome,
        "review_method": "AI-assisted",
        "review_status": "provisional",
        "reviewer_decision": None,
        "semantic_answer_correctness": semantic,
        "evidence_grounded_correctness": grounded,
        "citation_validity": ("valid" if citations_valid else "invalid")
        if cited_ids
        else "none",
        "citation_support": support,
        "abstention_correctness": (
            outcome != "Incorrect abstention"
            if case.evidence
            else outcome == "Correct abstention"
        ),
        "numerical_correctness": numerical_match(answer.text, case.reference_answer)
        if case.evidence
        else None,
        "reference_or_alias_exact_match": case.matches_reference_or_alias(answer.text)
        if case.evidence
        else None,
        "retrieval_metrics": evidence_retrieval_metrics(case, retrieved),
        "saved_run_rationale": note["rationale"],
    }


def audit_input_hashes(dataset: Path, audit: Path) -> dict[str, str]:
    names = (
        "cases.jsonl",
        "case-review.jsonl",
        "dense-results.jsonl",
        "dense-summary.json",
        "manifest.json",
        "pdf-review.json",
    )
    paths = [dataset / name for name in names]
    paths.extend(
        audit / name
        for name in (
            "assessment-notes.jsonl",
            "proposed-corrections.jsonl",
            "review-summary.json",
            "review.csv",
            "deterministic-scores.jsonl",
            "FAILURE_ANALYSIS.md",
        )
    )
    return {path.relative_to(dataset).as_posix(): checksum(path) for path in paths}


def index_cases(rows: list[dict], ids: set[str]) -> dict[str, dict]:
    indexed = {row["case_id"]: row for row in rows}
    if len(rows) != len(ids) or indexed.keys() != ids:
        raise ValueError("Saved case IDs do not match the original dataset")
    return indexed


def revise(dataset: Path, corpus: Path) -> dict:
    audit = dataset / "reviews" / AUDIT
    hashes = audit_input_hashes(dataset, audit)
    checkpoint = json.loads((audit / "review-summary.json").read_bytes())
    if (
        any(
            hashes.get(name) != digest
            for name, digest in checkpoint["input_sha256"].items()
        )
        or hashes[f"reviews/{AUDIT}/assessment-notes.jsonl"]
        != checkpoint["notes_sha256"]
    ):
        raise ValueError("Original benchmark or assessment notes differ from the audit")
    saved_summary = json.loads((dataset / "dense-summary.json").read_bytes())
    settings = saved_summary["configuration"]["dense"]
    chunking = ChunkingConfig.model_validate(settings["chunking"])
    pdf_review = dataset / "pdf-review.json"
    cases, paths, original = validate_pilot(
        corpus, dataset / "cases.jsonl", pdf_review, chunking
    )
    manifest = original["manifest"]
    parent = manifest["dataset_fingerprint"]
    if (
        manifest != json.loads((dataset / "manifest.json").read_bytes())
        or parent != checkpoint["dataset_fingerprint"]
        or parent != saved_summary["dataset_fingerprint"]
        or manifest["corpus_fingerprint"] != checkpoint["corpus_fingerprint"]
    ):
        raise ValueError("Original dataset, audit, and saved run fingerprints differ")

    ids = {case.case_id for case in cases}
    predictions = index_cases(read_jsonl(dataset / "dense-results.jsonl"), ids)
    notes = index_cases(read_jsonl(audit / "assessment-notes.jsonl"), ids)
    proposals = read_jsonl(audit / "proposed-corrections.jsonl")
    if proposals != [
        {"case_id": case.case_id, "status": "proposed"} | note["proposal"]
        for case in cases
        if (note := notes[case.case_id])["proposal"]
    ]:
        raise ValueError("Audit proposals differ from the verified notes")
    texts = {doc.id: doc.text for doc in load_text_documents(paths)}
    sections = read_jsonl(corpus / "sections.jsonl")
    revised = [revise_case(case, texts, sections) for case in cases]
    output = dataset / "revisions" / VERSION
    if dataset.resolve().is_relative_to(
        corpus.resolve()
    ) or not output.resolve().is_relative_to((dataset.resolve() / "revisions")):
        raise ValueError(
            "Revision output must remain in the benchmark revisions directory"
        )
    cases_bytes = b"".join(json_bytes(case.model_dump(mode="json")) for case in revised)
    # Verify the serialized artifact before publishing it.
    with TemporaryDirectory(prefix="raglab-geoai-v2-") as temporary:
        candidate = Path(temporary) / "cases.jsonl"
        candidate.write_bytes(cases_bytes)
        verified_cases, _, report = validate_pilot(
            corpus, candidate, pdf_review, chunking, version=VERSION
        )
    if verified_cases != revised or report["manifest"]["dataset_fingerprint"] == parent:
        raise ValueError("Revision failed the dataset round-trip or fingerprint check")
    dimensions = [
        review_dimensions(case, predictions[case.case_id], notes[case.case_id])
        for case in verified_cases
    ]
    scored = [
        row["retrieval_metrics"] for row in dimensions if row["retrieval_metrics"]
    ]
    if hashes != audit_input_hashes(dataset, audit):
        raise ValueError("Original inputs changed during revision validation")
    manifest_v2 = report["manifest"]
    summary = {
        "review_method": "AI-assisted",
        "review_status": "provisional",
        "independent_reviews": 0,
        "evaluation_scope": (
            "Saved v1 responses and retrieved chunks. Semantic and citation support "
            "judgments originate in the v1 audit. Revised retrieval is an offline "
            "label replay, including for cases whose question wording changed."
        ),
        "parent_dataset_fingerprint": parent,
        "dataset_fingerprint": manifest_v2["dataset_fingerprint"],
        "corpus_fingerprint": manifest_v2["corpus_fingerprint"],
        "original_provisional_outcomes": checkpoint["proposed_correctness"],
        "original_input_sha256": hashes,
        "answerable_cases": len(scored),
        "saved_run_top_k": settings["top_k"],
        "saved_run_retrieval": {
            key: fmean(row[key] for row in scored) for key in scored[0]
        }
        | {
            "complete_evidence_cases": sum(
                row["complete_evidence_at_k"] for row in scored
            )
        },
    }
    for name, data in (
        ("cases.jsonl", cases_bytes),
        ("pdf-review.json", pdf_review.read_bytes()),
        ("manifest.json", json_bytes(manifest_v2)),
        ("case-review.jsonl", b"".join(map(json_bytes, report["cases"]))),
        ("saved-run-review.jsonl", b"".join(map(json_bytes, dimensions))),
        ("revision-summary.json", json_bytes(summary)),
    ):
        atomic_write(output / name, data)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, default=Path("data/benchmarks/geoai-pilot-v1")
    )
    parser.add_argument(
        "--corpus", type=Path, default=Path("data/processed/geoai/geoai-pilot-v1")
    )
    args = parser.parse_args()
    try:
        print(json_bytes(revise(args.dataset, args.corpus)).decode(), end="")
    except (KeyError, OSError, ValueError) as exc:
        parser.exit(1, f"GeoAI revision: {exc}\n")


if __name__ == "__main__":
    main()
