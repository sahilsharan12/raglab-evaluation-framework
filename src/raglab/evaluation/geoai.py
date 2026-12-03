"""Verify GeoAI pilot labels against canonical text and ingestion chunks."""

import json
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from difflib import SequenceMatcher
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from raglab.chunking.fixed import chunk_document
from raglab.config import ChunkingConfig, NonBlank
from raglab.datasets.acquisition import checksum, json_bytes
from raglab.evaluation.answer_scoring import normalized_exact_match
from raglab.ingestion.text import load_text_documents
from raglab.schemas import Chunk, EvidencePassage, Record

PILOT_COUNTS = {
    "single_hop": 10,
    "cross_document": 6,
    "conceptual": 6,
    "numerical": 3,
    "unanswerable": 5,
}


class EvidenceSpan(EvidencePassage):
    source_document_id: NonBlank
    page: int | None = Field(default=None, ge=1)
    anchor: str | None = None
    headings: list[str]
    verification: Literal["canonical_match"]


class Absence(Record):
    scope: Literal["corpus_relative"]
    search_terms: list[NonBlank] = Field(min_length=1)


class GeoAICase(Record):
    case_id: NonBlank
    split: Literal["development", "validation", "test"]
    kind: Literal[
        "single_hop", "cross_document", "conceptual", "numerical", "unanswerable"
    ]
    difficulty: Literal["easy", "medium", "hard"]
    question: NonBlank
    reference_answer: NonBlank
    corpus_fingerprint: str = Field(pattern=r"^[a-f0-9]{64}$")
    evidence: list[EvidenceSpan]
    expected_source_ids: list[NonBlank]
    review_status: Literal["provisional", "reviewed"]
    reviewer: NonBlank | None = None
    support_rationale: NonBlank
    absence: Absence | None = None
    evidence_groups: list[list[int]] | None = None
    accepted_answer_aliases: list[NonBlank] | None = None

    @model_validator(mode="after")
    def validate_labels(self) -> "GeoAICase":
        if (self.review_status == "reviewed") != (self.reviewer is not None):
            raise ValueError("Reviewed cases require a recorded independent reviewer")
        if self.split != "development" and self.case_id.startswith("geoai-dev-"):
            raise ValueError(
                "Development cases cannot be assigned to validation or test"
            )
        expected = sorted({span.document_id for span in self.evidence})
        if expected != self.expected_source_ids:
            raise ValueError(
                "Source IDs must match the complete set of evidence documents"
            )
        if self.kind == "unanswerable":
            if (
                self.evidence
                or self.reference_answer != "ABSTAIN"
                or self.absence is None
            ):
                raise ValueError(
                    "Unanswerable cases require ABSTAIN and a corpus-relative absence record"
                )
        elif (
            not expected
            or self.absence is not None
            or self.reference_answer == "ABSTAIN"
        ):
            raise ValueError("Answerable cases require evidence and an answer")
        if self.kind == "cross_document" and len(expected) < 2:
            raise ValueError(
                "Cross-document cases require evidence from multiple documents"
            )
        if len(
            {
                (span.document_id, span.start_char, span.end_char)
                for span in self.evidence
            }
        ) != len(self.evidence):
            raise ValueError("Duplicate evidence span")
        if self.evidence_groups is not None:
            groups = self.evidence_groups
            if any(not group for group in groups) or sorted(
                index for group in groups for index in group
            ) != list(range(len(self.evidence))):
                raise ValueError("Evidence groups must partition the evidence spans")
        if self.accepted_answer_aliases is not None:
            aliases = [
                normalized_words(alias) for alias in self.accepted_answer_aliases
            ]
            if (
                not self.evidence
                or not aliases
                or "" in aliases
                or len(set(aliases)) != len(aliases)
                or normalized_words(self.reference_answer) in aliases
                or "abstain" in aliases
            ):
                raise ValueError("Answer aliases must be distinct answerable variants")
        return self

    def matches_reference_or_alias(self, answer: str) -> bool:
        return any(
            normalized_exact_match(answer, reference)
            for reference in [
                self.reference_answer,
                *(self.accepted_answer_aliases or []),
            ]
        )


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def normalized_words(text: str) -> str:
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def question_conflicts(cases: list[GeoAICase]) -> list[tuple[str, str]]:
    """Check pooled cases across split assignments before publishing any split."""
    conflicts = []
    for left, right in combinations(cases, 2):
        a, b = map(normalized_words, (left.question, right.question))
        aa, bb = set(a.split()), set(b.split())
        overlap = len(aa & bb) / max(1, len(aa | bb))
        if (
            left.case_id == right.case_id
            or a == b
            or overlap >= 0.82
            or SequenceMatcher(None, a, b).ratio() >= 0.90
        ):
            conflicts.append((left.case_id, right.case_id))
    return conflicts


def span_in_chunk(span: EvidencePassage, chunk: Chunk) -> bool:
    return (
        span.document_id == chunk.document_id
        and chunk.metadata["start_char"]
        <= span.start_char
        < span.end_char
        <= chunk.metadata["end_char"]
        and chunk.text[
            span.start_char - chunk.metadata["start_char"] : span.end_char
            - chunk.metadata["start_char"]
        ]
        == span.text
    )


def evidence_retrieval_metrics(
    case: GeoAICase, chunks: Sequence[Chunk]
) -> dict[str, float | bool]:
    """Score primary exact spans and required groups at the supplied cutoff."""
    groups = (
        case.evidence_groups
        if case.evidence_groups is not None
        else [[index] for index in range(len(case.evidence))]
    )
    return grouped_span_metrics(case.evidence, groups, chunks)


def grouped_span_metrics(
    evidence: Sequence[EvidencePassage],
    groups: Sequence[Sequence[int]],
    chunks: Sequence[Chunk],
) -> dict[str, float | bool]:
    if not groups:
        return {}
    hits = [any(span_in_chunk(span, chunk) for chunk in chunks) for span in evidence]
    primary_hits = sum(hits[group[0]] for group in groups)
    group_hits = sum(any(hits[index] for index in group) for group in groups)
    return {
        "span_recall_at_k": primary_hits / len(groups),
        "all_evidence_at_k": primary_hits == len(groups),
        "evidence_group_recall_at_k": group_hits / len(groups),
        "complete_evidence_at_k": group_hits == len(groups),
    }


def _reviewed_pdf_exclusions(
    rows: list[dict], decisions: list[dict]
) -> set[tuple[str, int]]:
    pdfs = {
        row["processed_document_id"]: row
        for row in rows
        if row["eligibility"] == "eligible" and row.get("page_count") is not None
    }
    if sorted(pdf["document_id"] for pdf in decisions) != sorted(pdfs):
        raise ValueError("PDF review must cover each eligible PDF exactly once")
    blocked = set()
    for decision in decisions:
        doc_id = decision["document_id"]
        row = pdfs[doc_id]
        if (
            any(
                decision[key] != row[key]
                for key in ("source_document_id", "original_sha256")
            )
            or decision["observed_extraction_warnings"] != row["warnings"]
        ):
            raise ValueError(f"PDF review provenance mismatch: {doc_id}")
        reviewed = {int(page) for page in decision["rendered_page_decisions"]}
        excluded = set(decision["excluded_pages"])
        warned = {
            int(match.group(1))
            for warning in row["warnings"]
            if (match := re.match(r"Page (\d+):", warning))
        }
        if not warned <= excluded <= reviewed or not all(
            1 <= page <= row["page_count"] for page in reviewed
        ):
            raise ValueError(f"Incomplete or invalid PDF exclusion decisions: {doc_id}")
        blocked.update((doc_id, page) for page in excluded)
    return blocked


def validate_evidence_span(
    span: EvidenceSpan, text: str, sections: list[dict], chunks: list[Chunk]
) -> list[str]:
    if not any(
        sec["processed_document_id"] == span.document_id
        and sec["source_document_id"] == span.source_document_id
        and sec["page"] == span.page
        and sec["anchor"] == span.anchor
        and sec["headings"] == span.headings
        and sec["start_char"] <= span.start_char < span.end_char <= sec["end_char"]
        for sec in sections
    ):
        raise ValueError("corrupt section provenance")
    if text[span.start_char : span.end_char] != span.text:
        raise ValueError("evidence text does not match offsets")
    return [chunk.id for chunk in chunks if span_in_chunk(span, chunk)]


def validate_pilot(
    corpus: Path,
    cases_path: Path,
    decisions_path: Path,
    chunking: ChunkingConfig,
    *,
    version: Literal["geoai-dev-v1", "geoai-dev-v2"] = "geoai-dev-v1",
) -> tuple[list[GeoAICase], list[Path], dict]:
    manifest = json.loads((corpus / "manifest.json").read_bytes())
    for name in ("metadata.jsonl", "sections.jsonl", "ATTRIBUTION.md"):
        if checksum(corpus / name) != manifest["sidecars"][name]:
            raise ValueError(f"Corpus sidecar checksum mismatch: {name}")
    rows = read_jsonl(corpus / "metadata.jsonl")
    sections = read_jsonl(corpus / "sections.jsonl")
    fingerprint = sha256(
        json_bytes(
            [
                manifest["recipe"],
                [
                    {k: v for k, v in row.items() if k != "processing_ms"}
                    for row in rows
                ],
                sections,
            ]
        )
    ).hexdigest()
    if fingerprint != manifest["fingerprint"]:
        raise ValueError("Corpus fingerprint mismatch")
    decisions = json.loads(decisions_path.read_bytes())
    if decisions["corpus_fingerprint"] != fingerprint:
        raise ValueError("PDF review uses a different corpus fingerprint")
    blocked = _reviewed_pdf_exclusions(rows, decisions["documents"])
    metadata, docs, chunks = {}, {}, {}
    paths = []
    for row in rows:
        if row["eligibility"] != "eligible":
            continue
        path = corpus / row["path"]
        if path.parent.resolve() != (
            corpus / "documents"
        ).resolve() or not path.resolve().is_relative_to(corpus.resolve()):
            raise ValueError(
                "Corpus document must be inside its verified documents directory"
            )
        if checksum(path) != row["processed_sha256"]:
            raise ValueError(f"Corpus text checksum mismatch: {path.name}")
        document = load_text_documents([path])[0]
        if document.id != row["processed_document_id"] or document.id in docs:
            raise ValueError(f"Unexpected ingestion ID: {path.name}")
        metadata[document.id] = row
        docs[document.id] = document
        chunks[document.id] = chunk_document(document, chunking)
        paths.append(path)
    if len(paths) != 12 or manifest["documents"] != 12:
        raise ValueError("GeoAI pilot requires the 12 eligible documents")
    cases = [GeoAICase.model_validate(row) for row in read_jsonl(cases_path)]
    v2_fields = {"evidence_groups", "accepted_answer_aliases"}
    if version == "geoai-dev-v1" and any(
        case.model_fields_set & v2_fields for case in cases
    ):
        raise ValueError("Evidence groups and aliases require the v2 dataset version")
    if version == "geoai-dev-v2" and any(
        case.evidence_groups is None for case in cases
    ):
        raise ValueError("v2 requires explicit evidence groups for each case")
    counts = Counter(case.kind for case in cases)
    if counts != PILOT_COUNTS or any(case.split != "development" for case in cases):
        raise ValueError("Unexpected pilot distribution or split")
    if conflicts := question_conflicts(cases):
        raise ValueError(f"Duplicate or near-duplicate questions: {conflicts}")

    report = []
    normalized_docs = {key: normalized_words(doc.text) for key, doc in docs.items()}
    for case in cases:
        if case.corpus_fingerprint != fingerprint:
            raise ValueError(f"{case.case_id}: corpus fingerprint mismatch")
        question = normalized_words(case.question)
        if any(question in text for text in normalized_docs.values()):
            raise ValueError(f"{case.case_id}: question appears in the corpus")
        evidence_checks = []
        for span in case.evidence:
            row = metadata.get(span.document_id)
            if row is None or row["source_document_id"] != span.source_document_id:
                raise ValueError(f"{case.case_id}: corrupt source provenance")
            if (span.document_id, span.page) in blocked:
                raise ValueError(f"{case.case_id}: evidence is on an excluded PDF page")
            try:
                matches = validate_evidence_span(
                    span,
                    docs[span.document_id].text,
                    sections,
                    chunks[span.document_id],
                )
            except ValueError as exc:
                raise ValueError(f"{case.case_id}: {exc}") from exc
            if not matches:
                raise ValueError(
                    f"{case.case_id}: no configured chunk contains full evidence"
                )
            evidence_checks.append(
                {"document_id": span.document_id, "chunk_ids": matches}
            )
        terms = case.absence.search_terms if case.absence else []
        term_hits = {
            term: [
                metadata[key]["slug"]
                for key, text in normalized_docs.items()
                if normalized_words(term) in text
            ]
            for term in terms
        }
        report.append(
            {
                "case_id": case.case_id,
                "review_status": case.review_status,
                "verification": "canonical_offsets_and_chunk_coverage_pass",
                "evidence": evidence_checks,
                "authored_support_rationale": case.support_rationale,
                "absence_search_document_hits": term_hits,
            }
        )
    summary = {
        "version": version,
        "split": "development",
        "case_counts": dict(counts),
        "corpus_fingerprint": fingerprint,
        "dataset_fingerprint": sha256(
            json_bytes(
                {
                    "version": version,
                    "cases": [
                        c.model_dump(
                            mode="json",
                            exclude=v2_fields if version == "geoai-dev-v1" else None,
                        )
                        for c in cases
                    ],
                    "pdf_review": decisions,
                }
            )
        ).hexdigest(),
        "evidence_spans": sum(len(case.evidence) for case in cases),
        "review_counts": dict(Counter(case.review_status for case in cases)),
        "near_duplicate_pairs": 0,
    }
    return cases, paths, {"manifest": summary, "cases": report}
