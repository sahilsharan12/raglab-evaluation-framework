import json

import httpx
import pytest
from pydantic import ValidationError

from raglab.chunking.fixed import chunk_document
from raglab.config import ChunkingConfig, RagLabConfig
from raglab.evaluation.geoai import (
    EvidenceSpan,
    GeoAICase,
    _reviewed_pdf_exclusions,
    evidence_retrieval_metrics,
    question_conflicts,
    validate_evidence_span,
)
from raglab.experiments.geoai_pilot import run_pilot
from raglab.ingestion.text import load_text_documents
from raglab.schemas import Document
from raglab.utilities.ollama import OllamaClient


def evidence(document_id="one"):
    return EvidenceSpan(
        document_id=document_id,
        source_document_id="source",
        start_char=2,
        end_char=7,
        text="12345",
        page=None,
        anchor="anchor",
        headings=["Section"],
        verification="canonical_match",
    )


def label(**changes):
    base = {
        "case_id": "geoai-dev-001",
        "split": "development",
        "kind": "single_hop",
        "difficulty": "easy",
        "question": "What is the scale of this image?",
        "reference_answer": "12345",
        "corpus_fingerprint": "a" * 64,
        "evidence": [evidence()],
        "expected_source_ids": ["one"],
        "review_status": "provisional",
        "support_rationale": "The source states the scale.",
    }
    return GeoAICase.model_validate(base | changes)


def absent(**changes):
    base = {
        "case_id": "geoai-dev-002",
        "kind": "unanswerable",
        "question": "What operational quota is assigned to this account?",
        "reference_answer": "ABSTAIN",
        "evidence": [],
        "expected_source_ids": [],
        "absence": {"scope": "corpus_relative", "search_terms": ["quota"]},
    }
    return label(**(base | changes))


def test_spans_and_corrupt_provenance():
    doc = Document(id="one", text="x 12345 y")
    chunks = chunk_document(doc, ChunkingConfig())
    secs = [
        {
            "processed_document_id": doc.id,
            "source_document_id": "source",
            "page": None,
            "anchor": "anchor",
            "headings": ["Section"],
            "start_char": 0,
            "end_char": len(doc.text),
        }
    ]
    span = evidence()
    assert validate_evidence_span(span, doc.text, secs, chunks) == [chunks[0].id]
    with pytest.raises(ValueError, match="offsets"):
        validate_evidence_span(
            span.model_copy(update={"start_char": 3}), doc.text, secs, chunks
        )
    with pytest.raises(ValueError, match="provenance"):
        validate_evidence_span(
            span.model_copy(update={"page": 2}), doc.text, secs, chunks
        )


def test_multisource_and_unanswerable_labels():
    with pytest.raises(ValidationError, match="multiple documents"):
        label(kind="cross_document")
    assert (
        label(
            kind="cross_document",
            evidence=[evidence(), evidence("two")],
            expected_source_ids=["one", "two"],
        ).kind
        == "cross_document"
    )
    with pytest.raises(ValidationError, match="complete set"):
        label(kind="cross_document", evidence=[evidence(), evidence("two")])
    assert absent().absence.scope == "corpus_relative"
    with pytest.raises(ValidationError, match="ABSTAIN"):
        absent(reference_answer="unknown")
    with pytest.raises(ValidationError, match="independent reviewer"):
        label(review_status="reviewed")
    with pytest.raises(ValidationError, match="cannot be assigned"):
        label(split="test")


@pytest.mark.parametrize("groups", [[[0], []], [[0, 0]], [[1]], []])
def test_evidence_groups_must_partition_spans(groups):
    with pytest.raises(ValidationError, match="partition"):
        label(evidence_groups=groups)


def test_evidence_group_alternatives_and_required_facts():
    case = label(
        kind="cross_document",
        evidence=[evidence("primary"), evidence("alternate"), evidence("required")],
        expected_source_ids=["alternate", "primary", "required"],
        evidence_groups=[[0, 1], [2]],
    )
    alternate, required = [
        chunk_document(Document(id=doc_id, text="x 12345 y"), ChunkingConfig())[0]
        for doc_id in ("alternate", "required")
    ]
    assert evidence_retrieval_metrics(case, [alternate]) == {
        "span_recall_at_k": 0.0,
        "all_evidence_at_k": False,
        "evidence_group_recall_at_k": 0.5,
        "complete_evidence_at_k": False,
    }
    assert evidence_retrieval_metrics(case, [alternate, required]) == {
        "span_recall_at_k": 0.5,
        "all_evidence_at_k": False,
        "evidence_group_recall_at_k": 1.0,
        "complete_evidence_at_k": True,
    }
    wrong_text = required.model_copy(update={"text": "x 54321 y"})
    assert (
        evidence_retrieval_metrics(case, [alternate, wrong_text])[
            "complete_evidence_at_k"
        ]
        is False
    )
    assert evidence_retrieval_metrics(absent(evidence_groups=[]), []) == {}


def test_constructor_alias_matches_complete_answer():
    case = label(
        reference_answer="U-Net and ResNet-50.",
        accepted_answer_aliases=["unet and resnet50"],
    )
    assert case.matches_reference_or_alias("U-Net and ResNet-50")
    assert case.matches_reference_or_alias("UNet and ResNet50.")
    assert not case.matches_reference_or_alias("unet")
    assert not case.matches_reference_or_alias("unet and resnet34")


def test_near_duplicate_checks_across_splits():
    first = label()
    second = label(
        case_id="new-test-001", split="test", question="What is the scale of the image?"
    )
    assert question_conflicts([first, second, absent()]) == [
        (first.case_id, second.case_id)
    ]


def test_pdf_review_must_preserve_known_warning_exclusions():
    metadata = {
        "eligibility": "eligible",
        "processed_document_id": "doc",
        "source_document_id": "source",
        "original_sha256": "digest",
        "page_count": 2,
        "warnings": ["Page 2: incomplete"],
    }
    decision = {
        "document_id": "doc",
        "source_document_id": "source",
        "original_sha256": "digest",
        "observed_extraction_warnings": metadata["warnings"],
        "excluded_pages": [2],
        "rendered_page_decisions": {"2": "omit"},
    }
    assert _reviewed_pdf_exclusions([metadata], [decision]) == {("doc", 2)}
    with pytest.raises(ValueError, match="exclusion"):
        _reviewed_pdf_exclusions([metadata], [decision | {"excluded_pages": []}])
    with pytest.raises(ValueError, match="provenance"):
        _reviewed_pdf_exclusions([metadata], [decision | {"original_sha256": "wrong"}])


def test_dense_pilot_keeps_labels_out_of_prompt(tmp_path):
    path = tmp_path / "doc.txt"
    path.write_text("x 12345 y", encoding="utf-8")
    doc = load_text_documents([path])[0]
    known = label(evidence=[evidence(doc.id)], expected_source_ids=[doc.id])
    cases = [known, absent()]

    def handler(request):
        payload = json.loads(request.content)
        if request.url.path == "/api/embed":
            return httpx.Response(200, json={"embeddings": [[1, 0]]})
        prompt = json.loads(payload["prompt"])
        assert set(prompt) == {"question", "evidence"}
        answer = (
            "12345"
            if prompt["question"] == known.question
            else "The evidence is insufficient."
        )
        return httpx.Response(
            200, json={"response": json.dumps({"answer": answer}), "done": True}
        )

    config = RagLabConfig()
    with OllamaClient(config.ollama, transport=httpx.MockTransport(handler)) as client:
        rows, summary = run_pilot(client, config, [path], cases)
    assert summary["strict_answer_exact_matches"] == 1
    assert summary["heuristic_abstentions_on_unanswerable"] == 1
    assert rows[0]["retrieval_metrics"]["all_evidence_at_k"] is True
    assert rows[0]["retrieval_metrics"]["complete_evidence_at_k"] is True
    assert summary["retrieval"]["evidence_group_recall_at_k"] == 1.0
    assert rows[1]["retrieval_metrics"] == {}
