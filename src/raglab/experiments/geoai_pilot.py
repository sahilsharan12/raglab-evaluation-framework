"""Run a development evaluation without exposing labels to the pipeline."""

from collections.abc import Sequence
from pathlib import Path
from statistics import fmean, median
from time import perf_counter_ns

from raglab.config import RagLabConfig
from raglab.evaluation.answer_scoring import detects_abstention
from raglab.evaluation.geoai import GeoAICase, evidence_retrieval_metrics
from raglab.evaluation.retrieval import retrieval_metrics
from raglab.generation.grounded import generate_grounded
from raglab.pipelines.dense import DensePipeline
from raglab.utilities.ollama import OllamaClient, OllamaError


def _milliseconds(start: int, end: int) -> float:
    return (end - start) / 1_000_000


def _exact_text(text: str) -> str:
    return " ".join(text.casefold().replace("–", "-").split()).rstrip(".")


def run_pilot(
    client: OllamaClient,
    config: RagLabConfig,
    paths: Sequence[Path],
    cases: list[GeoAICase],
):
    pipeline = DensePipeline(client, config.dense)
    started = perf_counter_ns()
    chunk_count = pipeline.index_documents(paths)
    indexing_ms = _milliseconds(started, perf_counter_ns())
    rows = []
    for case in cases:
        started = perf_counter_ns()
        retrieved = []
        answer = None
        error = None
        retrieved_at = None
        try:
            retrieved = pipeline.retrieve(case.question)
            retrieved_at = perf_counter_ns()
            answer = generate_grounded(
                client, config.dense.generation, case.question, retrieved
            )
        except (OllamaError, ValueError) as exc:
            error = {
                "stage": "retrieval" if retrieved_at is None else "generation",
                "type": type(exc).__name__,
                "message": str(exc),
                "raw_response": getattr(exc, "raw_response", None),
            }
        finished = perf_counter_ns()
        metrics = {}
        if case.evidence:
            metrics = retrieval_metrics(retrieved, case.expected_source_ids, [])
            metrics |= evidence_retrieval_metrics(
                case, [row.chunk for row in retrieved]
            )
        abstained = bool(answer and detects_abstention(answer.text))
        rows.append(
            {
                "case_id": case.case_id,
                "kind": case.kind,
                "question": case.question,
                "reference_answer": case.reference_answer,
                "review_status": case.review_status,
                "retrieved": [row.model_dump(mode="json") for row in retrieved],
                "answer": answer.model_dump(mode="json") if answer else None,
                "error": error,
                "retrieval_metrics": metrics,
                "strict_answer_exact_match": bool(
                    answer
                    and _exact_text(answer.text) == _exact_text(case.reference_answer)
                )
                if case.evidence
                else None,
                "reference_or_alias_exact_match": bool(
                    answer and case.matches_reference_or_alias(answer.text)
                )
                if case.evidence
                else None,
                "abstention_detected": abstained if answer else None,
                "latency_ms": {
                    "retrieval": _milliseconds(started, retrieved_at or finished),
                    "generation": None
                    if retrieved_at is None
                    else _milliseconds(retrieved_at, finished),
                    "total": _milliseconds(started, finished),
                },
            }
        )
    answerable = [row for row in rows if row["kind"] != "unanswerable"]
    unanswerable = [row for row in rows if row["kind"] == "unanswerable"]
    summary = {
        "configuration": config.model_dump(mode="json"),
        "chunks": chunk_count,
        "indexing_ms": indexing_ms,
        "case_count": len(rows),
        "errors": sum(row["error"] is not None for row in rows),
        "answerable_count": len(answerable),
        "unanswerable_count": len(unanswerable),
        "retrieval": {
            key: fmean(row["retrieval_metrics"][key] for row in answerable)
            for key in (
                "recall_at_k",
                "reciprocal_rank",
                "span_recall_at_k",
                "all_evidence_at_k",
                "evidence_group_recall_at_k",
                "complete_evidence_at_k",
            )
        },
        "strict_answer_exact_matches": sum(
            row["strict_answer_exact_match"] for row in answerable
        ),
        "heuristic_abstentions_on_unanswerable": sum(
            row["abstention_detected"] is True for row in unanswerable
        ),
        "heuristic_abstentions_on_answerable": sum(
            row["abstention_detected"] is True for row in answerable
        ),
        "median_query_ms": median(row["latency_ms"]["total"] for row in rows),
        "total_query_ms": sum(row["latency_ms"]["total"] for row in rows),
    }
    return rows, summary
