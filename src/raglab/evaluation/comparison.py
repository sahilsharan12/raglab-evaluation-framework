"""Compose deterministic, embedding, and optional judge metrics for one observation."""

import numpy as np

from raglab.datasets.prepared import Support
from raglab.embeddings.providers import EmbeddingProvider
from raglab.evaluation.answer_scoring import (
    abstention_scores,
    detects_abstention,
    normalized_exact_match,
    numerical_match,
    token_f1,
)
from raglab.evaluation.geoai import grouped_span_metrics
from raglab.evaluation.judges import Judgment
from raglab.evaluation.retrieval import ranking_metrics
from raglab.schemas import BenchmarkRecord, EvidencePassage


def scoring_context(record: BenchmarkRecord):
    chunks = {
        row.chunk.id: row.chunk.metadata.get("parent_text", row.chunk.text)
        for row in record.retrieved
    }
    cited = [chunks[key] for key in record.answer.cited_chunk_ids if key in chunks]
    return list(chunks.values()), cited


def evaluate(
    record: BenchmarkRecord,
    support: Support | None,
    k: int,
    *,
    similarity: EmbeddingProvider | None = None,
    judgment: Judgment | None = None,
) -> dict:
    answerable = record.reference_answer not in {None, "ABSTAIN"}
    references = (
        [record.reference_answer, *(support.answer_aliases if support else [])]
        if answerable
        else []
    )
    generated = record.answer.text
    abstained = detects_abstention(generated)
    retrieval = ranking_metrics(
        record.retrieved, record.expected_source_ids, record.expected_chunk_ids, k
    )
    evidence: list[EvidencePassage] = []
    groups = []
    if support:
        for group in support.evidence_groups:
            groups.append(list(range(len(evidence), len(evidence) + len(group))))
            evidence.extend(group)
    retrieval |= dict.fromkeys(
        (
            "span_recall_at_k",
            "all_evidence_at_k",
            "evidence_group_recall_at_k",
            "complete_evidence_at_k",
        )
    )
    retrieval.update(
        grouped_span_metrics(evidence, groups, [r.chunk for r in record.retrieved[:k]])
    )
    numerical = [
        outcome
        for reference in references
        if (outcome := numerical_match(generated, reference)) is not None
    ]
    semantic_similarity = None
    if similarity is not None and references and not abstained:
        vectors = np.asarray(
            similarity.encode([generated, *references], "similarity", 16)
        )
        norms = np.linalg.norm(vectors, axis=1)
        if (norms == 0).any() or not np.isfinite(norms).all():
            raise ValueError("Invalid semantic similarity embeddings")
        vectors = vectors / norms[:, None]
        semantic_similarity = float(np.clip(max(vectors[1:] @ vectors[0]), -1, 1))
    cited = record.answer.cited_chunk_ids
    retrieved_ids = {row.chunk.id for row in record.retrieved}
    inference = record.answer.inference
    trace = record.execution
    tokens_per_second = None
    if inference and inference.output_tokens is not None and inference.eval_duration_ns:
        tokens_per_second = inference.output_tokens * 1e9 / inference.eval_duration_ns
    unsupported = None
    if judgment and judgment.claim_count:
        unsupported = judgment.unsupported_claims / judgment.claim_count
    return {
        "deterministic": retrieval
        | {
            "normalized_exact_match": any(
                normalized_exact_match(generated, ref) for ref in references
            )
            if references
            else None,
            "token_f1": max(token_f1(generated, ref) for ref in references)
            if references
            else None,
            "numerical_correctness": any(numerical) if numerical else None,
            "citation_validity": sum(key in retrieved_ids for key in cited) / len(cited)
            if cited
            else None,
            "abstention_detected": abstained,
            "expected_abstention": record.reference_answer == "ABSTAIN"
            if record.reference_answer is not None
            else None,
        },
        "embedding": {"semantic_similarity": semantic_similarity},
        "llm_judge": {
            "semantic_correctness": judgment.semantic_correctness if judgment else None,
            "answer_relevance": judgment.relevance if judgment else None,
            "answer_completeness": judgment.completeness if judgment else None,
            "faithfulness": 1 - unsupported if unsupported is not None else None,
            "unsupported_claim_rate": unsupported,
            "citation_support": judgment.citation_support if judgment else None,
        },
        "human": None,
        "efficiency": {
            "indexing_ms": record.indexing_ms,
            "query_ms": record.latency_ms,
            "retrieval_ms": record.query_timings.retrieval_ms
            if record.query_timings
            else None,
            "generation_ms": record.query_timings.generation_ms
            if record.query_timings
            else None,
            "llm_calls": trace.llm_calls if trace else None,
            "embedding_calls": trace.embedding_calls if trace else None,
            "prompt_tokens": trace.prompt_tokens
            if trace and trace.token_usage_complete
            else None,
            "output_tokens": trace.output_tokens
            if trace and trace.token_usage_complete
            else None,
            "final_answer_tokens_per_second": tokens_per_second,
        },
    }


def summarize(rows: list[dict]) -> dict:
    """Aggregate one dataset only, ignoring inapplicable values and retaining denominators."""
    if not rows:
        return {"count": 0}
    summary = {"count": len(rows)}
    for section in ("deterministic", "embedding", "llm_judge", "efficiency"):
        metrics = {}
        for key in rows[0][section]:
            if key in {"abstention_detected", "expected_abstention"}:
                continue
            values = [
                row[section][key] for row in rows if row[section][key] is not None
            ]
            metrics[key] = {
                "mean": float(np.mean(values)) if values else None,
                "n": len(values),
            }
            if key.endswith("_ms"):
                metrics[key] |= {
                    f"p{p}": float(np.percentile(values, p)) if values else None
                    for p in (50, 95)
                }
        summary[section] = metrics
    eligibility = [
        (
            row["deterministic"]["abstention_detected"],
            row["deterministic"]["expected_abstention"],
        )
        for row in rows
        if row["deterministic"]["expected_abstention"] is not None
    ]
    abstention = abstention_scores(
        [p for p, _ in eligibility], [g for _, g in eligibility]
    )
    positives = abstention["true_positive"] + abstention["false_negative"]
    negatives = abstention["true_negative"] + abstention["false_positive"]
    summary["abstention"] = abstention | {
        "correct_abstention_rate": abstention["true_positive"] / positives
        if positives
        else None,
        "false_abstention_rate": abstention["false_positive"] / negatives
        if negatives
        else None,
    }
    return summary
