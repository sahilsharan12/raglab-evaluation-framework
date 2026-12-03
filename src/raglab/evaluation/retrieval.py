"""Retrieval metrics for cases annotated with document IDs or chunk IDs."""

from collections.abc import Sequence

from raglab.schemas import RetrievalResult


def retrieval_metrics(
    retrieved: Sequence[RetrievalResult],
    expected_source_ids: Sequence[str],
    expected_chunk_ids: Sequence[str],
) -> dict[str, float]:
    targets = {("source", item) for item in expected_source_ids} | {
        ("chunk", item) for item in expected_chunk_ids
    }
    if not targets:
        raise ValueError("Retrieval metrics require at least one relevance target")

    found = set()
    reciprocal_rank = 0.0
    for result in retrieved:
        matches = targets & {
            ("source", result.chunk.document_id),
            ("chunk", result.chunk.id),
        }
        if matches:
            reciprocal_rank = max(reciprocal_rank, 1 / result.rank)
            found.update(matches)
    return {
        "recall_at_k": len(found) / len(targets),
        "reciprocal_rank": reciprocal_rank,
    }


def ranking_metrics(
    retrieved: Sequence[RetrievalResult],
    source_ids: Sequence[str],
    chunk_ids: Sequence[str],
    k: int,
) -> dict[str, float | None]:
    """Score binary rank relevance and give each target credit once in DCG."""
    from math import log2

    if k < 1 or any(row.rank != rank for rank, row in enumerate(retrieved, 1)):
        raise ValueError("Expected a positive cutoff and contiguous one-based ranks")
    selected = retrieved[:k]
    targets = {("source", value) for value in source_ids} | {
        ("chunk", value) for value in chunk_ids
    }
    if not targets:
        return dict.fromkeys(
            (
                "precision_at_k",
                "recall_at_k",
                "hit_rate_at_k",
                "reciprocal_rank",
                "ndcg_at_k",
            )
        )
    used = set()
    relevant = 0
    dcg = 0.0
    for row in selected:
        matches = targets & {("source", row.chunk.document_id), ("chunk", row.chunk.id)}
        relevant += bool(matches)
        if matches - used:
            dcg += 1.0 / log2(row.rank + 1)
        used.update(matches)
    ideal = sum(1.0 / log2(index + 2) for index in range(min(k, len(targets))))
    return retrieval_metrics(selected, source_ids, chunk_ids) | {
        "precision_at_k": relevant / k,
        "hit_rate_at_k": float(relevant > 0),
        "ndcg_at_k": dcg / ideal,
    }
