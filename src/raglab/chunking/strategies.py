"""Offset-preserving chunking strategies for the dense pipeline."""

import re
from bisect import bisect_right
from collections.abc import Callable, Sequence

import numpy as np

from raglab.chunking.fixed import chunk_document, make_chunk
from raglab.config import ChunkingConfig
from raglab.schemas import Chunk, Document

Embed = Callable[[Sequence[Chunk]], list[list[float]]]
_PARAGRAPH = re.compile(r"\n[ \t\r]*\n+")
_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_WORD = re.compile(r"\s+")


def _boundaries(text: str, pattern: re.Pattern) -> list[int]:
    return [match.end() for match in pattern.finditer(text)]


def _bounded_chunks(
    document: Document, config: ChunkingConfig, topic_breaks: Sequence[int] = ()
) -> list[Chunk]:
    preferences = [
        _boundaries(document.text, pattern)
        for pattern in (_PARAGRAPH, _SENTENCE, _WORD)
    ]
    chunks = []
    start = 0
    while start < len(document.text):
        limit = min(start + config.size, len(document.text))
        boundary = bisect_right(topic_breaks, start + config.overlap)
        if boundary < len(topic_breaks) and topic_breaks[boundary] <= limit:
            end = topic_breaks[boundary]
        else:
            end = _preferred_end(start, limit, len(document.text), config, preferences)
        chunks.append(make_chunk(document, len(chunks), start, end))
        if end == len(document.text):
            break
        start = end - config.overlap
    return chunks


def _preferred_end(
    start: int,
    limit: int,
    length: int,
    config: ChunkingConfig,
    preferences: Sequence[Sequence[int]],
) -> int:
    if limit < length:
        floor = start + max(config.overlap, config.size // 2)
        for boundaries in preferences:
            index = bisect_right(boundaries, limit)
            if index and boundaries[index - 1] > floor:
                return boundaries[index - 1]
    return limit


def _semantic_candidates(document: Document, config: ChunkingConfig) -> list[Chunk]:
    """Make bounded, nonoverlapping sentence units before embedding."""
    cuts = [0, *_boundaries(document.text, _SENTENCE), len(document.text)]
    return [
        make_chunk(document, index, start, min(start + config.size, right))
        for index, (start, right) in enumerate(
            (start, right)
            for left, right in zip(cuts, cuts[1:])
            for start in range(left, right, config.size)
        )
    ]


def chunk_corpus(
    documents: Sequence[Document], config: ChunkingConfig, embed: Embed | None = None
) -> list[Chunk]:
    """Dispatch a strategy, embedding semantic candidates in one batched stage."""
    if config.strategy == "fixed":
        return [
            chunk
            for document in documents
            for chunk in chunk_document(document, config)
        ]
    if config.strategy == "semantic":
        if embed is None:
            raise ValueError("Semantic chunking requires an embedding function")
        units = [_semantic_candidates(document, config) for document in documents]
        flat = [unit for group in units for unit in group]
        if not flat:
            return []
        vectors = np.array(embed(flat), dtype=float)
        if (
            vectors.ndim != 2
            or len(vectors) != len(flat)
            or not vectors.shape[1]
            or not np.isfinite(vectors).all()
        ):
            raise ValueError("Invalid semantic embedding matrix")
        norms = np.linalg.norm(vectors, axis=1)
        if not np.isfinite(norms).all() or (norms == 0).any():
            raise ValueError("Invalid semantic embedding norms")
        vectors /= norms[:, None]
        adjacent = np.einsum("ij,ij->i", vectors[:-1], vectors[1:])
        chunks = []
        offset = 0
        for doc, group in zip(documents, units, strict=True):
            # Prefer a topic boundary before the size limit, including in short documents.
            breaks = [
                int(unit.metadata["end_char"])
                for index, unit in enumerate(group[:-1], offset)
                if adjacent[index] < config.semantic_threshold
            ]
            chunks.extend(_bounded_chunks(doc, config, breaks))
            offset += len(group)
        return chunks
    children = [chunk for doc in documents for chunk in _bounded_chunks(doc, config)]
    if config.strategy == "recursive":
        return children

    by_id = {doc.id: doc for doc in documents}
    stride = config.parent_size - max(config.parent_overlap, config.size - 1)
    for child in children:
        doc = by_id[child.document_id]
        start = (int(child.metadata["start_char"]) // stride) * stride
        end = min(start + config.parent_size, len(doc.text))
        child.metadata.update(
            parent_id=f"{doc.id}:{start}:{end}",
            parent_start_char=start,
            parent_end_char=end,
            parent_text=doc.text[start:end],
        )
    return children
