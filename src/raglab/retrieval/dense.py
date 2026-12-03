"""In-memory cosine similarity over normalized embeddings."""

from collections.abc import Sequence

import numpy as np

from raglab.schemas import Chunk, RetrievalResult


def _normalize(matrix: np.ndarray) -> np.ndarray:
    if not np.isfinite(matrix).all():
        raise ValueError("Embeddings must be finite")
    scale = np.max(np.abs(matrix), axis=-1, keepdims=True)
    if np.any(scale == 0):
        raise ValueError("Embeddings must have nonzero norm")
    scaled = matrix / scale
    return scaled / np.linalg.norm(scaled, axis=-1, keepdims=True)


class DenseIndex:
    """Store a snapshot of chunks and their corresponding normalized vectors."""

    def __init__(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]):
        if len(chunks) != len(vectors):
            raise ValueError("Each chunk must have one embedding")
        self._chunks = tuple(chunk.model_copy(deep=True) for chunk in chunks)
        self._vectors = None
        if self._chunks:
            matrix = np.asarray(vectors, dtype=np.float64)
            if matrix.ndim != 2 or matrix.shape[1] == 0:
                raise ValueError("Embeddings must have a common positive dimension")
            self._vectors = _normalize(matrix)

    def __len__(self) -> int:
        return len(self._chunks)

    def search(self, vector: Sequence[float], top_k: int) -> list[RetrievalResult]:
        if top_k < 1:
            raise ValueError("top_k must be positive")
        if self._vectors is None:
            return []
        query = np.asarray(vector, dtype=np.float64)
        if query.shape != (self._vectors.shape[1],):
            raise ValueError("Query dimension must match the index")
        scores = self._vectors @ _normalize(query)
        order = np.argsort(-scores, kind="stable")[:top_k]
        return [
            RetrievalResult(
                chunk=self._chunks[index].model_copy(deep=True),
                rank=rank,
                score=float(np.clip(scores[index], -1.0, 1.0)),
            )
            for rank, index in enumerate(order, start=1)
        ]
