"""Local sparse, fused, FAISS and provenance-preserving graph retrieval."""

import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from math import log1p

import numpy as np

from raglab.retrieval.dense import DenseIndex, _normalize
from raglab.schemas import Chunk, RetrievalResult


def words(text: str) -> Counter[str]:
    return Counter(re.findall(r"[^\W_]+", text.casefold()))


def ranked(items, limit: int) -> list[RetrievalResult]:
    ordered = sorted(items, key=lambda item: -item[1])[:limit]
    return [
        RetrievalResult(chunk=chunk.model_copy(deep=True), rank=rank, score=score)
        for rank, (chunk, score) in enumerate(ordered, 1)
    ]


def fuse(
    lists: Sequence[Sequence[RetrievalResult]],
    limit: int,
    constant: int = 60,
    weights: Sequence[float] | None = None,
):
    scores = defaultdict(float)
    chunks = {}
    for results, weight in zip(
        lists, weights if weights is not None else [1.0] * len(lists), strict=True
    ):
        seen = set()
        for row in results:
            key = row.chunk.id
            if key not in seen:
                scores[key] += weight / (constant + row.rank)
                chunks[key] = row.chunk
                seen.add(key)
    return ranked([(chunk, scores[key]) for key, chunk in chunks.items()], limit)


class BM25:
    def __init__(self, chunks: Sequence[Chunk]):
        self.chunks = tuple(chunks)
        self.postings = defaultdict(list)
        self.lengths = []
        for index, chunk in enumerate(chunks):
            terms = words(chunk.text)
            self.lengths.append(terms.total())
            for word, count in terms.items():
                self.postings[word].append((index, count))
        self.average = (sum(self.lengths) / len(chunks) if chunks else 0) or 1

    def search(self, query: str, limit: int):
        scores = defaultdict(float)
        for term, repetitions in words(query).items():
            postings = self.postings.get(term, ())
            idf = log1p(
                (len(self.chunks) - len(postings) + 0.5) / (len(postings) + 0.5)
            )
            for index, count in postings:
                length = self.lengths[index] / self.average
                scores[index] += (
                    repetitions
                    * idf
                    * count
                    * 2.2
                    / (count + 1.2 * (0.25 + 0.75 * length))
                )
        return ranked([(self.chunks[i], scores[i]) for i in sorted(scores)], limit)


class FaissIndex(DenseIndex):
    def __init__(self, chunks, vectors):
        try:
            import faiss
        except ImportError as exc:
            raise ValueError("FAISS backend requires the retrieval extra") from exc
        super().__init__(chunks, vectors)
        self._faiss = None
        if self._vectors is not None:
            self._faiss = faiss.IndexFlatIP(self._vectors.shape[1])
            self._faiss.add(self._vectors.astype(np.float32))

    def search(self, vector, top_k):
        if top_k < 1:
            raise ValueError("top_k must be positive")
        if self._faiss is None:
            return []
        query = np.asarray(vector, dtype=np.float64)
        if query.shape != (self._faiss.d,):
            raise ValueError("Query dimension must match the index")
        # Search the complete flat index to make boundary ties deterministic.
        scores, ids = self._faiss.search(
            _normalize(query)[None].astype(np.float32), len(self)
        )
        items = sorted(zip(ids[0], scores[0], strict=True))
        return ranked(
            [
                (self._chunks[index], float(np.clip(score, -1, 1)))
                for index, score in items
            ],
            top_k,
        )


class SectionGraph:
    """Edges connect adjacent source spans and chunks sharing rare indexed terms."""

    def __init__(self, sparse: BM25):
        self.chunks = {chunk.id: chunk for chunk in sparse.chunks}
        self.edges = defaultdict(dict)
        previous = {}
        for chunk in sparse.chunks:
            if neighbor := previous.get(chunk.document_id):
                self._link(chunk.id, neighbor, "adjacent source span")
            previous[chunk.document_id] = chunk.id
        for term, postings in sparse.postings.items():
            if len(term) >= 5 and 2 <= len(postings) <= 5:
                for offset, (left, _) in enumerate(postings):
                    for right, _ in postings[offset + 1 :]:
                        self._link(
                            sparse.chunks[left].id, sparse.chunks[right].id, term
                        )

    def _link(self, left, right, relation):
        self.edges[left].setdefault(right, relation)
        self.edges[right].setdefault(left, relation)

    def search(self, seeds, limit, depth, check=lambda: None):
        scores = {row.chunk.id: row.score for row in seeds}
        frontier = list(scores)
        traversed = []
        for _ in range(depth):
            check()
            next_frontier = []
            for key in frontier:
                for neighbor, relation in list(self.edges[key].items())[:limit]:
                    if neighbor not in scores:
                        scores[neighbor] = scores[key] * 0.5
                        next_frontier.append(neighbor)
                        traversed.append(
                            {"from": key, "to": neighbor, "relation": relation}
                        )
                    if len(traversed) >= limit:
                        return ranked(
                            [
                                (self.chunks[key], value)
                                for key, value in scores.items()
                            ],
                            limit,
                        ), traversed
            frontier = next_frontier
        return ranked(
            [(self.chunks[key], value) for key, value in scores.items()], limit
        ), traversed
