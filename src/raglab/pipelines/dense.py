"""Build a dense index once and use it for multiple grounded queries."""

from collections.abc import Iterable, Sequence
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from pydantic import TypeAdapter

from raglab.chunking.strategies import chunk_corpus
from raglab.config import DenseConfig
from raglab.embeddings.providers import embedding_provider
from raglab.generation.grounded import generate_grounded
from raglab.ingestion.text import load_text_documents
from raglab.retrieval.dense import DenseIndex
from raglab.schemas import (
    Chunk,
    ExecutionTrace,
    GeneratedAnswer,
    QueryTimings,
    RetrievalResult,
)
from raglab.utilities.artifacts import ArtifactCache, fingerprint
from raglab.utilities.ollama import OllamaClient


class DensePipeline:
    configuration_id = "dense"
    execution: ExecutionTrace | None = None
    index_execution: ExecutionTrace | None = None

    def __init__(self, client: OllamaClient, config: DenseConfig):
        self._client = client
        self._config = config
        self._embedding = embedding_provider(client, config.embedding)
        self._cache = ArtifactCache(config.cache_dir) if config.cache_dir else None
        self._index = DenseIndex([], [])

    def index_documents(self, paths: Iterable[str | Path]) -> int:
        """Replace the index after all input and embeddings have been validated."""
        documents = load_text_documents(paths, cache=self._cache)
        chunking = self._config.chunking
        embedding_cache = (
            self._cache
            if self._cache is not None and self._embedding.revision
            else None
        )
        embedding_key = self._embedding.identity if embedding_cache else None
        corpus_key = fingerprint([doc.model_dump(mode="json") for doc in documents])
        chunk_key = [corpus_key, chunking.model_dump(mode="json")]
        if chunking.strategy == "semantic":
            chunk_key.append(embedding_key)

        def embeddings(chunks: Sequence[Chunk], stage: str) -> list[list[float]]:
            def build() -> list[list[float]]:
                return self._embedding.encode(
                    [chunk.text for chunk in chunks],
                    "document",
                    self._config.embedding_batch_size,
                )

            def decode(payload: object) -> list[list[float]]:
                vectors = np.asarray(payload, dtype=float)
                if not chunks and vectors.shape == (0,):
                    return []
                if (
                    vectors.ndim != 2
                    or len(vectors) != len(chunks)
                    or not np.isfinite(vectors).all()
                ):
                    raise ValueError("Invalid cached embedding matrix")
                norms = np.linalg.norm(vectors, axis=1)
                if not np.isfinite(norms).all() or (norms == 0).any():
                    raise ValueError("Invalid cached embedding norms")
                return vectors.tolist()

            if embedding_cache is None:
                return build()
            inputs = [
                chunk_key,
                embedding_key,
                self._config.embedding_batch_size,
                [(chunk.id, chunk.text) for chunk in chunks],
            ]
            return embedding_cache.get_or_build(stage, inputs, build, decode)

        def build_chunks() -> list[Chunk]:
            return chunk_corpus(
                documents,
                chunking,
                lambda candidates: embeddings(candidates, "semantic"),
            )

        chunk_cache = (
            embedding_cache if chunking.strategy == "semantic" else self._cache
        )
        if chunk_cache is None:
            chunks = build_chunks()
        else:
            chunks = chunk_cache.get_or_build(
                "chunks",
                chunk_key,
                lambda: [chunk.model_dump(mode="json") for chunk in build_chunks()],
                TypeAdapter(list[Chunk]).validate_python,
            )
        return self._build_index(chunks, lambda: embeddings(chunks, "embeddings"))

    def _build_index(self, chunks, vectors) -> int:
        self._index = DenseIndex(chunks, vectors())
        return len(self._index)

    def retrieve(self, question: str) -> list[RetrievalResult]:
        if not question.strip():
            raise ValueError("Question must contain text")
        index = self._index
        if not index:
            return []
        vector = self._embedding.encode([question], "query", 1)[0]
        return index.search(vector, self._config.top_k)

    def query(self, question: str) -> tuple[GeneratedAnswer, list[RetrievalResult]]:
        answer, retrieved, _ = self.query_with_timings(question)
        return answer, retrieved

    def query_with_timings(
        self, question: str
    ) -> tuple[GeneratedAnswer, list[RetrievalResult], QueryTimings]:
        started = perf_counter_ns()
        retrieved = self.retrieve(question)
        retrieved_at = perf_counter_ns()
        answer = generate_grounded(
            self._client, self._config.generation, question, retrieved
        )
        finished = perf_counter_ns()
        return (
            answer,
            retrieved,
            QueryTimings(
                retrieval_ms=(retrieved_at - started) / 1_000_000,
                generation_ms=(finished - retrieved_at) / 1_000_000,
                total_ms=(finished - started) / 1_000_000,
            ),
        )
