"""Ollama embeddings with Nomic's asymmetric search prefixes."""

from collections.abc import Sequence

from raglab.schemas import Chunk
from raglab.utilities.ollama import OllamaClient, OllamaError


def embed_chunks(
    client: OllamaClient, chunks: Sequence[Chunk], batch_size: int
) -> list[list[float]]:
    if batch_size < 1:
        raise ValueError("Embedding batch size must be positive")
    vectors: list[list[float]] = []
    for start in range(0, len(chunks), batch_size):
        batch = client.embed(
            [
                f"search_document: {chunk.text}"
                for chunk in chunks[start : start + batch_size]
            ]
        )
        if vectors and len(batch[0]) != len(vectors[0]):
            raise OllamaError("Ollama changed embedding dimensions between batches")
        vectors.extend(batch)
    return vectors


def embed_query(client: OllamaClient, question: str) -> list[float]:
    return client.embed([f"search_query: {question}"])[0]
