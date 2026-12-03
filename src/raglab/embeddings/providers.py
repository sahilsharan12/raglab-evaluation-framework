"""Model-aware local embedding providers shared by retrieval and evaluation."""

from dataclasses import dataclass
from functools import cached_property, lru_cache
from pathlib import Path
from typing import Literal, Protocol

import numpy as np

from raglab.config import EmbeddingConfig
from raglab.datasets.acquisition import checksum
from raglab.embeddings.nomic import embed_chunks, embed_query
from raglab.schemas import Chunk
from raglab.utilities.ollama import OllamaClient, check_deadline, local_embedding_call

Purpose = Literal["query", "document", "similarity"]
_BGE_QUERY = "Represent this sentence for searching relevant passages: "


@dataclass(frozen=True)
class Profile:
    dimension: int
    max_tokens: int
    batch: int
    query_prefix: str = ""
    document_prefix: str = ""
    pooling: str = "mean"
    ollama_tag: str | None = None


PROFILES = {
    "nomic": Profile(
        768,
        2048,
        32,
        "search_query: ",
        "search_document: ",
        ollama_tag="nomic-embed-text:latest",
    ),
    "all-minilm-l6-v2": Profile(384, 256, 32, ollama_tag="all-minilm:l6-v2"),
    "bge-small-en-v1.5": Profile(384, 512, 32, _BGE_QUERY, pooling="cls"),
    "bge-base-en-v1.5": Profile(768, 512, 16, _BGE_QUERY, pooling="cls"),
    "e5-base-v2": Profile(768, 512, 16, "query: ", "passage: "),
    "bge-m3": Profile(1024, 8192, 4, pooling="cls", ollama_tag="bge-m3:latest"),
}


class EmbeddingProvider(Protocol):
    @property
    def identity(self) -> dict: ...
    @property
    def revision(self) -> str | None: ...
    def encode(
        self, texts: list[str], purpose: Purpose, batch_size: int
    ) -> list[list[float]]: ...


class LegacyNomic:
    def __init__(self, client):
        self.client = client
        self.revision = client.config.embedding_revision
        self.identity = {
            "backend": "ollama",
            "model": client.config.embedding_model,
            "revision": self.revision,
            "endpoint": str(client.config.endpoint),
            "profile": "legacy-nomic",
        }

    def encode(self, texts, purpose, batch_size):
        if purpose == "query":
            return [embed_query(self.client, text) for text in texts]
        if purpose == "similarity":
            return [
                vector
                for i in range(0, len(texts), batch_size)
                for vector in self.client.embed(texts[i : i + batch_size])
            ]
        chunks = [
            Chunk(id=str(i), document_id="embedding", text=text, index=i)
            for i, text in enumerate(texts)
        ]
        return embed_chunks(self.client, chunks, batch_size)


@lru_cache(maxsize=1)
def _onnx(model: Path, tokenizer: Path, artifacts: tuple[str, str]):
    try:
        import onnxruntime as ort
        from tokenizers import Tokenizer
    except ImportError as exc:
        raise ValueError("Local ONNX embeddings require the retrieval extra") from exc
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(model), sess_options=options, providers=["CPUExecutionProvider"]
    )
    encoder = Tokenizer.from_file(str(tokenizer))
    encoder.no_truncation()
    encoder.no_padding()
    return session, encoder


class LocalEmbedding:
    def __init__(self, client: OllamaClient, config: EmbeddingConfig):
        self.client = client
        self.config = config
        self.profile = PROFILES[config.model]
        self.backend = config.backend or (
            "ollama" if self.profile.ollama_tag else "onnx"
        )
        self.device = config.device or ("server" if self.backend == "ollama" else "cpu")
        if (self.backend, self.device) not in {("ollama", "server"), ("onnx", "cpu")}:
            raise ValueError(
                "This embedding backend does not support the requested device"
            )
        if self.backend == "ollama" and self.profile.ollama_tag is None:
            raise ValueError("This profile requires a local ONNX model and tokenizer")
        self.max_tokens = config.max_input_tokens or self.profile.max_tokens
        if self.max_tokens > self.profile.max_tokens:
            raise ValueError("Embedding input limit exceeds the model profile limit")
        if (
            self.backend == "ollama"
            and config.max_input_tokens is not None
            and config.max_input_tokens != self.profile.max_tokens
        ):
            raise ValueError(
                "Ollama enforces its own token limit with truncation disabled"
            )

    @cached_property
    def artifacts(self):
        model, tokenizer = self.config.onnx_model, self.config.tokenizer
        if not model or not tokenizer or not model.is_file() or not tokenizer.is_file():
            raise ValueError(
                "Configure existing local embedding ONNX and tokenizer files"
            )
        return checksum(model), checksum(tokenizer)

    @property
    def revision(self):
        if self.backend == "onnx":
            return self.config.revision or self.artifacts[0]
        return self.config.revision

    @cached_property
    def identity(self):
        return {
            "backend": self.backend,
            "model": self.config.model,
            "revision": self.revision,
            "device": self.device,
            "token_limit": self.max_tokens,
            "dimension": self.profile.dimension,
            "pooling": self.profile.pooling,
            "query_prefix": self.profile.query_prefix,
            "document_prefix": self.profile.document_prefix,
            "artifacts": list(self.artifacts) if self.backend == "onnx" else None,
            "endpoint": str(self.client.config.endpoint)
            if self.backend == "ollama"
            else None,
        }

    def _onnx_batch(self, batch):
        session, tokenizer = _onnx(
            self.config.onnx_model.resolve(),
            self.config.tokenizer.resolve(),
            self.artifacts,
        )
        encoded = tokenizer.encode_batch(batch)
        width = max(len(item.ids) for item in encoded)
        if width > self.max_tokens:
            raise ValueError(f"Embedding input exceeds {self.max_tokens} tokens")
        pad = tokenizer.token_to_id("[PAD]")
        if pad is None:
            pad = tokenizer.token_to_id("<pad>")
        if pad is None:
            raise ValueError("Embedding tokenizer has no recognized padding token")

        def padded(field, fill):
            return np.asarray(
                [
                    getattr(row, field) + [fill] * (width - len(row.ids))
                    for row in encoded
                ],
                dtype=np.int64,
            )

        mask = padded("attention_mask", 0)
        arrays = {
            "input_ids": padded("ids", pad),
            "attention_mask": mask,
            "token_type_ids": padded("type_ids", 0),
        }
        outputs = session.get_outputs()
        name = next(
            (
                name
                for name in (
                    "sentence_embedding",
                    "last_hidden_state",
                    "token_embeddings",
                )
                if any(spec.name == name for spec in outputs)
            ),
            None,
        )
        if name is None:
            raise ValueError("ONNX encoder lacks a recognized dense embedding output")
        vectors = np.asarray(
            session.run(
                [name], {spec.name: arrays[spec.name] for spec in session.get_inputs()}
            )[0]
        )
        if vectors.ndim == 3:
            vectors = (
                vectors[:, 0]
                if self.profile.pooling == "cls"
                else (vectors * mask[:, :, None]).sum(axis=1)
                / np.maximum(mask.sum(axis=1)[:, None], 1)
            )
        return vectors

    def encode(self, texts, purpose, batch_size):
        prefix = (
            self.profile.query_prefix
            if purpose == "query"
            else self.profile.document_prefix
        )
        # E5 uses the same query prefix on both sides for symmetric similarity.
        if purpose == "similarity":
            prefix = "query: " if self.config.model == "e5-base-v2" else ""
        size = min(batch_size, self.config.batch_size or self.profile.batch)
        vectors = []
        for start in range(0, len(texts), size):
            check_deadline()
            batch = [prefix + text for text in texts[start : start + size]]
            if self.backend == "ollama":
                encoded = self.client.embed(batch, model=self.profile.ollama_tag)
            else:
                with local_embedding_call():
                    encoded = self._onnx_batch(batch)
            matrix = np.asarray(encoded, dtype=float)
            if (
                matrix.shape != (len(batch), self.profile.dimension)
                or not np.isfinite(matrix).all()
            ):
                raise ValueError("Embedding model returned incompatible vectors")
            norms = np.linalg.norm(matrix, axis=1)
            if (norms == 0).any() or not np.isfinite(norms).all():
                raise ValueError("Embedding model returned invalid vector norms")
            vectors.extend((matrix / norms[:, None]).tolist())
        check_deadline()
        return vectors


def embedding_provider(
    client: OllamaClient, config: EmbeddingConfig | None
) -> EmbeddingProvider:
    return LegacyNomic(client) if config is None else LocalEmbedding(client, config)
