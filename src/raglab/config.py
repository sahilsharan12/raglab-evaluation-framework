"""Load and validate experiment configuration."""

from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    StringConstraints,
    model_validator,
)

NonBlank = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
OLLAMA_TEMPLATE_RESERVE = 256
Seconds = Annotated[float, Field(gt=0, allow_inf_nan=False)]


class OllamaConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    endpoint: HttpUrl = Field(default="http://localhost:11434", validate_default=True)
    connect_timeout_seconds: Seconds = 5.0
    timeout_seconds: Seconds = 120.0
    generation_model: NonBlank = "qwen3.5:9b"
    embedding_model: NonBlank = "nomic-embed-text"
    embedding_revision: NonBlank | None = None


class ChunkingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    size: int = Field(default=1000, gt=0, strict=True)
    overlap: int = Field(default=200, ge=0, strict=True)
    strategy: Literal["fixed", "recursive", "semantic", "parent_child"] = "fixed"
    semantic_threshold: float = Field(default=0.55, ge=-1, le=1, allow_inf_nan=False)
    parent_size: int = Field(default=1800, gt=0, strict=True)
    parent_overlap: int = Field(default=300, ge=0, strict=True)

    @model_validator(mode="after")
    def validate_overlap(self) -> "ChunkingConfig":
        if self.overlap >= self.size:
            raise ValueError("chunk overlap must be smaller than chunk size")
        if self.strategy == "parent_child" and (
            self.parent_size <= self.size or self.parent_overlap >= self.parent_size
        ):
            raise ValueError("Parent size must exceed child size and parent overlap")
        return self


class GenerationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    temperature: float = Field(default=0, ge=0, allow_inf_nan=False)
    think: bool = False
    context_window: int = Field(default=4096, gt=0, strict=True)
    max_output_tokens: int = Field(default=512, gt=0, strict=True)

    @model_validator(mode="after")
    def validate_token_budget(self) -> "GenerationConfig":
        if self.max_output_tokens + OLLAMA_TEMPLATE_RESERVE >= self.context_window:
            raise ValueError("context window must fit the output and template reserves")
        return self


class EmbeddingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model: Literal[
        "nomic",
        "all-minilm-l6-v2",
        "bge-small-en-v1.5",
        "bge-base-en-v1.5",
        "e5-base-v2",
        "bge-m3",
    ]
    backend: Literal["ollama", "onnx"] | None = None
    revision: NonBlank | None = None
    onnx_model: Path | None = None
    tokenizer: Path | None = None
    device: Literal["cpu", "server"] | None = None
    batch_size: int | None = Field(default=None, ge=1, le=128)
    max_input_tokens: int | None = Field(default=None, ge=8)


class DenseConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    embedding: EmbeddingConfig | None = None
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    embedding_batch_size: int = Field(default=32, gt=0, strict=True)
    top_k: int = Field(default=3, gt=0, strict=True)
    cache_dir: Path | None = None


class PipelineConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: NonBlank = "dense"
    dense_backend: Literal["numpy", "faiss"] = "numpy"
    candidates: int = Field(default=12, ge=1, le=64)
    fusion_constant: int = Field(default=60, ge=1, le=200)
    dense_weight: float = Field(default=0.5, gt=0, lt=1)
    relevance_threshold: float | None = Field(default=None, allow_inf_nan=False)
    max_queries: int = Field(default=3, ge=1, le=8)
    max_hops: int = Field(default=2, ge=1, le=5)
    max_llm_calls: int = Field(default=6, ge=1, le=16)
    timeout_seconds: Seconds = 90
    cross_encoder_model: Path | None = None
    cross_encoder_tokenizer: Path | None = None


class RagLabConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    pipeline: PipelineConfig = Field(default_factory=PipelineConfig)
    ollama: OllamaConfig = Field(default_factory=OllamaConfig)
    dense: DenseConfig = Field(default_factory=DenseConfig)


def load_config(path: str | Path) -> RagLabConfig:
    """Read a YAML file containing a RAGLab configuration mapping."""
    with Path(path).open(encoding="utf-8") as config_file:
        return RagLabConfig.model_validate(yaml.safe_load(config_file))
