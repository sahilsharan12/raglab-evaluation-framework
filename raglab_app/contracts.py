"""Validated local application inputs and response shapes."""

from typing import Literal

from pydantic import Field, JsonValue, model_validator

from raglab.config import NonBlank
from raglab.pipelines.registry import PIPELINES
from raglab.schemas import Record

EmbeddingName = Literal[
    "nomic",
    "all-minilm-l6-v2",
    "bge-small-en-v1.5",
    "bge-base-en-v1.5",
    "e5-base-v2",
    "bge-m3",
]
GenerationName = Literal["qwen", "gemma3", "llama3.1"]
CorpusName = Literal["sample", "geoai"]
ChunkStrategy = Literal["fixed", "recursive", "semantic", "parent_child"]
DatasetName = Literal["challenge", "geoai", "squad", "hotpotqa", "ragbench"]
JobState = Literal[
    "queued", "running", "completed", "failed", "cancelled", "interrupted"
]
JsonObject = dict[str, JsonValue]


class PipelineRequest(Record):
    architecture: str = "dense"
    embedding: EmbeddingName = "nomic"
    generation: GenerationName = "qwen"
    chunking: ChunkStrategy = "fixed"
    size: int = Field(default=1000, ge=128, le=1800)
    overlap: int = Field(default=200, ge=0, le=500)
    top_k: int = Field(default=3, ge=1, le=6)
    candidates: int = Field(default=12, ge=1, le=32)
    timeout_seconds: float = Field(default=60, ge=2, le=90, allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_settings(self):
        if self.architecture not in PIPELINES:
            raise ValueError("Unknown architecture")
        if self.overlap >= self.size or self.candidates < self.top_k:
            raise ValueError("Overlap must be below size and candidates at least top-k")
        return self


class QueryRequest(Record):
    question: NonBlank = Field(max_length=1500)
    corpus: CorpusName = "sample"
    settings: PipelineRequest = Field(default_factory=PipelineRequest)


class ComparisonRequest(QueryRequest):
    # Each entry varies only the architecture; the other settings are shared.
    architectures: list[str] = Field(min_length=2, max_length=4)

    @model_validator(mode="after")
    def validate_architectures(self):
        if (
            len(set(self.architectures)) != len(self.architectures)
            or set(self.architectures) - PIPELINES.keys()
        ):
            raise ValueError("Select distinct registry architectures")
        return self


class JobRequest(Record):
    kind: Literal["benchmark", "optimization"] = "benchmark"
    dataset: DatasetName = "challenge"
    settings: list[PipelineRequest] = Field(
        default_factory=lambda: [PipelineRequest()], min_length=1, max_length=4
    )
    case_limit: int = Field(default=2, ge=1, le=5)
    timeout_seconds: int = Field(default=120, ge=10, le=300)
    max_llm_calls: int = Field(default=12, ge=1, le=30)
    trials: int = Field(default=3, ge=1, le=5)

    @model_validator(mode="after")
    def validate_kind(self):
        if self.kind == "optimization":
            if len(self.settings) != 1 or self.settings[0].architecture not in {
                "dense",
                "sparse",
                "hybrid",
                "hybrid-rerank",
                "parent-child",
                "graph",
            }:
                raise ValueError(
                    "Optimization requires one retrieval-only architecture"
                )
        identities = {item.model_dump_json() for item in self.settings}
        if len(identities) != len(self.settings):
            raise ValueError("Select distinct benchmark configurations")
        return self


class Health(Record):
    status: Literal["ok", "degraded"]
    queue: bool
    ollama: bool | None = None
    mlflow: bool | None = None


class RegistryItem(Record):
    id: str
    label: str
    available: bool | None = None
    revision: str | None = None
    backend: str | None = None


class Registry(Record):
    architectures: list[RegistryItem]
    embeddings: list[RegistryItem]
    generators: list[RegistryItem]
    chunking: list[str]


class Provenance(Record):
    title: str
    url: str | None = None
    source: str | None = None
    start: int | None = None
    end: int | None = None
    parent_start: int | None = None
    parent_end: int | None = None


class Evidence(Record):
    id: str
    document_id: str
    rank: int
    score: float
    text: str
    cited: bool
    provenance: Provenance


class Answer(Record):
    architecture: str
    answer: str
    evidence: list[Evidence]
    timings: JsonObject
    execution: JsonObject
    models: JsonObject
    fingerprint: str
    metrics: JsonObject | None = None


class Result(Record):
    architecture: str
    result: Answer | None = None
    error: str | None = None


class Comparison(Record):
    results: list[Result]


class Dataset(Record):
    id: str
    counts: dict[str, int]
    fingerprints: dict[str, str]
    corpus_fingerprints: dict[str, str]
    rights: str | None = None
    notice: str | None = None


class Catalog(Record):
    corpora: list[JsonObject]
    datasets: list[Dataset]


class Job(Record):
    id: str
    kind: str
    dataset: str
    status: JobState
    created: str
    updated: str
    completed_cases: int = 0
    failed_cases: int = 0
    planned_cases: int | None = None
    error: str | None = None
    resumable: bool = False


class Run(Record):
    id: str
    kind: Literal["development", "validation", "held-out"]
    experiments: int
    completed: int
    datasets: list[str]
    mlflow_parent: str | None = None


class RunDetail(Record):
    run: Run
    summaries: JsonObject
    mlflow_children: dict[str, str] = Field(default_factory=dict)
    predictions_available: bool = False


class Evaluation(Record):
    run: Run
    aggregates: list[JsonObject]
    cases: list[JsonObject]


class Study(Record):
    id: str
    title: str
    trials: list[JsonObject]
    objectives: list[str]
    pareto: list[JsonObject]


class System(Record):
    cpu_percent: float | None
    memory_used_bytes: int | None
    memory_total_bytes: int | None
    disk_free_bytes: int | None
    disk_total_bytes: int | None
    cache_bytes: int | None
    gpu: list[JsonObject] | None
    ollama: bool
    mlflow: bool
    jobs: dict[str, int]
