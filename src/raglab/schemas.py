"""Data contracts shared by pipelines and benchmarks."""

from typing import Annotated

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    JsonValue,
    model_validator,
)

from raglab.config import NonBlank

NonNegativeInt = Annotated[int, Field(ge=0)]
NonNegativeFloat = Annotated[FiniteFloat, Field(ge=0)]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Document(Record):
    id: NonBlank
    text: str = Field(min_length=1)
    metadata: dict[str, JsonValue] = Field(default_factory=dict)


class Chunk(Record):
    id: NonBlank
    document_id: NonBlank
    text: str = Field(min_length=1)
    index: NonNegativeInt
    metadata: dict[str, JsonValue] = Field(default_factory=dict)


class RetrievalResult(Record):
    chunk: Chunk
    rank: int = Field(ge=1)
    score: FiniteFloat


class InferenceStats(Record):
    total_duration_ns: NonNegativeInt | None = None
    load_duration_ns: NonNegativeInt | None = None
    prompt_eval_duration_ns: NonNegativeInt | None = None
    eval_duration_ns: NonNegativeInt | None = None
    prompt_tokens: NonNegativeInt | None = None
    output_tokens: NonNegativeInt | None = None


class GeneratedAnswer(Record):
    text: str = Field(min_length=1)
    model: NonBlank
    cited_chunk_ids: list[NonBlank] = Field(default_factory=list)
    inference: InferenceStats | None = None
    raw_response: str | None = None


class CallTrace(Record):
    stage: NonBlank
    latency_ms: NonNegativeFloat
    prompt_tokens: NonNegativeInt | None = None
    output_tokens: NonNegativeInt | None = None


class ExecutionTrace(Record):
    configuration: NonBlank
    settings: dict[str, JsonValue] = Field(default_factory=dict)
    events: list[dict[str, JsonValue]] = Field(default_factory=list)
    calls: list[CallTrace] = Field(default_factory=list)
    llm_calls: NonNegativeInt = 0
    embedding_calls: NonNegativeInt = 0
    prompt_tokens: NonNegativeInt = 0
    output_tokens: NonNegativeInt = 0
    token_usage_complete: bool = True
    planning_ms: NonNegativeFloat = 0
    context_chars: NonNegativeInt = 0


class QueryTimings(Record):
    retrieval_ms: NonNegativeFloat
    generation_ms: NonNegativeFloat
    total_ms: NonNegativeFloat


class EvidencePassage(Record):
    document_id: NonBlank
    start_char: int = Field(ge=0)
    end_char: int = Field(gt=0)
    text: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_offsets(self) -> "EvidencePassage":
        if self.end_char - self.start_char != len(self.text):
            raise ValueError("Passage length must match its offsets")
        return self


class BenchmarkCase(Record):
    case_id: NonBlank
    question: NonBlank
    reference_answer: NonBlank
    expected_source_ids: list[NonBlank] = Field(default_factory=list)
    expected_chunk_ids: list[NonBlank] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_targets(self) -> "BenchmarkCase":
        if self.expected_source_ids or self.expected_chunk_ids:
            if self.reference_answer == "ABSTAIN":
                raise ValueError("An abstention case cannot have relevance targets")
        elif self.reference_answer != "ABSTAIN":
            raise ValueError("Provide at least one expected source or chunk ID")
        return self


class BenchmarkRecord(Record):
    run_id: NonBlank
    configuration_id: NonBlank
    case_id: NonBlank
    question: NonBlank
    reference_answer: str | None = None
    retrieved: list[RetrievalResult] = Field(default_factory=list)
    answer: GeneratedAnswer
    latency_ms: NonNegativeFloat
    indexing_ms: NonNegativeFloat | None = None
    query_timings: QueryTimings | None = None
    expected_source_ids: list[NonBlank] = Field(default_factory=list)
    expected_chunk_ids: list[NonBlank] = Field(default_factory=list)
    execution: ExecutionTrace | None = None
    index_execution: ExecutionTrace | None = None
    metrics: dict[str, FiniteFloat] = Field(default_factory=dict)
