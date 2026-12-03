import pytest
from pydantic import ValidationError

from raglab.schemas import (
    BenchmarkRecord,
    Chunk,
    Document,
    GeneratedAnswer,
    RetrievalResult,
)


def test_benchmark_record_json_round_trip():
    document = Document(id="source", text="Some evidence", metadata={"page": 2})
    chunk = Chunk(id="c0", document_id=document.id, text=document.text, index=0)
    result = RetrievalResult(chunk=chunk, rank=1, score=0.42)
    answer = GeneratedAnswer(text="An answer", model="test", cited_chunk_ids=[chunk.id])
    record = BenchmarkRecord(
        run_id="run",
        configuration_id="baseline",
        case_id="case",
        question="What is the answer?",
        retrieved=[result],
        answer=answer,
        latency_ms=4,
        metrics={"accuracy": 1},
    )
    assert BenchmarkRecord.model_validate_json(record.model_dump_json()) == record


def test_reject_invalid_retrieval_rank():
    chunk = Chunk(id="c0", document_id="source", text="Evidence", index=0)
    with pytest.raises(ValidationError, match="rank"):
        RetrievalResult(chunk=chunk, rank=0, score=1)
