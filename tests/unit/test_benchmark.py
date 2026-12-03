import json
from pathlib import Path

import httpx
import pytest

from raglab.chunking.fixed import chunk_document
from raglab.config import ChunkingConfig, DenseConfig, OllamaConfig
from raglab.evaluation.retrieval import retrieval_metrics
from raglab.experiments.dense_benchmark import (
    load_cases,
    run_benchmark,
    write_records,
)
from raglab.ingestion.text import load_text_documents
from raglab.pipelines.dense import DensePipeline
from raglab.schemas import BenchmarkRecord
from raglab.utilities.ollama import OllamaClient

ROOT = Path(__file__).resolve().parents[2]
SOURCES = ROOT / "data/raw/sample"
CASES = ROOT / "data/benchmarks/sample.jsonl"


def test_portable_ids_across_checkouts(tmp_path):
    case = load_cases(CASES)[0]
    original = SOURCES / "sentinel2.txt"
    for checkout, newline in [("checkout-one", "\n"), ("checkout-two", "\r\n")]:
        directory = tmp_path / checkout
        directory.mkdir()
        copy = directory / original.name
        copy.write_bytes(
            original.read_text(encoding="utf-8").replace("\n", newline).encode()
        )
        doc = load_text_documents([copy])[0]
        assert doc.id == case.expected_source_ids[0]
        assert doc.metadata["source"] == str(copy)


def test_long_document_exercises_default_overlap():
    source = ROOT / "tests/fixtures/field-log.txt"
    document = load_text_documents([source])[0]
    chunks = chunk_document(document, ChunkingConfig())
    assert len(chunks) >= 3
    assert chunks[-1].metadata["end_char"] == len(document.text)
    for left, right in zip(chunks, chunks[1:], strict=False):
        assert len(left.text) == 1000
        assert left.text[-200:] == right.text[:200]
        assert left.metadata["end_char"] - right.metadata["start_char"] == 200


def test_mocked_benchmark_reuses_index_and_writes_records(tmp_path):
    calls = []
    answers = iter(["10 metres", "16 days", "(NIR - RED) / (NIR + RED)"])

    def handler(request):
        payload = json.loads(request.content)
        if request.url.path == "/api/embed":
            inputs = payload["input"]
            calls.append(inputs)
            if len(inputs) == 3:
                return httpx.Response(
                    200, json={"embeddings": [[1, 0], [0, 1], [-1, 0]]}
                )
            vectors = {"Band 8": [1, 0], "Landsat": [0.5, 1], "NDVI": [1, 0]}
            vector = next(v for key, v in vectors.items() if key in inputs[0])
            return httpx.Response(200, json={"embeddings": [vector]})
        answer = json.dumps({"answer": next(answers), "citations": ["[1]"]})
        return httpx.Response(200, json={"response": answer, "done": True})

    cases = load_cases(CASES)
    documents = [SOURCES / f"{case.case_id}.txt" for case in cases]
    with OllamaClient(OllamaConfig(), transport=httpx.MockTransport(handler)) as client:
        records = run_benchmark(
            DensePipeline(client, DenseConfig(top_k=2)), documents, cases, run_id="mock"
        )

    assert len(calls) == 4
    assert all(item.startswith("search_document: ") for item in calls[0])
    assert all(batch[0].startswith("search_query: ") for batch in calls[1:])
    assert [row.answer.text for row in records] == [
        case.reference_answer for case in cases
    ]
    assert [row.metrics["recall_at_k"] for row in records] == [1, 1, 0]
    assert [row.metrics["reciprocal_rank"] for row in records] == [1, 1, 0]
    assert len({row.indexing_ms for row in records}) == 1
    for row in records:
        timings = row.query_timings
        assert row.latency_ms == timings.total_ms
        assert timings.total_ms == pytest.approx(
            timings.retrieval_ms + timings.generation_ms
        )
    first = records[0].retrieved[0]
    first.rank = 2
    metrics = retrieval_metrics(
        [first, first], [first.chunk.document_id], [first.chunk.id, "missing"]
    )
    assert metrics == {"recall_at_k": pytest.approx(2 / 3), "reciprocal_rank": 0.5}

    output = tmp_path / "nested" / "records.jsonl"
    write_records(output, records)
    assert [
        BenchmarkRecord.model_validate_json(line)
        for line in output.read_text().splitlines()
    ] == records


@pytest.mark.parametrize(
    ("contents", "message"),
    [
        ("\n", "no benchmark cases"),
        ("{}\n", ":1:"),
        (
            CASES.read_text().splitlines()[0] + "\n" + CASES.read_text(),
            "duplicate case_id",
        ),
    ],
)
def test_invalid_jsonl_cases(tmp_path, contents, message):
    path = tmp_path / "cases.jsonl"
    path.write_text(contents, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_cases(path)
