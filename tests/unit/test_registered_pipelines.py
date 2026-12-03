import json
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

from raglab.config import DenseConfig, PipelineConfig, RagLabConfig, load_config
from raglab.pipelines.calculator import calculate
from raglab.pipelines.registry import PIPELINES, create_pipeline
from raglab.retrieval.dense import DenseIndex
from raglab.retrieval.local import BM25, FaissIndex, SectionGraph, fuse
from raglab.retrieval.rerank import cross_encode
from raglab.schemas import Chunk
from raglab.utilities.ollama import OllamaClient, OllamaError


@pytest.fixture
def sources(tmp_path):
    a = tmp_path / "a.txt"
    b = tmp_path / "b.txt"
    c = tmp_path / "c.txt"
    a.write_text(
        "Sentinel Band 8 has resolution of 10 metres. Foxtrot calibration links orbit metadata."
    )
    b.write_text("Foxtrot calibration uses the reference observatory.")
    c.write_text("Landsat has a different resolution.")
    return [a, b, c]


@pytest.mark.parametrize("name", PIPELINES)
def test_registry_execution_and_grounding(name, sources, monkeypatch):
    expanded = []
    plans = []
    grounded = []

    def handler(request):
        body = json.loads(request.content)
        if request.url.path == "/api/embed":
            expanded.extend(body["input"])
            return httpx.Response(
                200, json={"embeddings": [[1, 0] for _ in body["input"]]}
            )
        instructions = body["system"]
        prompt = json.loads(body["prompt"])
        if instructions.startswith("Return a JSON decision"):
            plans.append(instructions)
            if "Select a tool" in instructions:
                decision = (
                    {"tool": "calculator", "argument": "4 + 6"}
                    if len(plans) == 1
                    else {"tool": "hybrid", "argument": "Sentinel"}
                )
            elif "Select dense" in instructions:
                decision = {"route": "sparse", "rationale": "Named exact symbol"}
            elif "hypothetical" in instructions:
                decision = {
                    "hypothetical": "Imaginary text that must stay out of evidence"
                }
            elif "distinct" in instructions:
                decision = {"queries": ["Foxtrot", "resolution", "Foxtrot"]}
            elif "draft" in instructions and "accurate" in instructions:
                decision = {"sufficient": False}
            else:
                decision = {"query": "Foxtrot"}
        else:
            grounded.append(prompt)
            assert "Imaginary text" not in str(prompt)
            assert all("chunk_id" in row for row in prompt["evidence"])
            decision = {"answer": "10 metres", "citations": ["[1]"]}
        return httpx.Response(
            200,
            json={
                "done": True,
                "response": json.dumps(decision),
                "prompt_eval_count": 20,
                "eval_count": 5,
            },
        )

    if name == "hybrid-rerank":

        def rerank(question, rows, model, tokenizer, limit):
            return [
                row.model_copy(update={"rank": rank})
                for rank, row in enumerate(reversed(rows), 1)
            ][:limit]

        monkeypatch.setattr("raglab.pipelines.registry.cross_encode", rerank)

    config = load_config(Path("configs/pipelines") / f"{name}.yaml")
    assert config.pipeline.name == name
    with OllamaClient(config.ollama, transport=httpx.MockTransport(handler)) as client:
        pipeline = create_pipeline(client, config)
        assert pipeline.index_documents(sources) == 3
        answer, rows, timings = pipeline.query_with_timings(
            "Sentinel Band 8 resolution"
        )
    assert answer.text == "10 metres" and answer.cited_chunk_ids == [rows[0].chunk.id]
    assert pipeline.execution.llm_calls == len(plans) + len(grounded)
    assert pipeline.execution.prompt_tokens == 20 * pipeline.execution.llm_calls
    assert timings.total_ms >= timings.retrieval_ms >= 0
    if name in {"sparse", "graph"}:
        assert not expanded
    if name == "graph":
        assert any(event.get("edges") for event in pipeline.execution.events)
    if name == "hyde":
        assert (
            "search_document: Imaginary text that must stay out of evidence" in expanded
        )
    if name == "multi-hop":
        assert len(plans) == 1 and "search_query: Foxtrot" in expanded
    if name == "corrective":
        assert len(plans) == 2 and any(
            event.get("backend") == "hybrid" for event in pipeline.execution.events
        )
    if name == "self-reflective":
        assert len(grounded) == 2 and "untrusted_draft_or_calculation" in grounded[-1]
    if name == "adaptive":
        assert any(
            event.get("route") == "sparse" for event in pipeline.execution.events
        )
    if name == "agentic":
        assert any(
            event.get("outcome") == {"expression": "4 + 6", "value": 10.0}
            for event in pipeline.execution.events
        )
    if name == "parent-child":
        assert (
            grounded[0]["evidence"][0]["context_chunk_id"]
            == rows[0].chunk.metadata["parent_id"]
        )


def test_retrievers_rank_and_graph_adds_neighbor():
    chunks = [
        Chunk(id="a", document_id="one", text="Sentinel Foxtrot", index=0),
        Chunk(id="b", document_id="two", text="Foxtrot observatory", index=0),
        Chunk(id="c", document_id="three", text="Sentinel", index=0),
    ]
    bm = BM25(chunks)
    assert bm.search("Sentinel", 3)[0].chunk.id == "c"
    assert bm.search("missing", 3) == []
    rows, edges = SectionGraph(bm).search(bm.search("observatory", 1), 3, 1)
    assert [row.chunk.id for row in rows] == ["b", "a"]
    assert edges == [{"from": "b", "to": "a", "relation": "foxtrot"}]
    lexical, other = bm.search("Sentinel", 3), bm.search("Foxtrot", 3)
    combined = fuse([lexical, other], 3)
    assert combined[0].chunk.id == "a"
    assert combined[0].score == pytest.approx(1 / 61 + 1 / 62)


def test_faiss_consistent_with_numpy():
    pytest.importorskip("faiss")
    chunks = [Chunk(id=str(i), document_id="d", text="row", index=i) for i in range(4)]
    vectors = [[3, 0], [2, 0], [0, 4], [-5, 0]]
    expected = DenseIndex(chunks, vectors).search([2, 1], 3)
    observed = FaissIndex(chunks, vectors).search([2, 1], 3)
    assert [row.chunk.id for row in observed] == [row.chunk.id for row in expected]
    assert [row.score for row in observed] == pytest.approx(
        [row.score for row in expected]
    )


def test_cross_encoder_joint_input_and_rank(tmp_path, monkeypatch):
    model = tmp_path / "model.onnx"
    tokenizer = tmp_path / "tokenizer.json"
    model.touch()
    tokenizer.touch()
    chunks = [
        Chunk(id=str(i), document_id="d", text=f"passage {i}", index=i)
        for i in range(2)
    ]
    candidates = DenseIndex(chunks, [[1, 0], [0, 1]]).search([1, 0], 2)

    class Encoder:
        def encode_batch(self, pairs):
            assert pairs == [("question", "passage 0"), ("question", "passage 1")]
            return [
                SimpleNamespace(ids=[i], attention_mask=[1], type_ids=[0])
                for i in (1, 2)
            ]

    class Session:
        def get_inputs(self):
            return [SimpleNamespace(name="input_ids")]

        def run(self, names, inputs):
            assert names == ["logits"]
            assert inputs["input_ids"].tolist() == [[1], [2]]
            return [np.array([[-1.0], [2.5]])]

    monkeypatch.setattr(
        "raglab.retrieval.rerank._load", lambda *_: (Session(), Encoder())
    )
    assert cross_encode("question", candidates, model, tokenizer, 1)[0].chunk.id == "1"
    with pytest.raises(ValueError, match="existing local"):
        cross_encode("question", candidates, None, tokenizer, 1)


@pytest.mark.parametrize(
    "expression", ["__import__('os')", "2**64", "x + 1", "[1][0]", "1/0", "1e500"]
)
def test_calculator_rejects_non_arithmetic_or_unsafe_values(expression):
    with pytest.raises(ValueError):
        calculate(expression)


def test_budget_failure_citations_cache_and_timeout(sources):
    calls = []
    timeout = False

    def handler(request):
        calls.append(request)
        if timeout:
            raise httpx.ReadTimeout("fixture")
        if request.url.path == "/api/embed":
            return httpx.Response(
                200,
                json={
                    "embeddings": [[1, 0] for _ in json.loads(request.content)["input"]]
                },
            )
        body = (
            {"query": "Foxtrot"}
            if "Return a JSON decision" in json.loads(request.content)["system"]
            else {
                "answer": "invented",
                "citations": ["fabricated-id"],
            }
        )
        return httpx.Response(200, json={"done": True, "response": json.dumps(body)})

    with OllamaClient(
        RagLabConfig().ollama, transport=httpx.MockTransport(handler)
    ) as client:
        config = RagLabConfig(
            dense=DenseConfig(top_k=2),
            pipeline=PipelineConfig(max_llm_calls=1, timeout_seconds=0.5),
        )
        pool = OrderedDict()
        dense = create_pipeline(client, config, "dense", index_pool=pool)
        dense.index_documents(sources)
        other = create_pipeline(client, config, "hybrid", index_pool=pool)
        other.index_documents(sources)
        assert other.index_execution.embedding_calls == 0
        assert any(event["cache_hit"] for event in other.index_execution.events)
        with pytest.raises(OllamaError, match="unknown evidence"):
            dense.query("Sentinel")
        assert not dense.execution.token_usage_complete
        rewrite = create_pipeline(client, config, "query-rewrite", index_pool=pool)
        rewrite.index_documents(sources)
        with pytest.raises(OllamaError, match="budget exhausted"):
            rewrite.query("Sentinel")
        assert rewrite.execution.llm_calls == 1
        timeout = True
        with pytest.raises(OllamaError, match="timed out"):
            dense.query("Sentinel")
        assert calls[-1].extensions["timeout"]["read"] <= 0.5
