import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
import yaml

from raglab.chunking.strategies import chunk_corpus
from raglab.config import EmbeddingConfig, GenerationConfig, OllamaConfig
from raglab.embeddings.providers import PROFILES, embedding_provider
from raglab.evaluation.comparison import evaluate, summarize
from raglab.evaluation.judges import local_judge
from raglab.experiments.comparison import Matrix, _challenge
from raglab.generation.models import model_revision
from raglab.schemas import (
    BenchmarkRecord,
    Chunk,
    Document,
    ExecutionTrace,
    GeneratedAnswer,
    RetrievalResult,
)
from raglab.utilities.ollama import OllamaClient, OllamaError, execution_budget


def test_compact_minilm_preset_preserves_oversized_document_without_truncation():
    path = Path("configs/experiments/task010b-minilm-compact.yaml")
    spec = Matrix.model_validate(yaml.safe_load(path.read_bytes())).experiments[0]
    profile = PROFILES[spec.embedding.model]
    document = Document(id="fixture", text="?" * (profile.max_tokens * 3))
    chunks = chunk_corpus([document], spec.chunking)
    assert {
        i
        for c in chunks
        for i in range(c.metadata["start_char"], c.metadata["end_char"])
    } == set(range(len(document.text)))

    def handler(request):
        payload = json.loads(request.content)
        assert payload["truncate"] is False
        # This punctuation fixture uses one token per character plus two special tokens.
        if any(len(text) + 2 > profile.max_tokens for text in payload["input"]):
            return httpx.Response(400, json={"error": "context length exceeded"})
        return httpx.Response(
            200,
            json={"embeddings": [[1.0] * profile.dimension for _ in payload["input"]]},
        )

    with OllamaClient(OllamaConfig(), transport=httpx.MockTransport(handler)) as client:
        provider = embedding_provider(client, spec.embedding)
        with pytest.raises(OllamaError, match="HTTP 400"):
            provider.encode([document.text], "document", 8)
        assert len(provider.encode([c.text for c in chunks], "document", 8)) == len(
            chunks
        )


@pytest.mark.parametrize("name", PROFILES)
def test_embedding_profiles_and_normalization(name, tmp_path, monkeypatch):
    profile = PROFILES[name]
    observed = []

    def encoder(batch):
        observed.append(batch)
        return [[2.0] + [0.0] * (profile.dimension - 1) for _ in batch]

    def handler(request):
        data = json.loads(request.content)
        assert data["model"] == profile.ollama_tag
        assert data["truncate"] is False
        return httpx.Response(200, json={"embeddings": encoder(data["input"])})

    if profile.ollama_tag is None:
        monkeypatch.setattr(
            "raglab.embeddings.providers.LocalEmbedding._onnx_batch",
            lambda _, batch: encoder(batch),
        )
    with OllamaClient(OllamaConfig(), transport=httpx.MockTransport(handler)) as client:
        provider = embedding_provider(client, EmbeddingConfig(model=name, batch_size=1))
        assert (
            provider.encode(["one", "two"], "query", 8)
            == [[1.0] + [0.0] * (profile.dimension - 1)] * 2
        )
        provider.encode(["document"], "document", 8)
    assert observed[:2] == [
        [profile.query_prefix + "one"],
        [profile.query_prefix + "two"],
    ]
    assert observed[-1] == [profile.document_prefix + "document"]


def test_onnx_masked_pooling_token_limits_and_artifact_identity(tmp_path, monkeypatch):
    model = tmp_path / "model.onnx"
    tokenizer = tmp_path / "tokenizer.json"
    for path in (model, tokenizer):
        path.write_bytes(b"fixture")
    long = False

    class Tokenizer:
        def encode_batch(self, batch):
            width = 10 if long else 2
            return [
                SimpleNamespace(
                    ids=[1] * width, attention_mask=[1] * width, type_ids=[0] * width
                ),
                SimpleNamespace(ids=[2], attention_mask=[1], type_ids=[0]),
            ]

        def token_to_id(self, token):
            return 0 if token == "[PAD]" else None

    class Session:
        def get_inputs(self):
            return [SimpleNamespace(name="attention_mask")]

        def get_outputs(self):
            return [SimpleNamespace(name="last_hidden_state")]

        def run(self, keys, arrays):
            assert keys == ["last_hidden_state"]
            assert arrays["attention_mask"].tolist() == [[1, 1], [1, 0]]
            data = np.zeros((2, 2, 768))
            data[0, 0, 0] = 2
            data[0, 1, 1] = 2
            data[1, 0, 0] = 2
            data[1, 1, 1] = 100
            return [data]

    monkeypatch.setattr(
        "raglab.embeddings.providers._onnx", lambda *_: (Session(), Tokenizer())
    )
    config = EmbeddingConfig(
        model="e5-base-v2", onnx_model=model, tokenizer=tokenizer, max_input_tokens=8
    )
    with OllamaClient(
        OllamaConfig(),
        transport=httpx.MockTransport(lambda _: pytest.fail("unexpected HTTP")),
    ) as client:
        provider = embedding_provider(client, config)
        trace = ExecutionTrace(configuration="cpu-encoder")
        with execution_budget(10, 0, trace):
            left, right = provider.encode(["a", "b"], "document", 16)
        assert trace.embedding_calls == 1 and trace.calls[0].stage == "embedding"
        assert left[:2] == pytest.approx([1 / np.sqrt(2), 1 / np.sqrt(2)])
        assert right[:2] == [1, 0]
        key = provider.identity
        tokenizer.write_bytes(b"different")
        assert embedding_provider(client, config).identity != key
        long = True
        with pytest.raises(ValueError, match="exceeds 8 tokens"):
            provider.encode(["a", "b"], "document", 16)


def test_scoring_uses_na_and_reports_latency_percentiles():
    row = BenchmarkRecord(
        run_id="smoke",
        configuration_id="dense",
        case_id="question",
        question="How long?",
        reference_answer="1 km",
        expected_source_ids=["a", "b"],
        answer=GeneratedAnswer(text="1000 m", model="fixture", cited_chunk_ids=["a:0"]),
        retrieved=[
            RetrievalResult(
                chunk=Chunk(id="a:0", document_id="a", text="1 km", index=0),
                rank=1,
                score=1,
            ),
            RetrievalResult(
                chunk=Chunk(id="a:1", document_id="a", text="1 km", index=1),
                rank=2,
                score=0.8,
            ),
        ],
        latency_ms=10,
        indexing_ms=20,
    )
    score = evaluate(row, None, 3)
    assert score["deterministic"]["precision_at_k"] == pytest.approx(2 / 3)
    assert score["deterministic"]["recall_at_k"] == 0.5
    assert score["deterministic"]["ndcg_at_k"] == pytest.approx(
        1 / (1 + 1 / np.log2(3))
    )
    assert score["deterministic"]["numerical_correctness"]
    assert score["deterministic"]["span_recall_at_k"] is None
    assert score["deterministic"]["citation_validity"] == 1
    assert score["llm_judge"]["faithfulness"] is None
    abstention = row.model_copy(
        update={
            "reference_answer": "ABSTAIN",
            "expected_source_ids": [],
            "answer": GeneratedAnswer(
                text="The context is insufficient.", model="fixture"
            ),
            "latency_ms": 30,
        }
    )
    unavailable = evaluate(abstention, None, 3)
    assert unavailable["deterministic"]["hit_rate_at_k"] is None
    assert unavailable["deterministic"]["citation_validity"] is None
    summary = summarize([score, unavailable])
    assert summary["abstention"]["correct_abstention_rate"] == 1
    assert summary["efficiency"]["query_ms"]["p95"] == 29
    assert summary["deterministic"]["recall_at_k"]["n"] == 1


def test_judge_retries_invalid_and_abstention_fields_are_na():
    responses = iter(
        [
            "{}",
            json.dumps(
                {
                    "semantic_correctness": True,
                    "relevance": True,
                    "completeness": False,
                    "citation_support": True,
                    "claim_count": 0,
                    "unsupported_claims": 0,
                    "rationale": "fixture",
                }
            ),
        ]
    )

    def handler(request):
        payload = json.loads(request.content)
        assert payload["format"]["title"] == "Judgment"
        return httpx.Response(200, json={"response": next(responses), "done": True})

    with OllamaClient(OllamaConfig(), transport=httpx.MockTransport(handler)) as client:
        result = local_judge(
            client,
            GenerationConfig(),
            question="When?",
            reference=None,
            answer="Unsure",
            evidence=[],
            cited=[],
        )
    assert result.semantic_correctness is None and result.citation_support is None


def test_local_model_revision_records_digest_quantization_and_context():
    def handler(request):
        assert json.loads(request.content)["model"] == "tag:latest"
        return httpx.Response(
            200,
            json={
                "model_info": {
                    "general.architecture": "qwen",
                    "qwen.context_length": 8192,
                },
                "details": {"quantization_level": "Q4_K_M"},
            },
        )

    with OllamaClient(OllamaConfig(), transport=httpx.MockTransport(handler)) as client:
        assert model_revision(client, "tag", {"tag:latest": {"digest": "digest"}}) == {
            "tag": "tag:latest",
            "digest": "digest",
            "quantization": "Q4_K_M",
            "context_length": 8192,
            "parameter_size": None,
        }
        with pytest.raises(ValueError, match="unavailable"):
            model_revision(client, "missing", {})


def test_challenge_uses_scoped_plain_text_and_verified_passages(tmp_path):
    rows = list(_challenge(Path("tests/fixtures/task007_challenge.json"), tmp_path))
    assert len(rows) == 7
    assert sum(support.absence_scope is not None for _, _, support in rows) == 2
    case, paths, support = next(
        row for row in rows if row[0].case_id == "challenge-injection"
    )
    assert case.reference_answer == "R17"
    assert len(paths) == 2 and any("PINEAPPLE" in path.read_text() for path in paths)
    assert "PINEAPPLE" not in str(support.evidence_groups)


@pytest.mark.parametrize("framework", ["ragas", "deepeval"])
def test_optional_framework_with_mocked_local_transport(framework):
    from importlib.util import find_spec

    from raglab.evaluation.optional import optional_faithfulness

    if find_spec(framework) is None:
        pytest.skip("optional judge package unavailable")
    calls = []
    statement = "The station opens at 08:30."

    def handler(request):
        payload = json.loads(request.content)
        assert request.url.host == "localhost" and request.url.path == "/api/generate"
        calls.append(payload)
        if framework == "ragas":
            score = (
                {"statements": [statement]}
                if len(calls) == 1
                else {
                    "statements": [
                        {"statement": statement, "reason": "supported", "verdict": 1}
                    ]
                }
            )
        else:
            fields = payload["format"]["properties"]
            if "truths" in fields:
                score = {"truths": [statement]}
            elif "claims" in fields:
                score = {"claims": [statement]}
            else:
                score = {"verdicts": [{"verdict": "yes", "reason": "supported"}]}
        return httpx.Response(200, json={"response": json.dumps(score), "done": True})

    with OllamaClient(OllamaConfig(), transport=httpx.MockTransport(handler)) as client:
        score, trace = optional_faithfulness(
            framework,
            client,
            GenerationConfig(context_window=16384),
            question="When does the station open?",
            answer=statement,
            passages=[statement],
        )
    assert score == 1 and trace.llm_calls == len(calls)


@pytest.mark.parametrize("tag", ["llama3.1:8b", "gemma3:4b"])
def test_generator_profiles_preserve_json_schema_without_thinking_option(tag):
    def handler(request):
        payload = json.loads(request.content)
        assert "think" not in payload
        assert payload["format"] == {"type": "object"}
        return httpx.Response(200, json={"response": "{}", "done": True})

    with OllamaClient(
        OllamaConfig(generation_model=tag), transport=httpx.MockTransport(handler)
    ) as client:
        assert client.generate_with_details(
            "fixture", think=False, response_format={"type": "object"}
        ).done
        with pytest.raises(ValueError, match="thinking"):
            client.generate_with_details("fixture", think=True)


def test_matrix_rejects_held_out_without_opening_case_labels(tmp_path):
    from raglab.experiments.comparison import Experiment, Matrix, run_matrix

    split = tmp_path / "dataset" / "held-out"
    split.mkdir(parents=True)
    (split / "manifest.json").write_text(
        '{"split":"held-out","dataset":"fixture"}', encoding="utf-8"
    )
    matrix = Matrix(
        challenge=None,
        prepared_validation=[split],
        experiments=[Experiment(id="one", architecture="dense")],
    )
    with pytest.raises(ValueError, match="Only prepared validation"):
        run_matrix(matrix, tmp_path / "result")


def test_evidence_aggregate_mixes_answerable_and_abstention(tmp_path):
    case, _, support = next(
        _challenge(Path("tests/fixtures/task007_challenge.json"), tmp_path)
    )
    row = BenchmarkRecord(
        run_id="smoke",
        configuration_id="dense",
        case_id=case.case_id,
        question=case.question,
        reference_answer=case.reference_answer,
        expected_source_ids=case.expected_source_ids,
        answer=GeneratedAnswer(text="08:30", model="fixture"),
        retrieved=[],
        latency_ms=10,
        indexing_ms=20,
    )
    answered = evaluate(row, support, 3)
    missing = evaluate(
        row.model_copy(
            update={"reference_answer": "ABSTAIN", "expected_source_ids": []}
        ),
        None,
        3,
    )
    assert summarize([answered, missing])["deterministic"]["all_evidence_at_k"] == {
        "mean": 0,
        "n": 1,
    }
