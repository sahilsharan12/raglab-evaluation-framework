import httpx
import pytest

from raglab.config import GenerationConfig, OllamaConfig
from raglab.generation.grounded import ModelOutputError, generate_grounded
from raglab.schemas import Chunk, RetrievalResult
from raglab.utilities.ollama import OllamaClient


def generate(raw):
    chunk = Chunk(id="doc:0:8", document_id="doc", text="Evidence", index=0)
    retrieved = [RetrievalResult(chunk=chunk, rank=1, score=1)]
    transport = httpx.MockTransport(
        lambda _: httpx.Response(200, json={"response": raw, "done": True})
    )
    with OllamaClient(OllamaConfig(), transport=transport) as client:
        return generate_grounded(client, GenerationConfig(), "Question?", retrieved)


@pytest.mark.parametrize("fence", ["json", "JSON", ""])
def test_fenced_json_preserves_raw_response(fence):
    raw = (
        f' \n```{fence}\n{{"answer":"10 metres","citations":["[1]","doc:0:8"]}}\n```\n '
    )
    answer = generate(raw)
    assert answer.text == "10 metres"
    assert answer.raw_response == raw
    assert answer.cited_chunk_ids == ["doc:0:8"]


def test_raw_json_chunk_ids():
    answer = generate('{"answer":"10 metres","cited_chunk_ids":["doc:0:8"]}')
    assert answer.cited_chunk_ids == ["doc:0:8"]


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ('```json\n{"answer":}\n```', "malformed"),
        ('```json\n{"answer":"ok"}', "malformed"),
        ('{"answer":"ok","citations":"[1]"}', "malformed"),
        ('{"answer":"ok","cited_chunk_ids":["invented"]}', "unknown evidence"),
        ("10 metres [2]", "unknown evidence"),
        ("  ", "empty answer"),
    ],
)
def test_invalid_model_output(raw, message):
    with pytest.raises(ModelOutputError, match=message) as exc:
        generate(raw)
    assert exc.value.raw_response == raw
