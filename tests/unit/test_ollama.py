import json

import httpx
import pytest

from raglab.config import OllamaConfig
from raglab.utilities.ollama import OllamaClient, OllamaError


def test_generate():
    def handler(request):
        assert request.method == "POST"
        assert str(request.url) == "http://ollama.test:8080/proxy/api/generate"
        assert request.extensions["timeout"]["connect"] == 2
        assert request.extensions["timeout"]["read"] == 20
        assert json.loads(request.content) == {
            "model": "test-model",
            "prompt": "Question",
            "stream": False,
        }
        return httpx.Response(200, json={"response": "Answer", "done": True})

    config = OllamaConfig.model_validate(
        {
            "endpoint": "http://ollama.test:8080/proxy",
            "connect_timeout_seconds": 2,
            "timeout_seconds": 20,
            "generation_model": "test-model",
        }
    )
    with OllamaClient(config, transport=httpx.MockTransport(handler)) as client:
        assert client.generate("Question") == "Answer"


def test_embed_batch():
    def handler(request):
        assert request.url.path == "/api/embed"
        assert json.loads(request.content) == {
            "model": "nomic-embed-text",
            "input": ["one", "two"],
            "truncate": False,
        }
        return httpx.Response(200, json={"embeddings": [[1, 2], [3, 4]]})

    with OllamaClient(OllamaConfig(), transport=httpx.MockTransport(handler)) as client:
        assert client.embed([]) == []
        assert client.embed(["one", "two"]) == [[1, 2], [3, 4]]


@pytest.mark.parametrize(
    ("status", "body", "message"),
    [
        (404, b"missing", "HTTP 404"),
        (200, b"invalid JSON", "invalid response"),
        (200, b'{"response":"partial","done":false}', "incomplete generation"),
    ],
)
def test_generation_response_errors(status, body, message):
    transport = httpx.MockTransport(lambda _: httpx.Response(status, content=body))
    with OllamaClient(OllamaConfig(), transport=transport) as client:
        with pytest.raises(OllamaError, match=message):
            client.generate("Question")


@pytest.mark.parametrize(
    ("error", "message"),
    [(httpx.ReadTimeout, "timed out"), (httpx.ConnectError, "failed")],
)
def test_request_errors(error, message):
    def handler(request):
        raise error("network error", request=request)

    with OllamaClient(OllamaConfig(), transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(OllamaError, match=message):
            client.generate("Question")


@pytest.mark.parametrize(
    ("vectors", "message"),
    [([[1]], "wrong number"), ([[1], [2, 3]], "inconsistent dimensions")],
)
def test_embedding_response_errors(vectors, message):
    transport = httpx.MockTransport(
        lambda _: httpx.Response(200, json={"embeddings": vectors})
    )
    with OllamaClient(OllamaConfig(), transport=transport) as client:
        with pytest.raises(OllamaError, match=message):
            client.embed(["one", "two"])
