import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")

from streamlit.testing.v1 import AppTest

from raglab_app import ui

REGISTRY = {
    "architectures": [{"id": "dense", "label": "Dense RAG", "available": True}],
    "embeddings": [{"id": "nomic", "label": "Nomic", "available": True}],
    "generators": [{"id": "qwen", "label": "Qwen", "available": True}],
    "chunking": ["fixed"],
}
CATALOG = {
    "corpora": [
        {"id": "sample", "label": "Satellite sample", "available": True, "documents": 3}
    ],
    "datasets": [{"id": "challenge", "counts": {"development": 7}}],
}
RESULT = {
    "answer": "10 metres",
    "timings": {"total_ms": 2},
    "execution": {"llm_calls": 1, "events": []},
    "models": {},
    "fingerprint": "fixture",
    "evidence": [
        {
            "id": "one",
            "rank": 1,
            "score": 0.9,
            "cited": True,
            "text": "Band 8 is 10 metres.",
            "provenance": {"title": "Sentinel-2", "url": None, "start": 0, "end": 20},
        }
    ],
}


def _screen():
    from raglab_app.ui import playground

    playground()


def _evaluation():
    from raglab_app.ui import evaluation

    evaluation()


def test_playground_displays_actual_answer_and_citations(monkeypatch):
    def request(method, path, payload=None, **kwargs):
        if method == "GET":
            return {"/v1/registry": REGISTRY, "/v1/catalog": CATALOG}[path]
        assert path == "/v1/query" and "Sentinel-2" in payload["question"]
        return RESULT

    monkeypatch.setattr(ui, "request", request)
    app = AppTest.from_function(_screen).run()
    assert not app.exception
    app.button[0].click().run()
    assert not app.exception
    assert "10 metres" in [item.value for item in app.text]
    assert "[1] Sentinel-2" in [item.value for item in app.text]


def test_evaluation_gives_empty_state_without_fake_scores(monkeypatch):
    monkeypatch.setattr(ui, "get", lambda path: [])
    app = AppTest.from_function(_evaluation).run()
    assert not app.exception
    assert any("Complete a development" in item.value for item in app.info)
