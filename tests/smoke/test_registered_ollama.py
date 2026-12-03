"""Sequential, development-only local Ollama smokes for the registry."""

import json
from collections import OrderedDict
from pathlib import Path

import pytest

from raglab.config import load_config
from raglab.pipelines.registry import PIPELINES, create_pipeline
from raglab.utilities.ollama import OllamaClient, OllamaError

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def local():
    config = load_config(ROOT / "configs/pipelines/dense.yaml")
    with OllamaClient(config.ollama) as client:
        yield client, OrderedDict()


@pytest.mark.parametrize("name", PIPELINES)
def test_registered_development_query(name, local):
    client, pool = local
    config = load_config(ROOT / f"configs/pipelines/{name}.yaml")
    if name == "hybrid-rerank" and not all(
        path is not None and path.is_file()
        for path in (
            config.pipeline.cross_encoder_model,
            config.pipeline.cross_encoder_tokenizer,
        )
    ):
        pytest.skip("Existing local cross-encoder weights and tokenizer unavailable")
    pipeline = create_pipeline(client, config, index_pool=pool)
    try:
        pipeline.index_documents(sorted((ROOT / "data/raw/sample").glob("*.txt")))
        answer, rows, _ = pipeline.query_with_timings(
            "What is the spatial resolution of Sentinel-2 Band 8?"
        )
    except (OllamaError, ValueError) as exc:
        pytest.fail(f"{name}: {exc}")
    if name == "hybrid-rerank":
        assert any(
            event.get("stage") == "rerank" for event in pipeline.execution.events
        )
        assert len(rows) >= 2 and len({row.score for row in rows}) > 1
    print(
        json.dumps(
            {
                "pipeline": name,
                "answer": answer.text,
                "citations": answer.cited_chunk_ids,
                "llm_calls": pipeline.execution.llm_calls,
                "embedding_calls": pipeline.execution.embedding_calls,
            }
        )
    )
    assert "10" in answer.text and answer.cited_chunk_ids
    assert set(answer.cited_chunk_ids) <= {row.chunk.id for row in rows}


def test_faiss_development_query(local):
    pytest.importorskip("faiss")
    client, pool = local
    config = load_config(ROOT / "configs/pipelines/dense.yaml")
    options = config.pipeline.model_copy(update={"dense_backend": "faiss"})
    pipeline = create_pipeline(
        client, config.model_copy(update={"pipeline": options}), index_pool=pool
    )
    pipeline.index_documents(sorted((ROOT / "data/raw/sample").glob("*.txt")))
    answer, rows = pipeline.query(
        "What is the spatial resolution of Sentinel-2 Band 8?"
    )
    assert "10" in answer.text and answer.cited_chunk_ids
    assert set(answer.cited_chunk_ids) <= {row.chunk.id for row in rows}
