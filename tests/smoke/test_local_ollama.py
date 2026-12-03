import os
from pathlib import Path

import pytest

from raglab.config import load_config
from raglab.pipelines.dense import DensePipeline
from raglab.utilities.ollama import OllamaClient


@pytest.fixture(scope="module")
def config():
    default = Path(__file__).resolve().parents[2] / "configs/default.yaml"
    return load_config(os.getenv("RAGLAB_SMOKE_CONFIG", str(default)))


@pytest.fixture(scope="module")
def ollama(config):
    with OllamaClient(config.ollama) as client:
        yield client


def test_local_embedding(ollama):
    vectors = ollama.embed(["RAGLab smoke test"])
    assert len(vectors) == 1
    assert vectors[0]


def test_local_generation(ollama):
    assert ollama.generate("Reply with just the word hello.").strip()


def test_local_dense_pipeline(ollama, config, tmp_path):
    source = tmp_path / "lab.txt"
    source.write_text("The RAGLab test lab opens at 10:30 AM.", encoding="utf-8")
    pipeline = DensePipeline(ollama, config.dense)
    assert pipeline.index_documents([source]) == 1
    answer, retrieved = pipeline.query("What time does the RAGLab test lab open?")
    assert "10:30" in answer.text
    assert retrieved[0].chunk.metadata["source"] == str(source)
    assert answer.inference is not None
    assert answer.inference.output_tokens > 0
