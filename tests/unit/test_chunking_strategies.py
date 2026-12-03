import json

import httpx
import pytest

from raglab.chunking.fixed import chunk_document
from raglab.chunking.strategies import chunk_corpus
from raglab.config import ChunkingConfig, DenseConfig, OllamaConfig
from raglab.pipelines.dense import DensePipeline
from raglab.schemas import Document
from raglab.utilities.ollama import OllamaClient


@pytest.mark.parametrize("strategy", ["fixed", "recursive", "semantic", "parent_child"])
def test_chunk_strategies_preserve_offsets_overlap_and_provenance(strategy):
    doc = Document(
        id="fixture",
        text="Alpha. Alpha is here.\n\nBeta. Something else follows. Then gamma.\n\nDelta!",
        metadata={"source": "fixture-source"},
    )
    config = ChunkingConfig(
        strategy=strategy, size=24, overlap=4, parent_size=42, parent_overlap=5
    )

    def embed(chunks):
        return [[0, 1] if "Beta" in chunk.text else [1, 0] for chunk in chunks]

    chunks = chunk_corpus([doc], config, embed)
    assert chunks == chunk_corpus([doc], config, embed)
    assert chunks[0].metadata["start_char"] == 0
    assert chunks[-1].metadata["end_char"] == len(doc.text)
    for index, chunk in enumerate(chunks):
        start = chunk.metadata["start_char"]
        end = chunk.metadata["end_char"]
        assert chunk.text == doc.text[start:end]
        assert chunk.id == f"fixture:{start}:{end}"
        assert chunk.document_id == doc.id
        assert chunk.metadata["source"] == "fixture-source"
        assert len(chunk.text) <= config.size
        if index:
            assert start == chunks[index - 1].metadata["end_char"] - config.overlap
        if strategy == "parent_child":
            parent_start = chunk.metadata["parent_start_char"]
            parent_end = chunk.metadata["parent_end_char"]
            assert parent_start <= start < end <= parent_end
            assert chunk.metadata["parent_text"] == doc.text[parent_start:parent_end]
            assert chunk.metadata["parent_id"] == f"fixture:{parent_start}:{parent_end}"
    if strategy == "fixed":
        assert chunks == chunk_document(doc, config)


def test_recursive_prefers_paragraph_and_semantic_uses_batched_topic_boundaries():
    doc = Document(id="d", text="First part is long.\n\nA brief next sentence is here.")
    recursive = ChunkingConfig(strategy="recursive", size=30, overlap=2)
    assert chunk_corpus([doc], recursive)[0].text == "First part is long.\n\n"
    topic = Document(id="topic", text="Try wind. Try sun. Volcanic ash.")
    embedding_batches = []

    def embed(chunks):
        embedding_batches.append([chunk.text for chunk in chunks])
        return [[0, 1] if "Volcanic" in chunk.text else [1, 0] for chunk in chunks]

    config = ChunkingConfig(strategy="semantic", size=70, overlap=0)
    chunks = chunk_corpus([topic], config, embed)
    assert embedding_batches == [["Try wind. ", "Try sun. ", "Volcanic ash."]]
    assert [chunk.text for chunk in chunks] == ["Try wind. Try sun. ", "Volcanic ash."]


def test_dense_cache_reuses_semantic_and_chunk_embeddings_and_invalidates(tmp_path):
    path = tmp_path / "source.txt"
    path.write_text("Wind rocks. The sun shines. Rocks are rough.", encoding="utf-8")
    cache = tmp_path / "cache"
    calls = []

    def handler(request):
        assert request.url.path == "/api/embed"
        inputs = json.loads(request.content)["input"]
        calls.append(inputs)
        return httpx.Response(200, json={"embeddings": [[1, 0] for _ in inputs]})

    def index(chunking, revision):
        config = DenseConfig(cache_dir=cache, chunking=chunking, embedding_batch_size=2)
        model = OllamaConfig(embedding_revision=revision)
        with OllamaClient(model, transport=httpx.MockTransport(handler)) as client:
            return DensePipeline(client, config).index_documents([path])

    settings = ChunkingConfig(strategy="semantic", size=36, overlap=3)
    count = index(settings, "digest1")
    assert count > 0 and calls and max(map(len, calls)) == 2
    assert all(
        value.startswith("search_document: ") for batch in calls for value in batch
    )
    calls.clear()
    assert index(settings, "digest1") == count
    assert not calls
    (embedding_file,) = (cache / "embeddings").glob("*.json")
    embedding_file.write_text("broken", encoding="utf-8")
    index(settings, "digest1")
    assert calls and all(
        "search_document:" in value for batch in calls for value in batch
    )
    calls.clear()
    index(settings, "digest2")
    assert calls
    calls.clear()
    index(ChunkingConfig(strategy="semantic", size=35, overlap=3), "digest2")
    assert calls
    calls.clear()
    path.write_text("A completely new raster example.", encoding="utf-8")
    index(settings, "digest2")
    assert calls
    calls.clear()
    index(settings, None)
    assert calls
    calls.clear()
    index(settings, None)
    assert calls


def test_parent_child_embeds_child_and_sends_parent_context(tmp_path):
    path = tmp_path / "source.txt"
    path.write_text(
        "An introduction. A short method. A final result.", encoding="utf-8"
    )
    calls = []

    def handler(request):
        payload = json.loads(request.content)
        if request.url.path == "/api/embed":
            calls.extend(payload["input"])
            return httpx.Response(
                200, json={"embeddings": [[1, 0] for _ in payload["input"]]}
            )
        prompt = json.loads(payload["prompt"])
        (evidence,) = prompt["evidence"]
        assert len(evidence["text"]) > 20
        assert evidence["context_chunk_id"] != evidence["chunk_id"]
        return httpx.Response(
            200,
            json={"response": '{"answer":"Method", "citations":["[1]"]}', "done": True},
        )

    config = DenseConfig(
        chunking=ChunkingConfig(
            strategy="parent_child",
            size=20,
            overlap=3,
            parent_size=38,
            parent_overlap=6,
        ),
        top_k=1,
        cache_dir=tmp_path / "cache",
    )
    with OllamaClient(
        OllamaConfig(embedding_revision="fixture"),
        transport=httpx.MockTransport(handler),
    ) as client:
        pipeline = DensePipeline(client, config)
        pipeline.index_documents([path])
        assert all(
            len(value.removeprefix("search_document: ")) <= 20 for value in calls
        )
        answer, retrieved = pipeline.query("What is the method?")
        assert answer.cited_chunk_ids == [retrieved[0].chunk.id]
        assert len(retrieved[0].chunk.text) <= 20
        calls.clear()
        pipeline.index_documents([path])
        assert not calls
        parents = [
            row.chunk.metadata["parent_id"]
            for row in pipeline.retrieve("What is the method?")
        ]
        assert parents == [retrieved[0].chunk.metadata["parent_id"]]
