import pytest
from pydantic import ValidationError

from raglab.chunking.fixed import chunk_document
from raglab.config import ChunkingConfig, DenseConfig, GenerationConfig
from raglab.ingestion.text import load_text_documents
from raglab.retrieval.dense import DenseIndex
from raglab.schemas import Chunk


def test_ingestion_and_chunk_boundaries(tmp_path):
    first = tmp_path / "first.txt"
    second = tmp_path / "second.TXT"
    first.write_bytes("é\r\n123456".encode())
    second.write_text("word", encoding="utf-8")
    document, other = load_text_documents([first, second, first])
    assert document.id == load_text_documents([first])[0].id
    assert document.id != other.id
    config = ChunkingConfig(size=5, overlap=2)
    chunks = chunk_document(document, config)
    assert chunks == chunk_document(document, config)
    assert [c.text for c in chunks] == ["é\r\n12", "12345", "456"]
    assert [c.index for c in chunks] == [0, 1, 2]
    assert len({c.id for c in chunks}) == 3
    for chunk, (start, end) in zip(chunks, [(0, 5), (3, 8), (6, 9)], strict=True):
        assert chunk.document_id == document.id
        assert chunk.metadata == {
            **document.metadata,
            "start_char": start,
            "end_char": end,
        }
        assert chunk.metadata["source"] == str(first)
    assert len(chunk_document(other, ChunkingConfig(size=4, overlap=3))) == 1


def test_missing_and_non_regular_file(tmp_path):
    source = tmp_path / "absent.txt"
    with pytest.raises(FileNotFoundError, match="absent.txt"):
        load_text_documents([source])
    source.mkdir()
    with pytest.raises(ValueError, match="regular file"):
        load_text_documents([source])


@pytest.mark.parametrize(
    ("name", "data", "message"),
    [("x.txt", b" \n", "empty"), ("x.txt", b"\xff", "UTF-8"), ("x.md", b"ok", "txt")],
)
def test_invalid_sources(tmp_path, name, data, message):
    source = tmp_path / name
    source.write_bytes(data)
    with pytest.raises(ValueError, match=message):
        load_text_documents([source])


@pytest.mark.parametrize("settings", [{"size": 0}, {"overlap": -1}, {"size": 200}])
def test_invalid_chunking(settings):
    with pytest.raises(ValidationError):
        ChunkingConfig(**settings)


def test_invalid_generation_and_retrieval_config():
    with pytest.raises(ValidationError, match="reserves"):
        GenerationConfig(context_window=512)
    with pytest.raises(ValidationError, match="top_k"):
        DenseConfig(top_k=0)


def make_chunks(count):
    return [
        Chunk(id=str(i), document_id="doc", text=f"text {i}", index=i)
        for i in range(count)
    ]


def test_cosine_ranking_and_ties():
    index = DenseIndex(make_chunks(4), [[2, 2], [-1, 0], [2, 0], [4, 0]])
    ranked = index.search([1e300, 0], 10)
    assert [row.chunk.id for row in ranked] == ["2", "3", "0", "1"]
    assert [row.rank for row in ranked] == [1, 2, 3, 4]
    assert [row.score for row in ranked] == pytest.approx([1, 1, 2**-0.5, -1])
    assert len(index.search([1, 0], 1)) == 1


@pytest.mark.parametrize(
    ("vectors", "message"),
    [
        ([], "one embedding"),
        ([[]], "positive dimension"),
        ([[0]], "nonzero"),
        ([[float("nan")]], "finite"),
    ],
)
def test_invalid_index_vectors(vectors, message):
    with pytest.raises(ValueError, match=message):
        DenseIndex(make_chunks(1), vectors)


def test_invalid_queries_and_empty_index():
    assert DenseIndex([], []).search([1], 3) == []
    index = DenseIndex(make_chunks(1), [[1, 2]])
    for vector, message in [
        ([0, 0], "nonzero"),
        ([1], "dimension"),
        ([1, float("inf")], "finite"),
    ]:
        with pytest.raises(ValueError, match=message):
            index.search(vector, 1)
    with pytest.raises(ValueError, match="top_k"):
        index.search([1, 2], 0)
