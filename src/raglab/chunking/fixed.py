"""Split documents by character count."""

from raglab.config import ChunkingConfig
from raglab.schemas import Chunk, Document


def make_chunk(document: Document, index: int, start: int, end: int) -> Chunk:
    return Chunk(
        id=f"{document.id}:{start}:{end}",
        document_id=document.id,
        text=document.text[start:end],
        index=index,
        metadata={**document.metadata, "start_char": start, "end_char": end},
    )


def chunk_document(document: Document, config: ChunkingConfig) -> list[Chunk]:
    """Create overlapping chunks with zero-based, end-exclusive offsets."""
    chunks = []
    step = config.size - config.overlap
    for index, start in enumerate(range(0, len(document.text), step)):
        end = min(start + config.size, len(document.text))
        chunks.append(make_chunk(document, index, start, end))
        if end == len(document.text):
            break
    return chunks
