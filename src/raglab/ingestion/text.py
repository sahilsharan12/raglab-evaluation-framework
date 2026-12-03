"""Ingest UTF-8 text files with stable source identities."""

from collections.abc import Iterable
from hashlib import sha256
from pathlib import Path
from stat import S_ISREG

from raglab.schemas import Document
from raglab.utilities.artifacts import ArtifactCache


def text_document_id(filename: str, text: str) -> str:
    """Return the portable identity used by TXT ingestion."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    return sha256(f"{filename}\0{normalized}".encode("utf-8")).hexdigest()


def load_text_documents(
    paths: Iterable[str | Path], *, cache: ArtifactCache | None = None
) -> list[Document]:
    """Load unique canonical paths in input order, preserving decoded line endings."""
    documents: dict[str, Document] = {}
    seen: set[Path] = set()
    for path in paths:
        source = Path(path).resolve()
        if source.suffix.lower() != ".txt":
            raise ValueError(f"Expected a .txt source: {source}")
        if source in seen:
            continue
        if not S_ISREG(source.stat().st_mode):
            raise ValueError(f"Source is not a regular file: {source}")
        data = source.read_bytes()

        def build() -> dict:
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError(f"Source is not valid UTF-8: {source}") from exc
            if not text.strip():
                raise ValueError(f"Source is empty: {source}")
            return {
                "id": text_document_id(source.name, text),
                "text": text,
                "metadata": {"source": str(source), "filename": source.name},
            }

        document = (
            cache.get_or_build(
                "documents",
                [str(source), sha256(data).hexdigest()],
                build,
                Document.model_validate,
            )
            if cache is not None
            else Document.model_validate(build())
        )
        seen.add(source)
        documents.setdefault(document.id, document)
    return list(documents.values())
