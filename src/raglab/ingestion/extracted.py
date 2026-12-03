"""Shared text normalization and provenance from document extractors."""

import re
import unicodedata
from dataclasses import dataclass, field


@dataclass
class Section:
    text: str
    headings: tuple[str, ...] = ()
    anchor: str | None = None
    page: int | None = None


@dataclass
class Extraction:
    sections: list[Section]
    tool: str
    warnings: list[str] = field(default_factory=list)
    page_count: int | None = None


def normalize(text: str, *, layout: bool = False) -> str:
    """Use NFC and preserve meaningful whitespace in code and tabular layout."""
    text = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))
    if layout:
        return "\n".join(line.rstrip() for line in text.split("\n")).strip("\n")
    return re.sub(r"\s+", " ", text).strip()
