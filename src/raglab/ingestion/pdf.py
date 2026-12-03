"""Extract native PDF text by page while preserving layout and page provenance."""

import logging
from collections import Counter
from pathlib import Path
from threading import get_ident

import pypdf
from fontTools import __version__ as fonttools_version
from pypdf.errors import PdfReadError

from raglab.ingestion.extracted import Extraction, Section, normalize


class _PageDiagnostics(logging.Handler):
    def __init__(self):
        super().__init__(logging.WARNING)
        self.thread = get_ident()
        self.messages: set[str] = set()

    def emit(self, record: logging.LogRecord) -> None:
        if record.thread != self.thread:
            return
        message = record.getMessage()
        if "Rotated text" in message:
            self.messages.add("rotated glyphs omitted in layout mode")
        elif "fontTools is required" in message:
            self.messages.add("incomplete CFF font decoding")
        else:
            self.messages.add("PDF engine reported a text extraction warning")


def extract_pdf(path: Path) -> Extraction:
    try:
        reader = pypdf.PdfReader(path)
        if reader.is_encrypted:
            raise ValueError("Encrypted PDF is unsupported")
        pages = []
        warnings = []
        for number, page in enumerate(reader.pages, 1):
            logger = logging.getLogger("pypdf")
            diagnostics = _PageDiagnostics()
            logger.addHandler(diagnostics)
            try:
                text = normalize(
                    page.extract_text(extraction_mode="layout"), layout=True
                )
            except (PdfReadError, ValueError, NotImplementedError) as exc:
                warnings.append(
                    f"Page {number}: unsupported text extraction ({type(exc).__name__})"
                )
                pages.append([])
                continue
            finally:
                logger.removeHandler(diagnostics)
                warnings.extend(
                    f"Page {number}: {message}"
                    for message in sorted(diagnostics.messages)
                )
            if not text.strip():
                warnings.append(
                    f"Page {number}: no extractable text ({'image-only or scanned' if len(page.images) else 'blank or unsupported'}; OCR disabled)"
                )
            pages.append(text.splitlines())
    except PdfReadError as exc:
        raise ValueError("Invalid PDF") from exc

    # Only remove a repeated line that appears at the same edge on three or more pages.
    top = Counter(lines[0].strip() for lines in pages if len(lines) > 2)
    bottom = Counter(lines[-1].strip() for lines in pages if len(lines) > 2)
    sections = []
    for number, lines in enumerate(pages, 1):
        if len(lines) > 2:
            start = int(top[lines[0].strip()] >= 3)
            end = len(lines) - int(bottom[lines[-1].strip()] >= 3)
            lines = lines[start:end]
        if text := "\n".join(lines).strip("\n"):
            sections.append(Section(text, page=number))
    return Extraction(
        sections,
        f"pypdf {pypdf.__version__} (layout), fonttools {fonttools_version}",
        warnings,
        len(pages),
    )
