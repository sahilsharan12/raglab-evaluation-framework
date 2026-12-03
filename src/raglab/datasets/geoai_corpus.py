"""Prepare a local, traceable corpus from a verified GeoAI snapshot."""

import json
import re
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns

import bs4
import pypdf
from fontTools import __version__ as fonttools_version

from raglab.datasets.acquisition import atomic_write, checksum, json_bytes
from raglab.datasets.geoai import DocumentSource, Receipt, SourceManifest
from raglab.ingestion.html import extract_html
from raglab.ingestion.pdf import extract_pdf
from raglab.ingestion.text import text_document_id

RECIPE = "geoai-extraction-v1"
FILTERED_RECIPE = "geoai-extraction-v2"
TOOLS = {
    "html": f"beautifulsoup4 {bs4.__version__}",
    "pdf": f"pypdf {pypdf.__version__} + fonttools {fonttools_version}",
}
HELD_SOURCES = {"copernicus", "snap"}


def _rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _eligible(document: DocumentSource) -> bool:
    return (
        document.source not in HELD_SOURCES
        and document.reuse == "conditional"
        and document.currency != "superseded"
    )


def _receipt(
    data_dir: Path, manifest: SourceManifest, document: DocumentSource
) -> Receipt:
    path = (
        data_dir / "manifests/geoai" / manifest.version / f"{document.document_id}.json"
    )
    receipt = Receipt.model_validate_json(path.read_bytes())
    if (
        receipt.document != document
        or receipt.document_id != document.document_id
        or receipt.local_path != document.relative_path.as_posix()
    ):
        raise ValueError(f"Receipt does not match review manifest: {document.slug}")
    return receipt


def _extract(
    raw: Path,
    receipt: Receipt,
    metadata: dict,
    *,
    exclude_generated_summary: bool = False,
) -> tuple[dict, list[dict], bytes]:
    started = perf_counter_ns()
    result = (
        extract_html(raw, exclude_generated_summary=exclude_generated_summary)
        if receipt.document.format == "html"
        else extract_pdf(raw)
    )
    pieces = []
    sections = []
    offset = 0
    for section in result.sections:
        if pieces:
            offset += 2
        pieces.append(section.text)
        sections.append(
            {
                "source_document_id": receipt.document_id,
                "headings": list(section.headings),
                "anchor": section.anchor,
                "page": section.page,
                "start_char": offset,
                "end_char": offset + len(section.text),
            }
        )
        offset += len(section.text)
    text = "\n\n".join(pieces) + "\n"
    if len(re.findall(r"\w+", text)) < 25:
        raise ValueError(
            f"Empty or non-substantive extraction: {receipt.document.slug}"
        )
    relative = f"documents/{receipt.document.slug}-{receipt.document_id[:12]}.txt"
    processed_id = text_document_id(Path(relative).name, text)
    data = text.encode("utf-8")
    for section in sections:
        section["processed_document_id"] = processed_id
    return (
        metadata
        | {
            "path": relative,
            "processed_document_id": processed_id,
            "processed_sha256": sha256(data).hexdigest(),
            "characters": len(text),
            "words": len(text.split()),
            "page_count": result.page_count,
            "section_count": len(sections),
            "tool": result.tool,
            "warnings": result.warnings,
            "processing_ms": (perf_counter_ns() - started) / 1_000_000,
            "duplicate_of": None,
            "eligibility": "eligible",
        },
        sections,
        data,
    )


def prepare_corpus(
    data_dir: Path,
    manifest: SourceManifest,
    output: Path,
    version: str,
    *,
    force: bool = False,
    exclude_generated_summaries: bool = False,
) -> dict:
    raw_root = (data_dir / "raw").resolve()
    if any(
        path.resolve().is_relative_to(raw_root)
        for path in (output, output / "documents")
    ):
        raise ValueError("Corpus output must be outside the raw data directory")
    previous_path = output / "manifest.json"
    previous = json.loads(previous_path.read_bytes()) if previous_path.exists() else {}
    if previous and previous.get("version") != version:
        raise ValueError("Output belongs to a different corpus version")
    recipe = FILTERED_RECIPE if exclude_generated_summaries else RECIPE
    reusable_recipes = (
        {RECIPE, FILTERED_RECIPE} if exclude_generated_summaries else {RECIPE}
    )
    reuse = (
        not force
        and previous.get("recipe") in reusable_recipes
        and previous.get("tools") == TOOLS
    )
    if reuse:
        reuse = all(
            (output / filename).is_file()
            and checksum(output / filename)
            == previous.get("sidecars", {}).get(filename)
            for filename in ("metadata.jsonl", "sections.jsonl")
        )
    cache = (
        {row["source_document_id"]: row for row in _rows(output / "metadata.jsonl")}
        if reuse
        else {}
    )
    cached_sections: dict[str, list[dict]] = {}
    if reuse:
        for section in _rows(output / "sections.jsonl"):
            cached_sections.setdefault(section["source_document_id"], []).append(
                section
            )

    rows = []
    sections = []
    seen: dict[str, str] = {}
    documents: dict[str, bytes] = {}
    reused = 0
    for doc in sorted(manifest.documents, key=lambda item: (item.source, item.slug)):
        receipt = _receipt(data_dir, manifest, doc)
        exclude_summary = exclude_generated_summaries and doc.source == "gee"
        metadata = {
            "source_document_id": doc.document_id,
            "source": doc.source,
            "slug": doc.slug,
            "title": doc.title,
            "url": str(doc.url),
            "version": doc.version,
            "license": doc.license,
            "terms_url": str(doc.terms_url),
            "attribution": doc.publisher,
            "restrictions": doc.restrictions,
            "original_path": receipt.local_path,
            "original_sha256": receipt.sha256,
            "original_bytes": receipt.bytes,
        }
        if exclude_summary:
            metadata["excludes_generated_summary"] = True
        if not _eligible(doc):
            rows.append(
                metadata
                | {
                    "eligibility": "excluded",
                    "warnings": ["Source is held for rights review or is superseded"],
                }
            )
            continue
        raw = data_dir / doc.relative_path
        if raw.stat().st_size != receipt.bytes or checksum(raw) != receipt.sha256:
            raise ValueError(f"Raw checksum and receipt disagree: {doc.slug}")
        cached = cache.get(doc.document_id, {})
        filename = f"documents/{doc.slug}-{doc.document_id[:12]}.txt"
        target = output / filename
        if (
            cached.get("eligibility") == "eligible"
            and all(cached.get(key) == value for key, value in metadata.items())
            and cached.get("path") == filename
            and target.is_file()
            and checksum(target) == cached.get("processed_sha256")
        ):
            row, row_sections, data = (
                cached,
                cached_sections[doc.document_id],
                target.read_bytes(),
            )
            reused += 1
        else:
            row, row_sections, data = _extract(
                raw, receipt, metadata, exclude_generated_summary=exclude_summary
            )
        digest = row["processed_sha256"]
        if digest in seen:
            row = row | {
                "eligibility": "duplicate",
                "duplicate_of": seen[digest],
                "path": None,
            }
        else:
            seen[digest] = row["processed_document_id"]
            documents[row["path"]] = data
            sections.extend(row_sections)
        rows.append(row)

    if not documents:
        raise ValueError("No eligible documents produced text")
    # Results are fully validated before any corpus files are published.
    attribution = [
        "# GeoAI corpus attribution",
        "",
        "Canonical text extracted from the following sources.",
        "",
    ]
    for row in rows:
        if row["eligibility"] == "eligible":
            attribution.append(
                f"- [{row['title']}]({row['url']}) — {row['attribution']}. "
                f"{row['license']}. {row['restrictions']} [Terms]({row['terms_url']})."
            )
    sidecars = {
        "metadata.jsonl": b"".join(map(json_bytes, rows)),
        "sections.jsonl": b"".join(map(json_bytes, sections)),
        "ATTRIBUTION.md": ("\n".join(attribution) + "\n").encode(),
    }
    fingerprint_rows = [
        {k: v for k, v in row.items() if k != "processing_ms"} for row in rows
    ]
    fingerprint = sha256(json_bytes([recipe, fingerprint_rows, sections])).hexdigest()
    summary = {
        "version": version,
        "acquisition_version": manifest.version,
        "recipe": recipe,
        "tools": TOOLS,
        "fingerprint": fingerprint,
        "documents": len(documents),
        "excluded": sum(row["eligibility"] == "excluded" for row in rows),
        "duplicates": sum(row["eligibility"] == "duplicate" for row in rows),
        "characters": sum(
            row.get("characters", 0) for row in rows if row["eligibility"] == "eligible"
        ),
        "words": sum(
            row.get("words", 0) for row in rows if row["eligibility"] == "eligible"
        ),
        "sections": len(sections),
        "pdf_pages": sum(
            row.get("page_count") or 0
            for row in rows
            if row["eligibility"] == "eligible"
        ),
        "sidecars": {name: sha256(data).hexdigest() for name, data in sidecars.items()},
    }
    if any(
        f"documents/{file.name}" not in documents
        for file in (output / "documents").glob("*.txt")
    ):
        raise ValueError("Output contains extra TXT files; use a new corpus directory")
    for name, data in (documents | sidecars).items():
        target = output / name
        if not target.is_file() or checksum(target) != sha256(data).hexdigest():
            atomic_write(target, data)
    manifest_bytes = json_bytes(summary)
    if not previous_path.is_file() or previous_path.read_bytes() != manifest_bytes:
        atomic_write(previous_path, manifest_bytes)
    return summary | {"reused": reused}
