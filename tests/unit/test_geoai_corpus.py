import json
from datetime import UTC, datetime
from hashlib import sha256

import pytest
from pypdf import PdfWriter
from pypdf.generic import (
    DecodedStreamObject,
    DictionaryObject,
    NameObject,
    NumberObject,
)

from raglab.datasets.acquisition import atomic_write, json_bytes
from raglab.datasets.geoai import DocumentSource, Receipt, SourceManifest
from raglab.datasets.geoai_corpus import prepare_corpus
from raglab.ingestion.html import extract_html
from raglab.ingestion.pdf import extract_pdf
from raglab.ingestion.text import load_text_documents

HTML = """<!doctype html><html><body><nav>Navigation sentinel</nav>
<main><div id="cookie-banner">Cookie sentinel</div><script>script sentinel</script>
<h1 id="sensor">Sensor measurements</h1><section id="bands"><h2>Bands</h2>
<p>Resolution is 10 m; use the <math alttext="(NIR - R) / (NIR + R)"></math>
formula when computing the vegetation index for the acquired scene.</p>
<table><tr><th>Band</th><th>Resolution</th></tr><tr><td>B8</td><td>10 m</td></tr></table>
<ol><li>Calibrate image</li><li>Apply mask</li></ol>
<pre>def index(x):
    return x + 1</pre></section><footer>Footer sentinel</footer></main></body></html>"""


def source(slug, source="nasa", reuse="conditional"):
    return DocumentSource(
        source=source,
        publisher="Publisher",
        slug=slug,
        title=slug,
        url=f"https://example.org/{slug}",
        format="html",
        version="1",
        publication_date="unknown",
        topics=["remote sensing"],
        license="Documentation license",
        terms_url="https://example.org/terms",
        reuse=reuse,
        restrictions="Credit the author",
        currency="current",
        content_markers=["sensor"],
    )


def fixture(root, entries):
    manifest = SourceManifest(
        version="pilot-v1",
        reviewed_on="2026-12-01",
        documents=[doc for doc, _ in entries],
    )
    for doc, data in entries:
        if data is not None:
            atomic_write(root / doc.relative_path, data)
        digest = sha256(data or b"held").hexdigest()
        receipt = Receipt(
            document=doc,
            document_id=doc.document_id,
            acquired_at=datetime.now(UTC),
            resolved_url=doc.url,
            local_path=doc.relative_path.as_posix(),
            bytes=len(data or b"held"),
            sha256=digest,
            content_sha256=digest,
        )
        receipt_path = root / "manifests/geoai/pilot-v1" / f"{doc.document_id}.json"
        atomic_write(receipt_path, json_bytes(receipt.model_dump(mode="json")))
    return manifest


def test_html_preserves_technical_structure(tmp_path):
    path = tmp_path / "input.html"
    path.write_text(HTML, encoding="utf-8")
    first, second = extract_html(path).sections
    assert first.headings == ("Sensor measurements",)
    assert first.anchor == "sensor"
    assert second.headings == ("Sensor measurements", "Bands")
    assert second.anchor == "bands"
    assert "B8\t10 m" in second.text
    assert "(NIR - R) / (NIR + R)" in second.text
    assert "1. Calibrate image\n2. Apply mask" in second.text
    assert "def index(x):\n    return x + 1" in second.text
    assert "sentinel" not in first.text + second.text


def test_pdf_extracts_native_text_and_flags_blank_pages(tmp_path):
    path = tmp_path / "input.pdf"
    writer = PdfWriter()
    blank = writer.add_blank_page(300, 300)
    page = writer.add_blank_page(300, 300)
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    page[NameObject("/Resources")] = DictionaryObject(
        {
            NameObject("/Font"): DictionaryObject({NameObject("/F1"): font}),
        }
    )
    content = DecodedStreamObject()
    content.set_data(b"BT /F1 12 Tf 20 100 Td (Band 8: 10 m) Tj ET")
    page[NameObject("/Contents")] = content
    blank[NameObject("/Rotate")] = NumberObject(0)
    writer.write(path)
    result = extract_pdf(path)
    assert result.page_count == 2
    assert [(section.page, section.text) for section in result.sections] == [
        (2, "Band 8: 10 m")
    ]
    assert "Page 1: no extractable text" in result.warnings[0]
    path.write_bytes(b"broken")
    with pytest.raises(ValueError, match="Invalid PDF"):
        extract_pdf(path)


def test_reproducible_corpus_with_rights_gate_and_duplicate(tmp_path):
    root = tmp_path / "data"
    manifest = fixture(
        root,
        [
            (source("first"), HTML.encode()),
            (source("second"), HTML.encode()),
            (source("copernicus", source="copernicus"), None),
            (source("held", reuse="local-copy-only"), None),
        ],
    )
    output = tmp_path / "one"
    initial = prepare_corpus(root, manifest, output, "test-v1")
    rerun = prepare_corpus(root, manifest, output, "test-v1")
    forced = prepare_corpus(root, manifest, output, "test-v1", force=True)
    elsewhere = prepare_corpus(root, manifest, tmp_path / "two", "test-v1")
    assert initial["documents"] == initial["duplicates"] == 1
    assert initial["excluded"] == 2
    assert rerun["reused"] == 1
    assert (
        initial["fingerprint"]
        == rerun["fingerprint"]
        == elsewhere["fingerprint"]
        == forced["fingerprint"]
    )
    rows = [
        json.loads(line)
        for line in (output / "metadata.jsonl").read_text().splitlines()
    ]
    kept = next(row for row in rows if row["eligibility"] == "eligible")
    duplicate = next(row for row in rows if row["eligibility"] == "duplicate")
    assert duplicate["duplicate_of"] == kept["processed_document_id"]
    document = load_text_documents([output / kept["path"]])[0]
    assert document.id == kept["processed_document_id"]
    for line in (output / "sections.jsonl").read_text().splitlines():
        section = json.loads(line)
        assert document.text[section["start_char"] : section["end_char"]].startswith(
            section["headings"][-1]
        )


def test_invalid_and_corrupt_inputs_do_not_publish(tmp_path):
    output = tmp_path / "output"
    doc = source("empty")
    manifest = fixture(tmp_path, [(doc, b"<html><nav>Links</nav></html>")])
    with pytest.raises(ValueError, match="non-substantive"):
        prepare_corpus(tmp_path, manifest, output, "test-v1")
    (tmp_path / doc.relative_path).write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="checksum"):
        prepare_corpus(tmp_path, manifest, output, "test-v1")
    assert not output.exists()


def test_expansion_can_exclude_publisher_generated_summary(tmp_path):
    path = tmp_path / "page.html"
    path.write_text(
        "<main><h1>Methods</h1><devsite-key-takeaways-panel><h2>Page Summary</h2>"
        "<p>Generated takeaway.</p></devsite-key-takeaways-panel><p>Technical content.</p></main>",
        encoding="utf-8",
    )
    assert any("Generated takeaway." in s.text for s in extract_html(path).sections)
    sections = extract_html(path, exclude_generated_summary=True).sections
    assert [section.text for section in sections] == ["Methods\n\nTechnical content."]
