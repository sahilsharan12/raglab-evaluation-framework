from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from raglab.datasets.geoai import (
    DocumentSource,
    GeoAIFetcher,
    SourceManifest,
    acquire_geoai,
)

CATALOG = Path(__file__).resolve().parents[2] / "data/manifests/geoai/sources.json"
HTML = (
    "<html><body><main><article><h1>Raster processing</h1><p>"
    + "The pixel size determines the output raster resolution. " * 5
    + "</p></article></main></body></html>"
)


def document(slug="raster", **updates):
    entry = dict(
        source="gdal",
        publisher="Publisher",
        slug=slug,
        title="Raster processing",
        url=f"https://docs.example/{slug}.html",
        format="html",
        version="unknown",
        publication_date="unknown",
        topics=["raster"],
        license="MIT",
        terms_url="https://docs.example/terms",
        reuse="conditional",
        restrictions="Retain the license notice.",
        currency="unknown",
        content_markers=["pixel size"],
    )
    return DocumentSource.model_validate(entry | updates)


def manifest(*documents):
    return SourceManifest(
        version="test-v1", reviewed_on="2026-12-01", documents=documents
    )


def run(root, sources, handler, *, offline=False, attempts=1):
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        return acquire_geoai(
            root,
            manifest(*sources),
            GeoAIFetcher(client, 0, attempts),
            sources={"gdal"},
            offline=offline,
        )


def test_catalog_and_manifest_validation():
    catalog = SourceManifest.model_validate_json(CATALOG.read_bytes())
    assert len(catalog.documents) == 16
    assert len({doc.source for doc in catalog.documents}) == 8
    with pytest.raises(ValidationError, match="Duplicate"):
        manifest(document(), document("other", url=str(document().url)))
    with pytest.raises(ValidationError, match="HTTPS"):
        document(url="http://docs.example/raster.html")
    with pytest.raises(ValidationError):
        document("../other")
    with pytest.raises(ValidationError):
        document(format="zip")


def test_acquire_resume_and_verify(tmp_path):
    requests = []
    source = document()

    def handler(request):
        requests.append(request.url.path)
        if request.url.path == "/robots.txt":
            return httpx.Response(200, text="User-agent: *\nDisallow: /private")
        return httpx.Response(200, headers={"Content-Type": "text/html"}, text=HTML)

    records, issues = run(tmp_path, [source], handler)
    assert not issues
    assert requests == ["/robots.txt", "/raster.html"]
    receipt = records[0]
    assert (tmp_path / source.relative_path).read_bytes() == HTML.encode()
    assert receipt.document_id == document(title="New title").document_id
    assert receipt.document_id != document("other").document_id

    def no_network(request):
        pytest.fail(f"Unexpected request to {request.url}")

    for offline in (True, False):
        assert run(tmp_path, [source], no_network, offline=offline) == (records, {})
    (tmp_path / source.relative_path).write_text("damaged")
    records, issues = run(tmp_path, [source], no_network, offline=True)
    assert not records
    assert "checksum-verified" in issues["gdal/raster"]
    assert run(tmp_path, [source], handler)[0] == [receipt]


def test_duplicate_visible_text(tmp_path):
    def handler(request):
        if request.url.path == "/robots.txt":
            return httpx.Response(404)
        prefix = (
            "<!-- varied HTML -->" if request.url.path.startswith("/second") else ""
        )
        return httpx.Response(
            200, headers={"Content-Type": "text/html"}, text=prefix + HTML
        )

    records, issues = run(tmp_path, [document(), document("second")], handler)
    assert len(records) == 1
    assert "Duplicate" in issues["gdal/second"]
    assert not (tmp_path / document("second").relative_path).exists()


@pytest.mark.parametrize(
    ("response", "message"),
    [
        (lambda: httpx.Response(403), "HTTP 403"),
        (lambda: httpx.Response(200, text=HTML), "content type"),
        (
            lambda: httpx.Response(
                200,
                headers={"Content-Type": "text/html"},
                text="<html><body><nav>" + HTML + "</nav></body></html>",
            ),
            "navigation-only",
        ),
    ],
)
def test_failed_downloads_do_not_write_files(tmp_path, response, message):
    def handler(request):
        return httpx.Response(404) if request.url.path == "/robots.txt" else response()

    source = document()
    records, issues = run(tmp_path, [source], handler)
    assert not records
    assert message in issues["gdal/raster"]
    assert not (tmp_path / source.relative_path).exists()


def test_disallowed_url_and_superseded_document(tmp_path):
    def handler(request):
        assert request.url.path == "/robots.txt"
        return httpx.Response(200, text="User-agent: *\nDisallow: /*.html$")

    records, issues = run(
        tmp_path, [document(), document("old", currency="superseded")], handler
    )
    assert not records
    assert "robots.txt" in issues["gdal/raster"]
    assert "superseded" in issues["gdal/old"]


def test_retry_after_transient_failure(tmp_path, monkeypatch):
    monkeypatch.setattr("raglab.datasets.geoai.sleep", lambda _: None)
    responses = iter(
        [
            httpx.Response(503),
            httpx.Response(200, headers={"Content-Type": "text/html"}, text=HTML),
        ]
    )

    def handler(request):
        return (
            httpx.Response(404)
            if request.url.path == "/robots.txt"
            else next(responses)
        )

    records, issues = run(tmp_path, [document()], handler, attempts=2)
    assert len(records) == 1
    assert not issues


def test_pdf_download_checks_text_but_preserves_bytes(tmp_path, monkeypatch):
    from subprocess import CompletedProcess

    data = b"%PDF-1.7\noriginal fixture\n%%EOF"
    monkeypatch.setattr(
        "raglab.datasets.geoai.shutil.which", lambda _: "/test/pdftotext"
    )

    def extract(args, **kwargs):
        assert kwargs["input"] == data
        return CompletedProcess(
            args, 0, b"Pixel size determines raster resolution. " * 8
        )

    monkeypatch.setattr("raglab.datasets.geoai.subprocess.run", extract)

    def handler(request):
        if request.url.path == "/robots.txt":
            return httpx.Response(404)
        return httpx.Response(
            200, headers={"Content-Type": "application/pdf"}, content=data
        )

    source = document(format="pdf", url="https://docs.example/raster.pdf")
    records, issues = run(tmp_path, [source], handler)
    assert not issues
    assert records[0].bytes == len(data)
    assert (tmp_path / source.relative_path).read_bytes() == data


def test_redirect_to_unreviewed_origin_is_blocked(tmp_path):
    def handler(request):
        assert request.url.host == "docs.example"
        if request.url.path == "/robots.txt":
            return httpx.Response(404)
        return httpx.Response(302, headers={"Location": "https://login.example/auth"})

    records, issues = run(tmp_path, [document()], handler)
    assert not records
    assert "redirect requires manifest review" in issues["gdal/raster"]


def test_accepts_standalone_technical_html_fragment(tmp_path):
    def handler(request):
        if request.url.path == "/robots.txt":
            return httpx.Response(404)
        fragment = (
            "<script>toolboxHelp()</script><h3>Raster processing</h3><p>"
            + ("The pixel size determines the output raster resolution. " * 5)
            + "</p>"
        )
        return httpx.Response(200, headers={"Content-Type": "text/html"}, text=fragment)

    records, issues = run(tmp_path, [document()], handler)
    assert len(records) == 1
    assert not issues
