"""Acquire allowlisted GeoAI documentation without crawling linked pages."""

import re
import shutil
import subprocess
from collections.abc import Iterator
from datetime import UTC, date, datetime
from hashlib import sha256
from html.parser import HTMLParser
from pathlib import Path
from time import monotonic, sleep
from typing import Annotated, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, HttpUrl, model_validator

from raglab.config import NonBlank
from raglab.datasets.acquisition import atomic_write, checksum, json_bytes

Source = Literal[
    "nasa", "usgs", "copernicus", "gee", "gdal", "rasterio", "torchgeo", "snap"
]
SOURCES = ("nasa", "usgs", "copernicus", "gee", "gdal", "rasterio", "torchgeo", "snap")
AGENT = "RAGLabGeoAI"
MAX_BYTES = 32 * 1024 * 1024


class DocumentSource(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: Source
    publisher: NonBlank
    slug: str = Field(pattern=r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
    title: NonBlank
    url: HttpUrl
    format: Literal["html", "pdf"]
    version: NonBlank
    publication_date: (
        date
        | Literal["unknown"]
        | Annotated[str, Field(pattern=r"^\d{4}-(0[1-9]|1[0-2])$")]
    )
    topics: list[NonBlank] = Field(min_length=1)
    license: NonBlank
    terms_url: HttpUrl
    reuse: Literal["conditional", "local-copy-only", "permission-required"]
    restrictions: NonBlank
    currency: Literal["current", "versioned", "unknown", "superseded"]
    content_markers: list[NonBlank] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_urls(self) -> "DocumentSource":
        for url in (self.url, self.terms_url):
            if url.scheme != "https" or url.username or url.password or url.fragment:
                raise ValueError(
                    "Manifest URLs must use HTTPS, without credentials or fragments"
                )
        return self

    @property
    def document_id(self) -> str:
        return sha256(f"{self.source}\0{self.url}".encode()).hexdigest()

    @property
    def relative_path(self) -> Path:
        return Path("raw/geoai") / self.source / f"{self.slug}.{self.format}"


class SourceManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: str = Field(pattern=r"^[a-z0-9]+(?:[.-][a-z0-9]+)*$")
    reviewed_on: date
    documents: list[DocumentSource] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_documents(self) -> "SourceManifest":
        for values in (
            [str(doc.url) for doc in self.documents],
            [doc.relative_path for doc in self.documents],
        ):
            if len(set(values)) != len(values):
                raise ValueError("Duplicate URL or local path in source manifest")
        return self


class _TextProbe(HTMLParser):
    """Collect visible content for quality checks, leaving original bytes unchanged."""

    _ignored = {
        "head",
        "script",
        "style",
        "nav",
        "header",
        "footer",
        "aside",
        "noscript",
        "form",
        "svg",
    }
    _blocks = {"p", "li", "div", "section", "br", "td", "th", "h1", "h2", "h3", "pre"}

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self.main_parts: list[str] = []
        self._ignored_depth = 0
        self._main_depth = 0
        self._body = True

    def handle_starttag(self, tag, attrs):
        if tag == "body":
            self._body = True
        if tag in self._ignored:
            self._ignored_depth += 1
        if tag in {"main", "article"}:
            self._main_depth += 1
        if tag in self._blocks:
            self.handle_data(" ")

    def handle_endtag(self, tag):
        if tag in self._blocks:
            self.handle_data(" ")
        if tag in self._ignored and self._ignored_depth:
            self._ignored_depth -= 1
        if tag in {"main", "article"} and self._main_depth:
            self._main_depth -= 1
        if tag == "body":
            self._body = False

    def handle_data(self, data):
        if self._body and self._ignored_depth == 0:
            self.parts.append(data)
            if self._main_depth:
                self.main_parts.append(data)


def _normalized(text: str) -> str:
    return " ".join(text.casefold().split())


def _content_digest(data: bytes, document: DocumentSource) -> str:
    if document.format == "pdf":
        if not data.startswith(b"%PDF-") or b"%%EOF" not in data[-1024:]:
            raise ValueError("Invalid or incomplete PDF")
        if not shutil.which("pdftotext"):
            raise ValueError("PDF quality validation requires the pdftotext executable")
        result = subprocess.run(
            ["pdftotext", "-enc", "UTF-8", "-", "-"],
            input=data,
            capture_output=True,
            timeout=20,
            check=False,
        )
        if result.returncode:
            raise ValueError("PDF text check failed")
        text = result.stdout.decode("utf-8")
    else:
        probe = _TextProbe()
        probe.feed(data.decode("utf-8"))
        probe.close()
        main = "".join(probe.main_parts)
        text = main if len(_normalized(main)) >= 200 else "".join(probe.parts)
    text = _normalized(text)
    if len(text) < 200 or any(
        _normalized(marker) not in text for marker in document.content_markers
    ):
        raise ValueError("Empty, navigation-only, or unexpected document content")
    return sha256(text.encode()).hexdigest()


def _robots_groups(text: str) -> Iterator[tuple[list[str], list[tuple[str, str]]]]:
    agents = []
    rules = []
    for line in text.splitlines():
        field, _, value = line.split("#", 1)[0].partition(":")
        field, value = field.strip().lower(), value.strip()
        if field == "user-agent" and value:
            if rules:
                yield agents, rules
                agents, rules = [], []
            agents.append(value.lower())
        elif agents and field in {"allow", "disallow", "crawl-delay"}:
            rules.append((field, value))
    if agents:
        yield agents, rules


class _Robots:
    def __init__(self, text: str):
        groups = list(_robots_groups(text))
        matches = [rules for agents, rules in groups if AGENT.lower() in agents]
        if not matches:
            matches = [rules for agents, rules in groups if "*" in agents]
        self.rules = []
        self.delay = 0.0
        for group in matches:
            for field, value in group:
                if field == "crawl-delay" and re.fullmatch(r"\d+(?:\.\d+)?", value):
                    self.delay = max(self.delay, float(value))
                elif field in {"allow", "disallow"} and value:
                    path, anchor = (
                        (value[:-1], "$") if value.endswith("$") else (value, "")
                    )
                    pattern = (
                        ".*".join(re.escape(part) for part in path.split("*")) + anchor
                    )
                    length = len(path.replace("*", ""))
                    self.rules.append((re.compile(pattern), length, field == "allow"))

    def permits(self, url: httpx.URL) -> bool:
        path = url.raw_path.decode("ascii")
        return max(
            (
                (length, allow)
                for pattern, length, allow in self.rules
                if pattern.match(path)
            ),
            default=(0, True),
        )[1]


class GeoAIFetcher:
    """Enforce origin robots rules, throttling, and bounded requests."""

    def __init__(self, client: httpx.Client, delay: float, attempts: int):
        self.client = client
        self.delay = delay
        self.attempts = attempts
        self._last_request: dict[str, float] = {}
        self._robots: dict[str, _Robots] = {}

    @staticmethod
    def _origin(url: httpx.URL) -> str:
        if url.scheme != "https" or url.userinfo or not url.host:
            raise ValueError("Only public HTTPS URLs without credentials are supported")
        return str(url.copy_with(path="/", query=None, fragment=None)).rstrip("/")

    def _request(self, url: httpx.URL, delay: float, max_bytes: int):
        origin = self._origin(url)
        for attempt in range(self.attempts):
            previous = self._last_request.get(origin)
            if previous is not None:
                sleep(max(0, previous + delay - monotonic()))
            self._last_request[origin] = monotonic()
            try:
                with self.client.stream(
                    "GET",
                    url,
                    headers={"User-Agent": f"{AGENT}/1.0"},
                    follow_redirects=False,
                ) as response:
                    if (
                        response.status_code in {429, 503}
                        and "Retry-After" in response.headers
                    ):
                        raise ValueError(
                            f"Server requested a pause (HTTP {response.status_code}); retry later"
                        )
                    if response.status_code == 429 or response.status_code >= 500:
                        response.raise_for_status()
                    data = bytearray()
                    for block in response.iter_bytes():
                        data.extend(block)
                        if len(data) > max_bytes:
                            raise ValueError("Download exceeds the byte limit")
                    return response.status_code, response.headers, bytes(data)
            except (httpx.TransportError, httpx.HTTPStatusError):
                if attempt + 1 == self.attempts:
                    raise
                sleep(2**attempt)
        raise ValueError("No download attempts configured")

    def _policy(self, origin: str) -> _Robots:
        if origin not in self._robots:
            url = httpx.URL(f"{origin}/robots.txt")
            for _ in range(5):
                status, headers, data = self._request(url, self.delay, 512 * 1024)
                if status in {301, 302, 303, 307, 308}:
                    url = url.join(headers.get("location", ""))
                    if self._origin(url) != origin:
                        raise ValueError("Cross-origin robots redirect requires review")
                    continue
                if status in {404, 410}:
                    self._robots[origin] = _Robots("")
                    break
                if status != 200:
                    raise ValueError(f"Cannot verify robots.txt (HTTP {status})")
                text = data.decode("utf-8-sig")
                if text.lstrip().startswith("<"):
                    raise ValueError("robots.txt returned HTML")
                self._robots[origin] = _Robots(text)
                break
            else:
                raise ValueError("Too many robots redirects")
        return self._robots[origin]

    def fetch(self, document: DocumentSource) -> tuple[bytes, str]:
        url = httpx.URL(str(document.url))
        origin = self._origin(url)
        for _ in range(5):
            policy = self._policy(origin)
            if not policy.permits(url):
                raise ValueError("URL disallowed by robots.txt")
            if policy.delay > 60:
                raise ValueError("robots.txt requires a crawl delay above 60 seconds")
            status, headers, data = self._request(
                url, max(self.delay, policy.delay), MAX_BYTES
            )
            if status in {301, 302, 303, 307, 308}:
                url = url.join(headers.get("location", ""))
                if self._origin(url) != origin:
                    raise ValueError(
                        "Cross-origin document redirect requires manifest review"
                    )
                continue
            if status != 200:
                raise ValueError(f"HTTP {status}")
            expected = {
                "html": {"text/html", "application/xhtml+xml"},
                "pdf": {"application/pdf"},
            }
            if (
                headers.get("content-type", "").partition(";")[0].strip().lower()
                not in expected[document.format]
            ):
                raise ValueError("Unexpected HTTP content type")
            return data, str(url)
        raise ValueError("Too many document redirects")


class Receipt(BaseModel):
    document: DocumentSource
    document_id: str
    acquired_at: datetime
    resolved_url: HttpUrl
    local_path: str
    bytes: int = Field(gt=0)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    content_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


def _read_receipt(path: Path) -> Receipt | None:
    if path.exists():
        return Receipt.model_validate_json(path.read_bytes())
    return None


def _verified(path: Path, receipt: Receipt) -> bool:
    return (
        path.is_file()
        and path.stat().st_size == receipt.bytes
        and checksum(path) == receipt.sha256
    )


def acquire_geoai(
    root: Path,
    manifest: SourceManifest,
    fetcher: GeoAIFetcher,
    *,
    sources: set[str],
    limit: int = 2,
    offline: bool = False,
) -> tuple[list[Receipt], dict[str, str]]:
    """Return verified selected records and individual failures or intentional skips."""
    if limit < 1:
        raise ValueError("Per-source limit must be positive")
    receipts_dir = root / "manifests/geoai" / manifest.version
    known: dict[str, str] = {}
    for document in manifest.documents:
        try:
            receipt = _read_receipt(receipts_dir / f"{document.document_id}.json")
        except (OSError, ValueError):
            continue
        if receipt and _verified(root / document.relative_path, receipt):
            known[receipt.content_sha256] = document.document_id
            known[receipt.sha256] = document.document_id

    records: list[Receipt] = []
    issues: dict[str, str] = {}
    selected: dict[str, int] = {}
    for document in manifest.documents:
        if document.source not in sources or selected.get(document.source, 0) >= limit:
            continue
        selected[document.source] = selected.get(document.source, 0) + 1
        key = f"{document.source}/{document.slug}"
        target = root / document.relative_path
        receipt_path = receipts_dir / f"{document.document_id}.json"
        try:
            if document.currency == "superseded":
                raise ValueError("Skipped superseded documentation")
            if document.reuse == "permission-required":
                raise ValueError("Skipped pending permission to acquire")
            receipt = _read_receipt(receipt_path)
            if receipt and (
                receipt.document != document
                or receipt.document_id != document.document_id
                or receipt.local_path != document.relative_path.as_posix()
            ):
                raise ValueError(
                    "Receipt differs from the source manifest; review the snapshot version"
                )
            if receipt and _verified(target, receipt):
                records.append(receipt)
                continue
            if offline:
                raise ValueError("No checksum-verified local copy")
            data, resolved_url = fetcher.fetch(document)
            raw_digest = sha256(data).hexdigest()
            content_digest = _content_digest(data, document)
            if receipt and receipt.sha256 != raw_digest:
                raise ValueError(
                    "Upstream bytes differ from the recorded snapshot; review a new version"
                )
            if any(
                known.get(digest, document.document_id) != document.document_id
                for digest in (raw_digest, content_digest)
            ):
                raise ValueError("Duplicate content already acquired")
            if receipt is None and target.exists() and checksum(target) != raw_digest:
                raise ValueError(
                    "Existing raw copy belongs to another snapshot; choose a new slug"
                )
            if receipt is None:
                receipt = Receipt(
                    document=document,
                    document_id=document.document_id,
                    acquired_at=datetime.now(UTC),
                    resolved_url=resolved_url,
                    local_path=document.relative_path.as_posix(),
                    bytes=len(data),
                    sha256=raw_digest,
                    content_sha256=content_digest,
                )
            atomic_write(target, data)
            atomic_write(receipt_path, json_bytes(receipt.model_dump(mode="json")))
            known[raw_digest] = known[content_digest] = document.document_id
            records.append(receipt)
        except (OSError, ValueError, httpx.HTTPError, subprocess.TimeoutExpired) as exc:
            issues[key] = str(exc)
    for missing in sources - selected.keys():
        issues[missing] = "No matching documents in the source manifest"
    return records, issues
