"""Extract structured technical content from local HTML."""

import re
from pathlib import Path

import bs4
from bs4 import BeautifulSoup, NavigableString, Tag

from raglab.ingestion.extracted import Extraction, Section, normalize

_CHROME = """
    script, style, nav, header, footer, aside, form, button, noscript, iframe, video,
    audio, picture, img, svg, figure, [role=navigation], [role=banner],
    [role=complementary], .headerlink, .toc, .sidebar, .breadcrumb, .breadcrumbs,
    .devsite-page-rating, .devsite-article-meta, .devsite-banner,
    [id*=cookie i], [class*=cookie-banner i], .advertisement, .generic-card
"""
_HEADINGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
_MATH_ATTRIBUTES = ("data-latex", "alttext", "data-tex")


def _inline(tag: Tag) -> str:
    return normalize(tag.get_text("", strip=False))


def _block(tag: Tag) -> str | None:
    if tag.name == "pre":
        return normalize(tag.get_text(), layout=True)
    if tag.name == "table":
        return "\n".join(
            "\t".join(
                normalize(cell.get_text(" "))
                for cell in row.find_all(["th", "td"], recursive=False)
            )
            for row in tag.find_all("tr")
        ).strip("\n")
    if tag.name in {"ul", "ol"}:
        rows = []
        for index, item in enumerate(tag.find_all("li", recursive=False), start=1):
            label = f"{index}." if tag.name == "ol" else "-"
            nested = item.find_all(["ul", "ol"], recursive=False)
            children = [_block(child) or "" for child in nested]
            for child in nested:
                child.extract()
            rows.append(f"{label} {normalize(item.get_text(' '))}")
            rows.extend(
                f"  {line}" for child in children for line in child.splitlines()
            )
        return "\n".join(rows)
    if tag.name in {"p", "dt", "dd", "blockquote", "caption", "math"}:
        return _inline(tag)
    return None


def extract_html(path: Path, *, exclude_generated_summary: bool = False) -> Extraction:
    soup = BeautifulSoup(path.read_bytes().decode("utf-8"), "html.parser")
    if exclude_generated_summary:
        for node in soup.select("devsite-key-takeaways-panel"):
            node.decompose()
    for node in soup.select("math, [data-latex], [data-tex]"):
        if node.parent is None:
            continue
        tex = next((node.get(key) for key in _MATH_ATTRIBUTES if node.get(key)), None)
        annotation = node.find("annotation", attrs={"encoding": "application/x-tex"})
        if tex or annotation:
            node.replace_with(tex or annotation.get_text())
    for node in soup.select(_CHROME):
        node.decompose()
    root = (
        soup.select_one("article.devsite-article, article.bd-article")
        or soup.select_one("main, [role=main]")
        or soup.body
        or soup
    )
    for linebreak in root.find_all("br"):
        linebreak.replace_with(" ")
    sections = []
    headings: list[tuple[int, str]] = []
    blocks: list[str] = []
    anchor = None

    def flush() -> None:
        if blocks:
            sections.append(
                Section(
                    "\n\n".join(blocks), tuple(name for _, name in headings), anchor
                )
            )
            blocks.clear()

    def walk(node: Tag) -> None:
        nonlocal anchor
        if node.name in _HEADINGS:
            title = _inline(node)
            if title:
                flush()
                level = int(node.name[1])
                while headings and headings[-1][0] >= level:
                    headings.pop()
                headings.append((level, title))
                parent_section = node.find_parent(["section", "article"], id=True)
                anchor = node.get("id") or (
                    parent_section.get("id") if parent_section else None
                )
                blocks.append(title)
            return
        block = _block(node)
        if block is not None:
            if block:
                blocks.append(block)
            return
        # Capture bare text and inline runs without splitting identifiers in prose.
        pending = []
        for child in node.children:
            if isinstance(child, NavigableString):
                if type(child) is NavigableString:
                    pending.append(str(child))
            elif isinstance(child, Tag):
                if child.name in {
                    "a",
                    "span",
                    "strong",
                    "em",
                    "b",
                    "i",
                    "code",
                    "sub",
                    "sup",
                } and not child.find(["p", "div", "pre", "ul", "table"]):
                    pending.append(child.get_text())
                    continue
                if value := normalize("".join(pending)):
                    blocks.append(value)
                pending.clear()
                walk(child)
        if value := normalize("".join(pending)):
            blocks.append(value)

    walk(root)
    flush()
    warnings = []
    if not any(re.search(r"\w", section.text) for section in sections):
        warnings.append("HTML contains no substantive text")
    return Extraction(
        sections, f"beautifulsoup4 {bs4.__version__} / html.parser", warnings
    )
