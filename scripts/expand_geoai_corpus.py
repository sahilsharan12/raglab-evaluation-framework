"""Extend the GeoAI snapshot using reviewed additions and existing receipts."""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
from bs4 import BeautifulSoup

from raglab.datasets.acquisition import atomic_write, json_bytes
from raglab.datasets.geoai import GeoAIFetcher, SourceManifest, acquire_geoai
from raglab.datasets.geoai_corpus import prepare_corpus


def expand(data: Path, manifest_path: Path, *, offline: bool, timeout: float) -> dict:
    catalog = data / "manifests/geoai"
    base = SourceManifest.model_validate_json((catalog / "sources.json").read_bytes())
    additions = SourceManifest.model_validate_json(manifest_path.read_bytes())
    if (
        base.version == additions.version
        or {doc.relative_path for doc in base.documents}
        & {doc.relative_path for doc in additions.documents}
        or {doc.document_id for doc in base.documents}
        & {doc.document_id for doc in additions.documents}
    ):
        raise ValueError("The expansion must use a new version and distinct sources")

    def fetch(documents):
        # Each origin keeps one client and its own throttle and robots policy.
        subset = additions.model_copy(update={"documents": documents})
        with httpx.Client(timeout=timeout) as client:
            return acquire_geoai(
                data,
                subset,
                GeoAIFetcher(client, delay=1, attempts=1),
                sources={doc.source for doc in documents},
                limit=len(documents),
                offline=offline,
            )

    origins = defaultdict(list)
    for doc in additions.documents:
        origins[(doc.url.scheme, doc.url.host, doc.url.port)].append(doc)
    with ThreadPoolExecutor(max_workers=min(4, len(origins))) as executor:
        results = list(executor.map(fetch, origins.values()))
    issues = {
        name: error for _, failures in results for name, error in failures.items()
    }
    acquired = []
    for records, _ in results:
        for receipt in records:
            document = receipt.document
            if document.source == "gee":
                soup = BeautifulSoup(
                    (data / receipt.local_path).read_bytes(), "html.parser"
                )
                notice = " ".join(soup.get_text(" ", strip=True).split()).casefold()
                if (
                    "except as otherwise noted, the content of this page is licensed"
                    not in notice
                    or "creative commons attribution 4.0" not in notice
                ):
                    issues[f"gee/{document.slug}"] = "No applicable page license notice"
                    continue
            acquired.append(document)
    if not acquired:
        return {"new_documents": 0, "issues": issues}
    merged = SourceManifest.model_validate(
        additions.model_dump() | {"documents": [*base.documents, *acquired]}
    )
    for doc in base.documents:
        name = f"{doc.document_id}.json"
        original = (catalog / base.version / name).read_bytes()
        target = catalog / merged.version / name
        if not target.is_file() or target.read_bytes() != original:
            atomic_write(target, original)
    output = data / "processed/geoai" / merged.version
    summary = prepare_corpus(
        data, merged, output, merged.version, exclude_generated_summaries=True
    )
    atomic_write(output / "sources.json", json_bytes(merged.model_dump(mode="json")))
    return {"new_documents": len(acquired), "issues": issues, "corpus": summary}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--timeout", type=float, default=8)
    args = parser.parse_args()
    manifest = args.manifest or args.data_dir / "manifests/geoai/expansion-task005.json"
    try:
        result = expand(
            args.data_dir, manifest, offline=args.offline, timeout=args.timeout
        )
    except (OSError, ValueError) as exc:
        parser.exit(1, f"GeoAI expansion: {exc}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
