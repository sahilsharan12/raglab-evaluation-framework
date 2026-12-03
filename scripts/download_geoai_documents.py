"""Download or verify a GeoAI documentation pilot from a reviewed manifest."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import httpx

from raglab.datasets.geoai import SOURCES, GeoAIFetcher, SourceManifest, acquire_geoai


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", nargs="+", choices=SOURCES, default=SOURCES)
    parser.add_argument("--limit", type=int, default=2, help="Documents per source")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--attempts", type=int, choices=range(1, 5), default=2)
    parser.add_argument(
        "--delay", type=float, default=1.0, help="Seconds between requests per origin"
    )
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if not (args.limit >= 1 and 0 < args.timeout <= 120 and 0.5 <= args.delay <= 60):
        parser.error("Require limit >= 1, timeout in (0, 120] and delay in [0.5, 60]")
    try:
        path = args.manifest or args.data_dir / "manifests/geoai/sources.json"
        manifest = SourceManifest.model_validate_json(path.read_bytes())
        with httpx.Client(timeout=args.timeout) as client:
            records, issues = acquire_geoai(
                args.data_dir,
                manifest,
                GeoAIFetcher(client, args.delay, args.attempts),
                sources=set(args.sources),
                limit=args.limit,
                offline=args.offline,
            )
    except (OSError, ValueError) as exc:
        parser.exit(1, f"GeoAI acquisition: {exc}\n")
    contents = sorted((record.document_id, record.sha256) for record in records)
    fingerprint = sha256(json.dumps(contents).encode()).hexdigest()
    print(
        json.dumps(
            {
                "version": manifest.version,
                "documents": len(records),
                "selection_sha256": fingerprint,
                "bytes": sum(record.bytes for record in records),
                "by_source": Counter(record.document.source for record in records),
                "by_format": Counter(record.document.format for record in records),
                "files": [record.local_path for record in records],
                "issues": issues,
            },
            indent=2,
        )
    )
    if issues:
        parser.exit(1)


if __name__ == "__main__":
    main()
