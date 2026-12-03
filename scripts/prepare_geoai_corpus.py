"""Prepare a UTF-8 GeoAI corpus entirely from local acquisitions."""

import argparse
import json
import re
from pathlib import Path

from raglab.datasets.geoai import SourceManifest
from raglab.datasets.geoai_corpus import prepare_corpus


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--version")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Explicit offline mode (also the default)",
    )
    parser.add_argument("--force-rebuild", action="store_true")
    args = parser.parse_args()
    try:
        path = args.manifest or args.data_dir / "manifests/geoai/sources.json"
        manifest = SourceManifest.model_validate_json(path.read_bytes())
        version = args.version or manifest.version
        if not re.fullmatch(r"[a-z0-9]+(?:[.-][a-z0-9]+)*", version):
            raise ValueError("Invalid corpus version")
        output = args.output_dir or args.data_dir / "processed/geoai" / version
        summary = prepare_corpus(
            args.data_dir, manifest, output, version, force=args.force_rebuild
        )
    except (OSError, ValueError) as exc:
        parser.exit(1, f"GeoAI preparation: {exc}\n")
    print(json.dumps(summary | {"output": str(output)}, indent=2))


if __name__ == "__main__":
    main()
