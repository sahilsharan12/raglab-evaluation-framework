"""Acquire public datasets, or verify downloads without a network request."""

import argparse
from pathlib import Path

import httpx

from raglab.datasets.acquisition import DATASETS, acquire


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", choices=DATASETS)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--limit", type=int, default=12, help="RAGBench rows (1–100)")
    parser.add_argument("--timeout", type=float, default=45)
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()

    failed = False
    with httpx.Client(timeout=args.timeout, follow_redirects=True) as client:
        for name in dict.fromkeys(args.datasets):
            try:
                path, receipt = acquire(
                    client,
                    args.data_dir,
                    name,
                    limit=args.limit,
                    offline=args.offline,
                    attempts=args.attempts,
                )
            except (OSError, ValueError) as exc:
                print(f"{name}: {exc}")
                failed = True
                continue
            print(
                f"{name}: {path} ({receipt['bytes']} bytes, sha256={receipt['sha256']})"
            )
    if failed:
        parser.exit(1)


if __name__ == "__main__":
    main()
