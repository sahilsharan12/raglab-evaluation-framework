"""Validate the local development labels and optionally run the dense pilot."""

import argparse
from pathlib import Path

from raglab.config import load_config
from raglab.datasets.acquisition import atomic_write, json_bytes
from raglab.evaluation.geoai import validate_pilot
from raglab.experiments.geoai_pilot import run_pilot
from raglab.utilities.ollama import OllamaClient, OllamaError


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--corpus", type=Path, default=Path("data/processed/geoai/geoai-pilot-v1")
    )
    parser.add_argument(
        "--dataset", type=Path, default=Path("data/benchmarks/geoai-pilot-v1")
    )
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--context-window", type=int)
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        if args.context_window is not None:
            settings = config.dense.generation.model_dump()
            generation = type(config.dense.generation)(
                **(settings | {"context_window": args.context_window})
            )
            config = config.model_copy(
                update={
                    "dense": config.dense.model_copy(update={"generation": generation})
                }
            )
        if args.dataset.resolve().is_relative_to(args.corpus.resolve()):
            raise ValueError("Evaluation outputs must be outside the corpus")
        cases, paths, report = validate_pilot(
            args.corpus,
            args.dataset / "cases.jsonl",
            args.dataset / "pdf-review.json",
            config.dense.chunking,
        )
        atomic_write(args.dataset / "manifest.json", json_bytes(report["manifest"]))
        atomic_write(
            args.dataset / "case-review.jsonl",
            b"".join(map(json_bytes, report["cases"])),
        )
        print(json_bytes(report["manifest"]).decode(), end="", flush=True)
        if args.run:
            with OllamaClient(config.ollama) as client:
                rows, summary = run_pilot(client, config, paths, cases)
            summary |= {
                "dataset_fingerprint": report["manifest"]["dataset_fingerprint"]
            }
            atomic_write(
                args.dataset / "dense-results.jsonl", b"".join(map(json_bytes, rows))
            )
            atomic_write(args.dataset / "dense-summary.json", json_bytes(summary))
            print(json_bytes(summary).decode(), end="", flush=True)
    except (KeyError, OSError, ValueError, OllamaError) as exc:
        parser.exit(1, f"GeoAI pilot: {exc}\n")


if __name__ == "__main__":
    main()
