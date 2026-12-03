"""Profile one bundled query repeatedly using the same local pipeline and index."""

import argparse
import json
from pathlib import Path
from time import monotonic

import httpx

from raglab.config import load_config
from raglab.datasets.acquisition import atomic_write
from raglab.experiments.comparison import Experiment, _resolved
from raglab.pipelines.registry import create_pipeline
from raglab.utilities.ollama import OllamaClient


def residency(client):
    try:
        response = client.get("/api/ps")
        response.raise_for_status()
        return [
            {"name": model["name"], "vram_bytes": model.get("size_vram")}
            for model in response.json()["models"]
        ]
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    base = load_config("configs/experiments/task008-base.yaml")
    with OllamaClient(base.ollama) as inventory:
        config, revisions, _ = _resolved(
            base,
            Experiment(id="dense", architecture="dense"),
            inventory.installed_models(),
            inventory,
        )
    question = "What is the spatial resolution of Sentinel-2 Band 8?"
    with (
        OllamaClient(config.ollama) as client,
        httpx.Client(
            base_url=str(config.ollama.endpoint), timeout=3, trust_env=False
        ) as monitor,
    ):
        pipeline = create_pipeline(client, config, "dense")
        paths = sorted(Path("data/raw/sample").glob("*.txt"))
        started = monotonic()
        count = pipeline.index_documents(paths)
        indexing_ms = (monotonic() - started) * 1000
        index_trace = pipeline.index_execution.model_dump(mode="json")
        samples = []
        for _ in range(3):
            before = residency(monitor)
            answer, _, timing = pipeline.query_with_timings(question)
            samples.append(
                {
                    "timing": timing.model_dump(mode="json"),
                    "telemetry": answer.inference.model_dump(mode="json")
                    if answer.inference
                    else None,
                    "calls": [
                        call.model_dump(mode="json")
                        for call in pipeline.execution.calls
                    ],
                    "context_chars": pipeline.execution.context_chars,
                    "citations": len(answer.cited_chunk_ids),
                    "models_before_query": before,
                    "models_after_query": residency(monitor),
                }
            )
        started = monotonic()
        pipeline.index_documents(paths)
        repeat_indexing_ms = (monotonic() - started) * 1000
        repeat_index_trace = pipeline.index_execution.model_dump(mode="json")
    atomic_write(
        args.output,
        json.dumps(
            {
                "generation_model": config.ollama.generation_model,
                "model_revisions": revisions,
                "indexing_ms": indexing_ms,
                "index_trace": index_trace,
                "repeat_indexing_ms": repeat_indexing_ms,
                "repeat_index_trace": repeat_index_trace,
                "chunks": count,
                "queries": samples,
            },
            indent=2,
        ).encode(),
    )


if __name__ == "__main__":
    main()
