"""Compare the prepared validation embedding or chunking presets without generation."""

import argparse
import json
import resource
from collections import OrderedDict
from pathlib import Path
from time import monotonic

import yaml

from raglab.config import load_config
from raglab.datasets.acquisition import atomic_write, json_bytes
from raglab.evaluation.geoai import grouped_span_metrics
from raglab.evaluation.retrieval import ranking_metrics
from raglab.experiments.comparison import Matrix, _datasets, _resolved, _select
from raglab.pipelines.registry import create_pipeline
from raglab.utilities.ollama import OllamaClient, OllamaError


def run(matrix, output, budget):
    deadline = monotonic() + budget
    datasets, manifests = _datasets(matrix, output)
    base = load_config(matrix.base_config)
    pool = OrderedDict()
    target = output / "retrieval.json"
    report = {"datasets": manifests, "experiments": {}}
    if target.is_file():
        previous = json.loads(target.read_bytes())
        if previous["datasets"] != manifests:
            raise ValueError("Existing results refer to another dataset")
        report = previous
    baseline = None
    baseline_path = output.parent / "embedding" / "retrieval.json"
    if output.name == "chunking" and baseline_path.is_file():
        embedding_report = json.loads(baseline_path.read_bytes())
        if embedding_report["datasets"] == manifests:
            baseline = embedding_report["experiments"].get("nomic")
    with OllamaClient(base.ollama) as client:
        installed = client.installed_models()
        for spec in matrix.experiments:
            config, revisions, fingerprint = _resolved(base, spec, installed, client)
            saved = report["experiments"].get(spec.id, {})
            if saved and saved["configuration_fingerprint"] != fingerprint:
                raise ValueError("Existing results refer to another configuration")
            if monotonic() >= deadline:
                break
            if (
                not saved
                and spec.id == "fixed"
                and baseline
                and baseline["configuration_fingerprint"] == fingerprint
                and all(
                    set(baseline["datasets"].get(dataset, ()))
                    == {
                        case.case_id
                        for case, _, _ in _select(
                            rows, spec, matrix.max_cases_per_dataset
                        )
                    }
                    for dataset, rows in datasets.items()
                )
            ):
                saved = baseline | {"reused_from": "embedding/nomic"}
                report["experiments"][spec.id] = saved
                atomic_write(target, json_bytes(report))
            with OllamaClient(config.ollama) as runtime:
                pipeline = create_pipeline(runtime, config, index_pool=pool)
                result = {
                    **saved,
                    "configuration_fingerprint": fingerprint,
                    "model_revisions": revisions,
                    "datasets": saved.get("datasets", {}),
                }
                report["experiments"][spec.id] = result
                indexed = None
                for dataset, dataset_rows in datasets.items():
                    rows = result["datasets"].setdefault(dataset, {})
                    for case, paths, support in _select(
                        dataset_rows, spec, matrix.max_cases_per_dataset
                    ):
                        if monotonic() >= deadline:
                            return
                        if case.case_id in rows and "error" not in rows[case.case_id]:
                            continue
                        try:
                            index_sample = None
                            if paths != indexed:
                                indexed = None
                                started = monotonic()
                                count = pipeline.index_documents(paths)
                                elapsed = (monotonic() - started) * 1000
                                indexed = paths
                                index = pipeline._index
                                trace = pipeline.index_execution
                                index_sample = {
                                    "indexing_ms": elapsed,
                                    "chunks": count,
                                    "average_chunk_chars": sum(
                                        len(item.text) for item in index._chunks
                                    )
                                    / count
                                    if count
                                    else None,
                                    "vector_bytes": index._vectors.nbytes
                                    if index._vectors is not None
                                    else 0,
                                    "embedding_calls": trace.embedding_calls,
                                    "embedding_ms": sum(
                                        call.latency_ms
                                        for call in trace.calls
                                        if call.stage == "embedding"
                                    ),
                                }
                            started = monotonic()
                            retrieved = pipeline.retrieve(case.question)
                            elapsed = (monotonic() - started) * 1000
                            spans, groups = [], []
                            for group in support.evidence_groups:
                                groups.append(
                                    list(range(len(spans), len(spans) + len(group)))
                                )
                                spans.extend(group)
                            rows[case.case_id] = {
                                "retrieval_ms": elapsed,
                                "index": index_sample,
                                "context_chars": sum(
                                    len(
                                        row.chunk.metadata.get(
                                            "parent_text", row.chunk.text
                                        )
                                    )
                                    for row in retrieved
                                ),
                                "metrics": ranking_metrics(
                                    retrieved,
                                    case.expected_source_ids,
                                    case.expected_chunk_ids,
                                    config.dense.top_k,
                                )
                                | grouped_span_metrics(
                                    spans, groups, [row.chunk for row in retrieved]
                                ),
                                "process_peak_rss_bytes": resource.getrusage(
                                    resource.RUSAGE_SELF
                                ).ru_maxrss
                                * 1024,
                            }
                        except (OllamaError, OSError, ValueError, RuntimeError) as exc:
                            rows[case.case_id] = {"error": type(exc).__name__}
                        atomic_write(target, json_bytes(report))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seconds", type=int, default=720)
    args = parser.parse_args()
    run(
        Matrix.model_validate(yaml.safe_load(args.matrix.read_bytes())),
        args.output,
        args.seconds,
    )


if __name__ == "__main__":
    main()
