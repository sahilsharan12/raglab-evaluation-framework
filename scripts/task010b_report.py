"""Export numeric aggregates from the completed, authorized held-out run."""

import csv
import io
import json
from pathlib import Path

import task010_report as report

from raglab.datasets.acquisition import atomic_write, json_bytes

ROOT = Path("runs/task010")
OUTPUT = Path("runs/task010b/held-out-summary")


def aggregate(manifest):
    datasets = manifest["datasets"]
    if not manifest["held_out"] or any(
        data["split"] != "held-out" for data in datasets.values()
    ):
        raise ValueError("A held-out comparison manifest is required")
    experiments = {}
    for name, run in manifest["experiments"].items():
        groups = {}
        for dataset, metrics in run["datasets"].items():
            groups[dataset] = {
                section: {
                    metric: {
                        key: value
                        for key, value in stats.items()
                        if value is None or isinstance(value, (int, float))
                    }
                    if isinstance(stats, dict)
                    else stats
                    for metric, stats in values.items()
                    if stats is None or isinstance(stats, (int, float, dict))
                }
                if isinstance(values, dict)
                else values
                for section, values in metrics.items()
                if isinstance(values, (dict, int))
            }
        experiments[name] = {
            "status": run["status"],
            "selected_cases": run["selected_cases"],
            "failed_cases": run["failed_cases"],
            "configuration_fingerprint": run["configuration_fingerprint"],
            "datasets": groups,
        }
    return {
        "held_out": True,
        "datasets": datasets,
        "experiments": experiments,
    }


def main():
    manifest = aggregate(json.loads((ROOT / "held-out/manifest.json").read_bytes()))
    atomic_write(OUTPUT / "manifest.json", json_bytes(manifest))
    stage = "held-out"
    rows = list(report.flatten(stage, manifest))
    atomic_write(OUTPUT / "metrics.json", json_bytes(rows))
    if rows:
        csv_buffer = io.StringIO()
        writer = csv.DictWriter(
            csv_buffer, fieldnames=sorted({key for row in rows for key in row})
        )
        writer.writeheader()
        writer.writerows(rows)
        atomic_write(OUTPUT / "metrics.csv", csv_buffer.getvalue().encode())
    atomic_write(
        OUTPUT / "coverage.json",
        json_bytes(list(report.coverage(stage, manifest, ROOT / "held-out"))),
    )
    for metric, stat in (
        ("evidence_group_recall_at_k", "mean"),
        ("reciprocal_rank", "mean"),
        ("ndcg_at_k", "mean"),
        ("token_f1", "mean"),
        ("citation_validity", "mean"),
        ("precision", "mean"),
        ("recall", "mean"),
        ("f1", "mean"),
        ("false_abstention_rate", "mean"),
        ("query_ms", "p50"),
        ("query_ms", "p95"),
    ):
        report.chart(rows, stage, metric, OUTPUT, stat)
    report.tradeoff(rows, OUTPUT)


if __name__ == "__main__":
    main()
