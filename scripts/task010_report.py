"""Export sanitized validation aggregates and charts from stored Task 010 runs."""

import argparse
import csv
import json
from pathlib import Path
from statistics import fmean

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402
from numpy import percentile  # noqa: E402

from raglab.datasets.acquisition import atomic_write, json_bytes  # noqa: E402

STAGES = ("architecture", "embedding", "chunking", "generation")
PRIMARY = "evidence_group_recall_at_k"


def observed(values):
    return {
        "mean": fmean(values) if values else None,
        "n": len(values),
    }


def retrieval_manifest(source):
    experiments = {}
    for name, run in source["experiments"].items():
        breakdown = {}
        failed = 0
        for dataset, rows in run["datasets"].items():
            records = [entry for entry in rows.values() if "metrics" in entry]
            failed += len(rows) - len(records)
            metrics = {}
            for key in sorted({key for row in records for key in row["metrics"]}):
                metrics[key] = observed(
                    [
                        row["metrics"][key]
                        for row in records
                        if row["metrics"].get(key) is not None
                    ]
                )
            costs = {}
            index = [row["index"] for row in records if row["index"] is not None]
            for key in (
                "indexing_ms",
                "chunks",
                "average_chunk_chars",
                "vector_bytes",
                "embedding_ms",
            ):
                costs[key] = observed(
                    [row[key] for row in index if row[key] is not None]
                )
            for key in ("retrieval_ms", "context_chars", "process_peak_rss_bytes"):
                values = [row[key] for row in records]
                costs[key] = observed(values)
                if key == "retrieval_ms" and values:
                    costs[key].update(
                        p50=float(percentile(values, 50)),
                        p95=float(percentile(values, 95)),
                    )
            breakdown[dataset] = {
                "count": len(records),
                "deterministic": metrics,
                "efficiency": costs,
            }
        planned = sum(dataset["cases"] for dataset in source["datasets"].values())
        complete = sum(group["count"] for group in breakdown.values())
        experiments[name] = {
            "status": "completed" if complete == planned else "incomplete",
            "selected_cases": planned,
            "failed_cases": failed,
            "configuration_fingerprint": run["configuration_fingerprint"],
            "reused_from": run.get("reused_from"),
            "datasets": breakdown,
        }
    return {
        "datasets": source["datasets"],
        "experiments": experiments,
        "held_out": False,
    }


def flatten(stage, manifest):
    for name, run in manifest["experiments"].items():
        for dataset, group in run.get("datasets", {}).items():
            planned = manifest["datasets"][dataset]["cases"]
            for section, metrics in group.items():
                if not isinstance(metrics, dict):
                    continue
                for metric, values in metrics.items():
                    stats = values if isinstance(values, dict) else {"mean": values}
                    yield {
                        "stage": stage,
                        "configuration": name,
                        "dataset": dataset,
                        "section": section,
                        "metric": metric,
                        "observed_cases": group["count"],
                        "dataset_cases": planned,
                        "run_failures": run.get("failed_cases"),
                        "status": run["status"],
                        "fingerprint": run.get("configuration_fingerprint"),
                        **stats,
                    }


def coverage(stage, manifest, directory):
    for name, run in manifest["experiments"].items():
        planned = run["selected_cases"]
        successful = sum(group["count"] for group in run["datasets"].values())
        failed = run["failed_cases"]
        failures = directory / f"{name}.failures.json"
        yield {
            "stage": stage,
            "configuration": name,
            "status": run["status"],
            "planned": planned,
            "successful": successful,
            "failed": failed,
            "unattempted": planned - successful - failed,
            "reused_from": run.get("reused_from"),
            "explicit_timeouts": (
                sum(
                    "timeout" in row.get("type", "").casefold()
                    or "timed out" in row.get("message", "").casefold()
                    for row in json.loads(failures.read_bytes())
                )
                if failures.is_file()
                else (0 if not failed else None)
            ),
        }


def chart(rows, stage, metric, out, statistic="mean"):
    candidates = [
        row
        for row in rows
        if row["stage"] == stage
        and row["metric"] == metric
        and row.get(statistic) is not None
    ]
    datasets = sorted({row["dataset"] for row in candidates})
    if not datasets:
        return
    names = list(dict.fromkeys(row["configuration"] for row in candidates))
    size = max(4.5, len(names) * 0.26 + 1.9)
    fig, panels = plt.subplots(
        1,
        len(datasets),
        figsize=(3.4 * len(datasets) + 1.5, size),
        sharey=True,
        squeeze=False,
    )
    for dataset, axis in zip(datasets, panels[0], strict=True):
        for row in candidates:
            if row["dataset"] == dataset:
                pos = names.index(row["configuration"])
                axis.barh(pos, row[statistic], color="#24788f")
                if row.get("n") is not None:
                    axis.annotate(
                        f"n={row['n']}",
                        (row[statistic], pos),
                        xytext=(3, 0),
                        textcoords="offset points",
                        va="center",
                        fontsize=6,
                    )
        axis.set_yticks(range(len(names)), names)
        left, right = axis.get_xlim()
        axis.set_xlim(left, right * 1.24)
        axis.grid(axis="x", alpha=0.22)
        axis.set_axisbelow(True)
        axis.set_title(dataset)
    panels[0][0].invert_yaxis()
    fig.suptitle(
        f"{stage.title()} validation | {metric.replace('_', ' ')} ({statistic})"
    )
    fig.tight_layout()
    fig.savefig(out / f"{stage}-{metric}-{statistic}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def tradeoff(rows, output):
    for stage, metric, label in (
        ("architecture", PRIMARY, "Mean evidence-group Recall"),
        ("held-out", PRIMARY, "Mean evidence-group Recall"),
        ("generation", "semantic_correctness", "Mean native judge correctness"),
    ):
        quality = {
            (row["dataset"], row["configuration"]): row["mean"]
            for row in rows
            if row["stage"] == stage
            and row["metric"] == metric
            and row.get("mean") is not None
        }
        pairs = [
            row
            for row in rows
            if row["stage"] == stage
            and row["metric"] == "query_ms"
            and row.get("p95") is not None
            and (row["dataset"], row["configuration"]) in quality
        ]
        if not pairs:
            continue
        fig, axis = plt.subplots(figsize=(8, 4.7))
        datasets = sorted({row["dataset"] for row in pairs})
        for dataset in datasets:
            selected = [row for row in pairs if row["dataset"] == dataset]
            axis.scatter(
                [row["p95"] for row in selected],
                [quality[(dataset, row["configuration"])] for row in selected],
                label=dataset,
                alpha=0.75,
            )
        axis.set_xlabel("Query latency P95 (ms)")
        axis.set_ylabel(label)
        axis.legend()
        axis.grid(alpha=0.22)
        fig.tight_layout()
        fig.savefig(output / f"{stage}-quality-latency.png", dpi=300)
        plt.close(fig)


def trial_chart(trials, output):
    objectives = trials["objectives"]
    fig, axes = plt.subplots(
        1, len(objectives), figsize=(4.2 * len(objectives), 3.5), squeeze=False
    )
    complete = [trial for trial in trials["trials"] if trial.get("values") is not None]
    if complete:
        for i, (objective, axis) in enumerate(zip(objectives, axes[0], strict=True)):
            axis.plot(
                [trial["number"] for trial in complete],
                [trial["values"][i] for trial in complete],
                "o-",
                color="#24788f",
            )
            axis.set_title(objective.replace("_", " "))
            axis.set_xlabel("Trial")
            axis.grid(alpha=0.22)
        fig.tight_layout()
        fig.savefig(output / "optuna-history.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/task010"))
    args = parser.parse_args()
    output = args.root / "report"
    output.mkdir(parents=True, exist_ok=True)
    rows, counts = [], []
    for stage in STAGES:
        path = args.root / stage
        retrieval = path / "retrieval.json"
        manifest = path / "manifest.json"
        if retrieval.is_file():
            summary = retrieval_manifest(json.loads(retrieval.read_bytes()))
            atomic_write(manifest, json_bytes(summary))
        elif manifest.is_file():
            summary = json.loads(manifest.read_bytes())
            if summary.get("held_out"):
                raise ValueError("Only validation results are accepted")
        else:
            continue
        rows.extend(flatten(stage, summary))
        counts.extend(coverage(stage, summary, path))
    atomic_write(output / "metrics.json", json_bytes(rows))
    atomic_write(output / "coverage.json", json_bytes(counts))
    fields = sorted({key for row in rows for key in row})
    with (output / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, restval="N/A")
        writer.writeheader()
        writer.writerows(
            {key: "N/A" if value is None else value for key, value in row.items()}
            for row in rows
        )
    for stage in STAGES:
        for metric, statistic in (
            (PRIMARY, "mean"),
            ("reciprocal_rank", "mean"),
            ("precision_at_k", "mean"),
            ("ndcg_at_k", "mean"),
            ("query_ms", "p50"),
            ("query_ms", "p95"),
            ("retrieval_ms", "p95"),
            ("token_f1", "mean"),
            ("normalized_exact_match", "mean"),
            ("prompt_tokens", "mean"),
            ("output_tokens", "mean"),
            ("semantic_correctness", "mean"),
            ("faithfulness", "mean"),
            ("citation_validity", "mean"),
            ("citation_support", "mean"),
            ("correct_abstention_rate", "mean"),
            ("false_abstention_rate", "mean"),
        ):
            chart(rows, stage, metric, output, statistic)
    tradeoff(rows, output)
    study = args.root / "optuna/trials.json"
    if study.is_file():
        trial_chart(json.loads(study.read_bytes()), output)


if __name__ == "__main__":
    main()
