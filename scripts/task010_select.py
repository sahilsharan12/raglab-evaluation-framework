"""Freeze complete Task 010 validation finalists without opening held-out inputs."""

import json
from pathlib import Path
from statistics import fmean

import yaml
from numpy import percentile

from raglab.datasets.acquisition import atomic_write, json_bytes
from raglab.experiments.comparison import freeze_manifest

INDEPENDENT = ("geoai", "squad", "hotpotqa")


def rank(root, manifest):
    results = {}
    for name, run in manifest["experiments"].items():
        groups = run["datasets"]
        if run["status"] != "completed" or any(
            groups[dataset]["count"] != meta["cases"]
            for dataset, meta in manifest["datasets"].items()
        ):
            continue
        metrics = [groups[dataset]["deterministic"] for dataset in INDEPENDENT]
        rows = [
            json.loads(line)
            for line in (root / f"{name}.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        latency = [
            row["scores"]["efficiency"]["query_ms"]
            for row in rows
            if row["dataset"] in INDEPENDENT
        ]
        results[name] = {
            "recall": fmean(
                row["evidence_group_recall_at_k"]["mean"] for row in metrics
            ),
            "mrr": fmean(row["reciprocal_rank"]["mean"] for row in metrics),
            "p95_ms": float(percentile(latency, 95)),
            "configuration_fingerprint": run["configuration_fingerprint"],
        }
    return results


def main():
    root = Path("runs/task010")
    source = root / "architecture/manifest.json"
    manifest = json.loads(source.read_bytes())
    candidates = rank(source.parent, manifest)
    if "dense" not in candidates:
        raise ValueError("A complete dense baseline is required to freeze")
    best = max(
        candidates,
        key=lambda name: (candidates[name]["recall"], candidates[name]["mrr"]),
    )
    winner = candidates[best]
    efficient = [
        name
        for name, row in candidates.items()
        if name != best
        and row["recall"] >= winner["recall"] - 0.02
        and row["mrr"] >= winner["mrr"] - 0.02
        and row["p95_ms"] < winner["p95_ms"]
    ]
    chosen = {
        "baseline": "dense",
        "best": best,
        "efficient": min(efficient, key=lambda name: candidates[name]["p95_ms"])
        if efficient
        else None,
    }
    selected = list(dict.fromkeys(name for name in chosen.values() if name))
    target = root / "frozen-finalists.json"
    freeze_manifest(source, target, selected)
    matrix = yaml.safe_load(
        Path("configs/experiments/task008-F-frozen-held-out.yaml").read_bytes()
    )
    matrix["frozen_configurations"] = str(target)
    matrix["experiments"] = [{"id": name, "architecture": name} for name in selected]
    matrix["max_run_llm_calls"] = 163 * len(selected) * 5
    atomic_write(
        root / "held-out-finalists.yaml",
        yaml.safe_dump(matrix, sort_keys=False).encode(),
    )
    atomic_write(
        root / "selection.json",
        json_bytes(
            {
                "selected": chosen,
                "scores": candidates,
                "protocol": "selection-protocol.txt",
            }
        ),
    )


if __name__ == "__main__":
    main()
