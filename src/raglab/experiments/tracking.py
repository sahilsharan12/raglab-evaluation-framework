"""Mirror completed local comparison artifacts to a local MLflow SQLite store."""

import argparse
import json
import math
import os
import platform
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from urllib.parse import unquote, urlsplit

from raglab.datasets.acquisition import atomic_write, json_bytes


def environment() -> dict:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        commit = None
    packages = {}
    for package in (
        "raglab",
        "numpy",
        "httpx",
        "mlflow",
        "dvc",
        "optuna",
        "onnxruntime",
        "faiss-cpu",
    ):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    return {
        "git_commit": commit,
        "python": platform.python_version(),
        "system": platform.system(),
        "packages": packages,
    }


def _numeric(client, run, name, value):
    if isinstance(value, (int, float)) and math.isfinite(value):
        client.log_metric(run, name, float(value))
        return True
    return False


def log_comparison(output: Path, store: Path) -> dict:
    """Use only an explicit SQLite URL and a checked local file artifact root."""
    os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
    os.environ["DO_NOT_TRACK"] = "true"
    os.environ["OTEL_SDK_DISABLED"] = "true"
    try:
        from mlflow import MlflowClient
    except ImportError as exc:
        raise ValueError("Install the optional experimentation extra") from exc

    output, store = output.resolve(), store.resolve()
    manifest = json.loads((output / "manifest.json").read_bytes())
    artifacts = store / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    client = MlflowClient(tracking_uri=f"sqlite:///{store / 'tracking.db'}")
    experiment_name = "RAGLab comparisons"
    experiment = client.get_experiment_by_name(experiment_name)
    experiment_id = (
        experiment.experiment_id
        if experiment
        else client.create_experiment(
            experiment_name, artifact_location=artifacts.as_uri()
        )
    )
    experiment = client.get_experiment(experiment_id)
    location = urlsplit(experiment.artifact_location)
    if (
        location.scheme != "file"
        or location.netloc
        or Path(unquote(location.path)).resolve() != artifacts.resolve()
    ):
        raise ValueError("MLflow artifact location must match the local store")
    metadata = environment()
    parent = client.create_run(
        experiment_id,
        run_name=output.name,
        tags={
            "raglab.kind": "comparison",
            "raglab.git_commit": metadata["git_commit"] or "unavailable",
        },
    ).info.run_id
    runs = {}
    try:
        for name in ("manifest.json", "summary.csv"):
            if (output / name).is_file():
                client.log_artifact(parent, str(output / name))
        client.log_dict(parent, metadata, "environment.json")
        for name, info in manifest["experiments"].items():
            run = client.create_run(
                experiment_id,
                run_name=name,
                tags={"mlflow.parentRunId": parent, "raglab.status": info["status"]},
            ).info.run_id
            runs[name] = run
            try:
                settings = info.get("configuration") or {}
                models = info.get("model_revisions") or {}
                params = {
                    "architecture": settings.get("pipeline", {}).get("name")
                    or info.get("requested_configuration", {}).get("architecture"),
                    "configuration_fingerprint": info.get("configuration_fingerprint"),
                    "embedding_revision": models.get("embedding", {}).get("digest")
                    or models.get("embedding", {}).get("revision"),
                    "generation_revision": models.get("generation", {}).get("digest"),
                    "reranker_revision": (models.get("reranker") or {}).get("revision"),
                    "top_k": settings.get("dense", {}).get("top_k"),
                    **{
                        f"chunking.{key}": value
                        for key, value in settings.get("dense", {})
                        .get("chunking", {})
                        .items()
                    },
                    **{
                        f"retrieval.{key}": value
                        for key, value in settings.get("pipeline", {}).items()
                    },
                }
                for key, value in params.items():
                    if value is not None:
                        client.log_param(run, key, str(value))
                for dataset, identity in manifest.get("datasets", {}).items():
                    for key, value in identity.items():
                        client.log_param(run, f"{dataset}.{key}", str(value))
                unavailable = []
                for dataset, summary in info.get("datasets", {}).items():
                    _numeric(client, run, f"{dataset}.cases", summary["count"])
                    for category, values in summary.items():
                        if not isinstance(values, dict):
                            continue
                        for metric, value in values.items():
                            fields = (
                                value if isinstance(value, dict) else {"value": value}
                            )
                            for statistic, observation in fields.items():
                                key = f"{dataset}.{category}.{metric}.{statistic}"
                                if not _numeric(client, run, key, observation):
                                    unavailable.append(key)
                _numeric(client, run, "cases.failed", info.get("failed_cases"))
                _numeric(client, run, "cases.selected", info.get("selected_cases"))
                client.log_dict(
                    run,
                    {
                        "unavailable": unavailable,
                        "status": info["status"],
                        "error": info.get("error"),
                    },
                    "availability.json",
                )
                client.log_dict(run, info, "experiment.json")
                for filename in (f"{name}.jsonl", f"{name}.failures.json"):
                    if Path(filename).name != filename:
                        raise ValueError(
                            "Experiment artifact must be a file in the output directory"
                        )
                    if (output / filename).is_file():
                        client.log_artifact(run, str(output / filename))
            except Exception:
                client.set_terminated(run, "FAILED")
                raise
            client.set_terminated(
                run,
                {
                    "completed": "FINISHED",
                    "budget_exhausted": "KILLED",
                }.get(info["status"], "FAILED"),
            )
    except Exception:
        client.set_terminated(parent, "FAILED")
        raise
    client.set_terminated(parent, "FINISHED")
    result = {
        "parent_run_id": parent,
        "child_run_ids": runs,
        "sqlite": str(store / "tracking.db"),
    }
    atomic_write(output / "mlflow-runs.json", json_bytes(result))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--store", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(log_comparison(args.output, args.store)))


if __name__ == "__main__":
    main()
