"""Allowlisted result readers for local development and validation artifacts."""

import csv
import io
import json

from raglab_app.catalog import read_object
from raglab_app.contracts import Evaluation, JobRequest, Run, RunDetail, Study
from raglab_app.settings import local_path

EXISTING = ("task007-architectures", "task007-models", "task007-gemma", "task008-smoke")
STUDY = "task008-optuna"
VALIDATION_RUNS = {
    "task010-architecture": "task010/architecture",
    "task010-embedding": "task010/embedding",
    "task010-chunking": "task010/chunking",
    "task010-generation": "task010/generation",
    "task010b-minilm": "task010b/minilm",
    "task010b-llama": "task010b/llama-validation",
}
VALIDATION_STUDIES = {"task010-optuna": "task010/optuna"}
HELD_OUT_SUMMARY = "task010b-held-out-summary"


class History:
    def __init__(self, settings, jobs):
        self.runs = local_path(settings.root, "runs")
        self.jobs = jobs

    def _directory(self, identity, kind):
        if kind == "run" and identity == HELD_OUT_SUMMARY:
            return local_path(self.runs, "task010b/held-out-summary")
        validation = VALIDATION_RUNS if kind == "run" else VALIDATION_STUDIES
        if identity in validation:
            return local_path(self.runs, validation[identity])
        if (kind == "run" and identity in EXISTING) or (
            kind == "study" and identity == STUDY
        ):
            return local_path(self.runs, identity)
        row = self.jobs.get(identity)
        if kind != (
            "study"
            if JobRequest.model_validate_json(row["payload"]).kind == "optimization"
            else "run"
        ):
            raise KeyError(identity)
        return self.jobs.directory(identity)

    def _manifest(self, identity):
        location = self._directory(identity, "run")
        path = local_path(location, "manifest.json")
        if not path.is_file():
            raise KeyError(identity)
        payload = read_object(path)
        groups = payload.get("datasets") or {
            name: {} for name in payload.get("dataset_fingerprints", {})
        }
        held_out = payload.get("held_out") or any(
            item.get("split") == "held-out" for item in groups.values()
        )
        if bool(held_out) != (identity == HELD_OUT_SUMMARY):
            raise KeyError(identity)
        runs = payload["experiments"]
        tracker = local_path(location, "mlflow-runs.json")
        relationship = read_object(tracker) if tracker.is_file() else {}
        item = Run(
            id=identity,
            kind="held-out"
            if held_out
            else "validation"
            if any(item.get("split") == "validation" for item in groups.values())
            else "development",
            experiments=len(runs),
            completed=sum(item.get("status") == "completed" for item in runs.values()),
            datasets=sorted(groups),
            mlflow_parent=relationship.get("parent_run_id"),
        )
        return location, payload, item, relationship

    def list(self):
        identities = (
            [
                row["id"]
                for row in self.jobs.list()
                if JobRequest.model_validate_json(row["payload"]).kind == "benchmark"
            ]
            + list(VALIDATION_RUNS)
            + list(EXISTING)
            + [HELD_OUT_SUMMARY]
        )
        result = []
        for identity in identities:
            try:
                result.append(self._manifest(identity)[2])
            except (KeyError, OSError, ValueError):
                continue
        return result

    def detail(self, identity):
        location, payload, item, relationship = self._manifest(identity)
        data = {}
        for name, run in payload["experiments"].items():
            data[name] = {
                key: run.get(key)
                for key in (
                    "status",
                    "configuration_fingerprint",
                    "model_revisions",
                    "datasets",
                    "selected_cases",
                    "failed_cases",
                )
            }
        return RunDetail(
            run=item,
            summaries=data,
            mlflow_children=relationship.get("child_run_ids", {}),
            predictions_available=item.kind != "held-out"
            and any(local_path(location, f"{name}.jsonl").is_file() for name in data),
        )

    def evaluation(self, identity, dataset=None):
        location, payload, summary, _ = self._manifest(identity)
        aggregates, cases = [], []
        for name, info in payload["experiments"].items():
            for group, scores in info.get("datasets", {}).items():
                if dataset and group != dataset:
                    continue
                for section, key_values in scores.items():
                    if not isinstance(key_values, dict):
                        continue
                    for key, value in key_values.items():
                        stats = value if isinstance(value, dict) else {"mean": value}
                        aggregates.append(
                            {
                                "experiment": name,
                                "dataset": group,
                                "section": section,
                                "metric": key,
                                **stats,
                            }
                        )
            if summary.kind == "held-out":
                continue
            predictions = local_path(location, f"{name}.jsonl")
            if predictions.is_file():
                with predictions.open(encoding="utf-8") as stream:
                    for line in stream:
                        if len(cases) >= 300:
                            break
                        row = json.loads(line)
                        group = row["dataset"]
                        if group not in summary.datasets or (
                            dataset and group != dataset
                        ):
                            continue
                        record = row["record"]
                        cases.append(
                            {
                                "experiment": name,
                                "dataset": group,
                                "case_id": record["case_id"],
                                "question": record.get("question"),
                                "answer": record["answer"]["text"],
                                "reference": record.get("reference_answer"),
                                "review_status": row.get("review_status"),
                                "scores": row.get("scores", {}),
                            }
                        )
            failure_path = local_path(location, f"{name}.failures.json")
            if failure_path.is_file():
                with failure_path.open(encoding="utf-8") as stream:
                    failures = json.load(stream)
                for row in failures:
                    if len(cases) >= 300:
                        break
                    if row["dataset"] not in summary.datasets or (
                        dataset and row["dataset"] != dataset
                    ):
                        continue
                    cases.append(
                        {
                            "experiment": name,
                            "dataset": row["dataset"],
                            "case_id": row["case_id"],
                            "failure": row.get("type", "Execution error"),
                            "attempt": row.get("attempt"),
                        }
                    )
        return Evaluation(run=summary, aggregates=aggregates, cases=cases)

    def studies(self):
        identities = (
            [
                row["id"]
                for row in self.jobs.list()
                if JobRequest.model_validate_json(row["payload"]).kind == "optimization"
            ]
            + list(VALIDATION_STUDIES)
            + [STUDY]
        )
        result = []
        for identity in identities:
            try:
                result.append(self.study(identity))
            except (KeyError, OSError, ValueError):
                continue
        return result

    def study(self, identity):
        location = self._directory(identity, "study")
        path = local_path(location, "trials.json")
        if not path.is_file():
            raise KeyError(identity)
        payload = read_object(path)
        return Study(
            id=identity,
            title=payload["study"],
            objectives=payload["objectives"],
            trials=[
                {
                    key: item[key]
                    for key in ("number", "state", "parameters", "values")
                    if key in item
                }
                for item in payload["trials"]
            ],
            pareto=[
                {key: value for key, value in item.items() if key != "configuration"}
                | {
                    "configuration": {
                        key: value
                        for key, value in item.get("configuration", {}).items()
                        if key in {"dense", "pipeline"}
                    }
                }
                for item in payload["pareto"]
            ],
        )


def csv_export(evaluation: Evaluation) -> str:
    buffer = io.StringIO(newline="")
    if evaluation.cases:
        rows = evaluation.cases
        fields = [
            "experiment",
            "dataset",
            "case_id",
            "question",
            "answer",
            "reference",
            "review_status",
            "failure",
            "scores",
        ]
    else:
        rows = evaluation.aggregates
        identifiers = ["experiment", "dataset", "section", "metric"]
        fields = identifiers + sorted(
            {key for row in rows for key in row}.difference(identifiers)
        )
    writer = csv.DictWriter(buffer, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    for source in rows:
        item = dict(source)
        if "scores" in item:
            item["scores"] = json.dumps(item["scores"], ensure_ascii=False)
        # Prevent spreadsheet formulas in free-text cells.
        for key, value in item.items():
            if isinstance(value, str) and value.lstrip().startswith(
                ("=", "+", "-", "@")
            ):
                item[key] = "'" + value
        writer.writerow(item)
    return buffer.getvalue()
