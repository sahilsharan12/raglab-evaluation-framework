"""Bounded retrieval-only Optuna studies on development or validation data."""

import argparse
import json
from collections import OrderedDict
from pathlib import Path
from statistics import fmean
from time import monotonic

import yaml
from pydantic import Field, model_validator

from raglab.config import ChunkingConfig, PipelineConfig, load_config
from raglab.datasets.acquisition import atomic_write, json_bytes
from raglab.evaluation.geoai import grouped_span_metrics
from raglab.evaluation.retrieval import ranking_metrics
from raglab.experiments.checkpoints import implementation_fingerprint, output_lock
from raglab.experiments.comparison import Experiment, Matrix, _datasets, _resolved
from raglab.pipelines.registry import create_pipeline
from raglab.schemas import Record
from raglab.utilities.artifacts import fingerprint
from raglab.utilities.ollama import (
    OllamaClient,
    OllamaError,
    check_deadline,
    run_budget,
)

_RETRIEVAL_ONLY = {
    "dense",
    "sparse",
    "hybrid",
    "hybrid-rerank",
    "parent-child",
    "graph",
}


class StudyConfig(Record):
    matrix: Matrix
    study_name: str = Field(pattern=r"^[a-zA-Z0-9_-]+$")
    objectives: list[str] = Field(
        default_factory=lambda: ["evidence_group_recall", "mrr", "latency_ms"]
    )
    top_k: tuple[int, int] = (1, 5)
    size: tuple[int, int] = (256, 1000)
    overlap: tuple[int, int] = (0, 150)
    fusion_constant: tuple[int, int] = (20, 90)
    dense_weight: tuple[float, float] = (0.25, 0.75)
    reranker_candidates: tuple[int, int] = (6, 20)
    # Thresholds live on backend-specific score scales. Supply ranges per architecture.
    relevance_thresholds: dict[str, tuple[float, float]] = Field(default_factory=dict)
    seed: int = Field(default=19, ge=0, le=2**31)
    trials: int = Field(default=4, ge=1, le=1000)
    timeout_seconds: float = Field(default=120, gt=0, allow_inf_nan=False)
    trial_timeout_seconds: float = Field(default=35, gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_scope(self):
        if self.matrix.prepared_held_out or self.matrix.frozen_configurations:
            raise ValueError(
                "Optimization only accepts development or validation inputs"
            )
        if any(
            item.architecture not in _RETRIEVAL_ONLY for item in self.matrix.experiments
        ):
            raise ValueError(
                "Choose a retrieval-only architecture for every optimization entry"
            )
        if (
            not self.objectives
            or len(set(self.objectives)) != len(self.objectives)
            or set(self.objectives) - {"evidence_group_recall", "mrr", "latency_ms"}
        ):
            raise ValueError("Choose unique supported objectives")
        if (
            self.overlap[0] >= self.size[0]
            or self.reranker_candidates[1] < self.top_k[1]
        ):
            raise ValueError(
                "Search ranges leave an incompatible size or reranker budget"
            )
        for pair in (
            self.top_k,
            self.size,
            self.overlap,
            self.fusion_constant,
            self.dense_weight,
            self.reranker_candidates,
            *self.relevance_thresholds.values(),
        ):
            if pair[1] < pair[0]:
                raise ValueError("Search bounds must be ascending")
        return self


def suggest(trial, study: StudyConfig, spec: Experiment, config):
    arch = spec.architecture
    k = trial.suggest_int("top_k", *study.top_k)
    size = trial.suggest_int("chunk_size", *study.size)
    overlap = trial.suggest_int(
        "chunk_overlap", study.overlap[0], min(size - 1, study.overlap[1])
    )
    chunking = ChunkingConfig.model_validate(
        config.dense.chunking.model_dump()
        | {
            "size": size,
            "overlap": overlap,
        }
    )
    changes = {}
    if arch in {"hybrid", "hybrid-rerank"}:
        changes["fusion_constant"] = trial.suggest_int(
            "fusion_constant", *study.fusion_constant
        )
        changes["dense_weight"] = trial.suggest_float(
            "dense_weight", *study.dense_weight
        )
    if arch == "hybrid-rerank":
        changes["candidates"] = trial.suggest_int(
            "reranker_candidates",
            max(k, study.reranker_candidates[0]),
            study.reranker_candidates[1],
        )
    else:
        changes["candidates"] = max(k, config.pipeline.candidates)
    if arch in study.relevance_thresholds:
        changes["relevance_threshold"] = trial.suggest_float(
            "relevance_threshold", *study.relevance_thresholds[arch]
        )
    return config.model_copy(
        update={
            "dense": config.dense.model_copy(update={"top_k": k, "chunking": chunking}),
            "pipeline": PipelineConfig.model_validate(
                config.pipeline.model_dump() | changes
            ),
        }
    )


def _measure(config, rows, pool):
    scores = []
    with OllamaClient(config.ollama) as client:
        pipeline = create_pipeline(client, config, index_pool=pool)
        indexed = None
        for case, paths, support in rows:
            check_deadline()
            if paths != indexed:
                if not pipeline.index_documents(paths):
                    raise ValueError("Optimization index is empty")
                indexed = paths
            start = monotonic()
            retrieved = pipeline.retrieve(case.question)
            latency = (monotonic() - start) * 1000
            mrr = ranking_metrics(
                retrieved,
                case.expected_source_ids,
                case.expected_chunk_ids,
                config.dense.top_k,
            )["reciprocal_rank"]
            spans, groups = [], []
            for group in support.evidence_groups:
                groups.append(list(range(len(spans), len(spans) + len(group))))
                spans.extend(group)
            evidence = grouped_span_metrics(
                spans, groups, [item.chunk for item in retrieved]
            )
            scores.append(
                {
                    "evidence_group_recall": evidence.get("evidence_group_recall_at_k"),
                    "mrr": mrr,
                    "latency_ms": latency,
                }
            )
    return scores


class TrialFailed(RuntimeError):
    """A retryable trial failure recorded in the study."""


def optimize(config: StudyConfig, output: Path) -> dict:
    try:
        import optuna
    except ImportError as exc:
        raise ValueError("Install the optional experimentation extra") from exc
    if output.resolve().is_relative_to(Path("data/benchmarks").resolve()) or any(
        output.resolve().is_relative_to(path.resolve().parent)
        for path in config.matrix.prepared_validation
    ):
        raise ValueError("Optimization output must be outside prepared data")
    base = load_config(config.matrix.base_config)
    with output_lock(output), OllamaClient(base.ollama) as client:
        datasets, manifests = _datasets(config.matrix, output)
        installed = client.installed_models()
        entries = [
            (spec, *_resolved(base, spec, installed, client))
            for spec in config.matrix.experiments
        ]
        by_id = {entry[0].id: entry for entry in entries}
        if len(by_id) != len(entries):
            raise ValueError("Optimization experiment IDs must be unique")
        selected = {
            spec.id: {
                name: [
                    (case, paths, support)
                    for case, paths, support in rows
                    if case.reference_answer != "ABSTAIN"
                    and (spec.cases is None or case.case_id in spec.cases)
                ][: config.matrix.max_cases_per_dataset]
                for name, rows in datasets.items()
            }
            for spec, *_ in entries
        }
        if any(not any(datasets.values()) for datasets in selected.values()):
            raise ValueError("Each optimization entry needs answerable cases")
        identity = fingerprint(
            [
                implementation_fingerprint(),
                manifests,
                config.model_dump(mode="json", exclude={"trials", "timeout_seconds"}),
                {spec.id: identity for spec, _, _, identity in entries},
            ]
        )
        storage = f"sqlite:///{output.resolve() / 'study.db'}"
        study = optuna.create_study(
            study_name=config.study_name,
            storage=storage,
            load_if_exists=True,
            directions=[
                "minimize" if name == "latency_ms" else "maximize"
                for name in config.objectives
            ],
            sampler=optuna.samplers.TPESampler(seed=config.seed),
        )
        previous = study.user_attrs.get("raglab_fingerprint")
        if previous is None and not study.trials:
            study.set_user_attr("raglab_fingerprint", identity)
        elif previous != identity:
            raise ValueError(
                "Study inputs or configuration changed; choose a new study"
            )
        for trial in study.get_trials(
            deepcopy=False, states=(optuna.trial.TrialState.RUNNING,)
        ):
            study.tell(trial.number, state=optuna.trial.TrialState.FAIL)
        pool = OrderedDict()
        started = monotonic()

        def objective(trial):
            name = (
                trial.suggest_categorical("experiment", list(by_id))
                if len(by_id) > 1
                else next(iter(by_id))
            )
            spec, base_config, models, _ = by_id[name]
            try:
                configured = suggest(trial, config, spec, base_config)
                trial.set_user_attr("configuration", configured.model_dump(mode="json"))
                trial.set_user_attr("model_revisions", models)
                remaining = min(
                    config.trial_timeout_seconds,
                    config.timeout_seconds - (monotonic() - started),
                )
                with run_budget(max(remaining, 0), 0) as budget:
                    per_dataset = {
                        name: _measure(configured, rows, pool)
                        for name, rows in selected[spec.id].items()
                        if rows
                    }
                means = {
                    dataset: {
                        metric: fmean(values)
                        if (
                            values := [
                                row[metric] for row in rows if row[metric] is not None
                            ]
                        )
                        else None
                        for metric in config.objectives
                    }
                    for dataset, rows in per_dataset.items()
                }
                trial.set_user_attr("datasets", means)
                trial.set_user_attr("llm_calls", budget.calls)
                # Average dataset-level scores, without pooling dependent benchmark cases.
                values = []
                for metric in config.objectives:
                    applicable = [
                        row[metric] for row in means.values() if row[metric] is not None
                    ]
                    if not applicable:
                        raise ValueError(f"Objective is unavailable: {metric}")
                    values.append(fmean(applicable))
                return values[0] if len(values) == 1 else values
            except (OSError, OllamaError, ValueError, RuntimeError) as exc:
                trial.set_user_attr("error", str(exc))
                raise TrialFailed(str(exc)) from exc

        remaining = max(config.trials - len(study.trials), 0)
        if remaining:
            study.sampler = optuna.samplers.TPESampler(
                seed=config.seed + len(study.trials)
            )
            study.optimize(
                objective,
                n_trials=remaining,
                timeout=config.timeout_seconds,
                catch=(TrialFailed,),
                n_jobs=1,
            )
        trials = [
            {
                "number": trial.number,
                "state": trial.state.name,
                "parameters": trial.params,
                "values": trial.values,
                "details": trial.user_attrs,
            }
            for trial in study.trials
        ]
        pareto = [
            {
                "trial": trial.number,
                "values": trial.values,
                "parameters": trial.params,
                "configuration": trial.user_attrs["configuration"],
            }
            for trial in study.best_trials
        ]
        for choice in pareto:
            atomic_write(
                output / f"best-trial-{choice['trial']}.yaml",
                yaml.safe_dump(choice["configuration"]).encode(),
            )
        report = {
            "study": config.study_name,
            "fingerprint": identity,
            "objectives": config.objectives,
            "trials": trials,
            "pareto": pareto,
            "dataset_fingerprints": manifests,
        }
        atomic_write(output / "trials.json", json_bytes(report))
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trials", type=int)
    args = parser.parse_args()
    try:
        content = yaml.safe_load(args.config.read_bytes())
        if args.trials is not None:
            content["trials"] = args.trials
        result = optimize(StudyConfig.model_validate(content), args.output)
    except (OSError, OllamaError, ValueError, yaml.YAMLError) as exc:
        parser.exit(1, f"Optimization: {exc}\n")
    print(
        json.dumps(
            {
                "study": result["study"],
                "trials": len(result["trials"]),
                "pareto": [item["trial"] for item in result["pareto"]],
            }
        )
    )


if __name__ == "__main__":
    main()
