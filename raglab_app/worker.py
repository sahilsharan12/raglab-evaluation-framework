"""Fixed worker entry point for a validated request stored in the local job database."""

import argparse

from raglab.datasets.acquisition import atomic_write, json_bytes
from raglab.experiments.comparison import Matrix, run_matrix
from raglab.experiments.optimization import StudyConfig, optimize
from raglab_app.contracts import JobRequest
from raglab_app.engine import Engine
from raglab_app.jobs import JobStore
from raglab_app.settings import Settings, local_path


def execute(settings, job_id):
    store = JobStore(settings)
    row = store.get(job_id)
    if row["status"] != "running":
        raise ValueError("Only a claimed job may execute")
    request = JobRequest.model_validate_json(row["payload"])
    engine = Engine(settings)
    output = store.directory(job_id)
    base = engine.base(
        min(
            max(item.timeout_seconds for item in request.settings),
            request.timeout_seconds,
        )
    )
    base_path = local_path(output, "app-config.json")
    atomic_write(base_path, json_bytes(base.model_dump(mode="json")))
    source = (
        local_path(settings.root, "tests/fixtures/task007_challenge.json")
        if request.dataset == "challenge"
        else None
    )
    validation = [] if source else [engine.catalog.validation_path(request.dataset)]
    matrix = Matrix(
        base_config=base_path,
        challenge=source,
        prepared_validation=validation,
        experiments=[
            engine.spec(item, f"{item.architecture}-{index}")
            for index, item in enumerate(request.settings, 1)
        ],
        max_cases_per_dataset=request.case_limit,
        max_run_seconds=request.timeout_seconds,
        max_run_llm_calls=request.max_llm_calls,
    )
    if request.kind == "optimization":
        report = optimize(
            StudyConfig(
                matrix=matrix,
                study_name="development-retrieval",
                trials=request.trials,
                timeout_seconds=request.timeout_seconds,
                trial_timeout_seconds=min(30, request.timeout_seconds),
                top_k=(1, min(5, request.settings[0].candidates)),
            ),
            output,
        )
        return bool(report["pareto"])
    report = run_matrix(
        matrix, output, resume=row["attempts"] > 1, retry_failed=row["attempts"] > 1
    )
    return all(item["status"] == "completed" for item in report["experiments"].values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job_id")
    args = parser.parse_args()
    try:
        success = execute(Settings.from_env(), args.job_id)
    except KeyboardInterrupt:
        parser.exit(130)
    except (ValueError, KeyError, OSError, RuntimeError):
        parser.exit(1)
    parser.exit(0 if success else 1)


if __name__ == "__main__":
    main()
