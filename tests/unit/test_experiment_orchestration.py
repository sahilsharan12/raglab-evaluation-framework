import json
from pathlib import Path

import httpx
import pytest

from raglab.config import RagLabConfig
from raglab.datasets.acquisition import json_bytes
from raglab.experiments import comparison, optimization
from raglab.experiments.checkpoints import CaseJournal
from raglab.experiments.comparison import Experiment, Matrix
from raglab.experiments.optimization import StudyConfig, suggest
from raglab.experiments.tracking import log_comparison
from raglab.utilities.ollama import OllamaClient


@pytest.fixture
def server(monkeypatch):
    calls = []
    failed = set()

    def handler(request):
        path = request.url.path
        if path == "/api/tags":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {"name": "qwen3.5:9b", "digest": "qwen"},
                        {"name": "nomic-embed-text:latest", "digest": "nomic"},
                    ]
                },
            )
        if path == "/api/show":
            return httpx.Response(200, json={"model_info": {}, "details": {}})
        if path == "/api/generate":
            question = json.loads(json.loads(request.content)["prompt"])["question"]
            calls.append(question)
            if question in failed:
                return httpx.Response(500)
            return httpx.Response(
                200,
                json={
                    "response": json.dumps(
                        {"answer": "Grounded fixture answer", "citations": ["[1]"]}
                    ),
                    "done": True,
                },
            )
        pytest.fail(f"Unexpected endpoint: {path}")

    monkeypatch.setattr(
        comparison,
        "OllamaClient",
        lambda config: OllamaClient(config, transport=httpx.MockTransport(handler)),
    )
    return calls, failed


def _matrix(**kwargs):
    return Matrix(
        experiments=[
            Experiment(
                id="sparse",
                architecture="sparse",
                cases=["challenge-fact", "challenge-numerical"],
            ),
        ],
        **kwargs,
    )


def test_resumes_completed_case_and_enforces_inference_budget(tmp_path, server):
    calls, _ = server
    matrix = _matrix(max_run_llm_calls=1)
    first = comparison.run_matrix(matrix, tmp_path)
    assert first["invocation_llm_calls"] == 1
    assert first["experiments"]["sparse"]["status"] == "budget_exhausted"
    assert first["experiments"]["sparse"]["datasets"]["challenge"]["count"] == 1
    with pytest.raises(ValueError, match="use --resume"):
        comparison.run_matrix(matrix, tmp_path)
    second = comparison.run_matrix(matrix, tmp_path, resume=True)
    assert second["invocation_llm_calls"] == 1
    assert second["experiments"]["sparse"]["datasets"]["challenge"]["count"] == 2
    assert len(calls) == len(set(calls)) == 2
    assert (tmp_path / "summary.csv").is_file()
    altered = matrix.model_copy(
        update={
            "experiments": [
                matrix.experiments[0].model_copy(update={"top_k": 1}),
            ]
        }
    )
    with pytest.raises(ValueError, match="Incompatible resume"):
        comparison.run_matrix(altered, tmp_path, resume=True)
    assert len(calls) == 2


def test_failed_retry_preserves_successful_cases(tmp_path, server):
    calls, failed = server
    failed.add("At what time does the Alden field station open?")
    initial = comparison.run_matrix(_matrix(), tmp_path)
    assert initial["experiments"]["sparse"]["failed_cases"] == 1
    assert len(calls) == 2
    failure = json.loads((tmp_path / "sparse.failures.json").read_text())[0]
    assert failure["case_id"] == "challenge-fact" and failure["attempt"] == 1
    comparison.run_matrix(_matrix(), tmp_path, resume=True)
    assert len(calls) == 2
    failed.clear()
    result = comparison.run_matrix(_matrix(), tmp_path, resume=True, retry_failed=True)
    assert result["experiments"]["sparse"]["status"] == "completed"
    assert calls.count("At what time does the Alden field station open?") == 2
    assert len(calls) == 3


def test_atomic_journal_ignores_partial_temporaries_and_validates_identity(tmp_path):
    journal = CaseJournal(tmp_path, {"corpus": "abc"}, resume=False)
    (tmp_path / "interrupted-temp").write_text("{", encoding="utf-8")
    assert journal.load("geoai", "one") is None
    journal.save("geoai", "one", "complete", {"answer": "a"})
    assert CaseJournal(tmp_path, {"corpus": "abc"}, resume=True).load("geoai", "one")[
        "payload"
    ] == {"answer": "a"}
    with pytest.raises(ValueError, match="Incompatible"):
        CaseJournal(tmp_path, {"corpus": "changed"}, resume=True)


def test_held_out_gates_before_label_access(tmp_path):
    held = tmp_path / "private/held-out"
    matrix = _matrix(challenge=None, prepared_held_out=[held])
    with pytest.raises(ValueError, match="explicit authorization"):
        comparison.run_matrix(matrix, tmp_path / "output")
    with pytest.raises(ValueError, match="Optimization only accepts"):
        StudyConfig(matrix=matrix, study_name="private")


def test_conditional_optuna_parameters():
    optuna = pytest.importorskip("optuna")
    matrix = _matrix()
    config = StudyConfig(
        matrix=matrix,
        study_name="conditional",
        relevance_thresholds={"hybrid": (0, 0.02)},
    )
    for arch in ("sparse", "hybrid", "hybrid-rerank"):
        trial = optuna.create_study().ask()
        result = suggest(
            trial, config, Experiment(id=arch, architecture=arch), RagLabConfig()
        )
        assert ("dense_weight" in trial.params) == (arch != "sparse")
        assert ("reranker_candidates" in trial.params) == (arch == "hybrid-rerank")
        assert ("relevance_threshold" in trial.params) == (arch == "hybrid")
        assert result.dense.chunking.overlap < result.dense.chunking.size
        assert result.pipeline.candidates >= result.dense.top_k


def test_optuna_sqlite_resumes_and_records_failed_trials(tmp_path, monkeypatch):
    pytest.importorskip("optuna")
    monkeypatch.setattr(optimization.OllamaClient, "installed_models", lambda _: {})
    monkeypatch.setattr(optimization, "_resolved", lambda base, *_: (base, {}, "fixed"))
    calls = 0

    def measure(*args):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise ValueError("fixture failure")
        return [{"evidence_group_recall": 0.5, "mrr": 1.0, "latency_ms": 3.0}]

    monkeypatch.setattr(optimization, "_measure", measure)
    config = StudyConfig(matrix=_matrix(), study_name="resume", trials=2)
    first = optimization.optimize(config, tmp_path)
    assert [item["state"] for item in first["trials"]] == ["FAIL", "COMPLETE"]
    assert "fixture failure" in first["trials"][0]["details"]["error"]
    final = optimization.optimize(config.model_copy(update={"trials": 3}), tmp_path)
    assert len(final["trials"]) == calls == 3
    assert (tmp_path / "best-trial-1.yaml").is_file()


def test_actual_local_mlflow_parent_child_and_nullable_metrics(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
    mlflow = pytest.importorskip("mlflow")
    output = tmp_path / "run"
    output.mkdir()
    info = {
        "status": "completed",
        "configuration_fingerprint": "configuration",
        "datasets": {
            "geoai": {
                "count": 1,
                "deterministic": {
                    "mrr": {"mean": 0.5, "n": 1},
                    "numerical": {"mean": None, "n": 0},
                },
            }
        },
    }
    (output / "manifest.json").write_bytes(json_bytes({"experiments": {"dense": info}}))
    (output / "dense.jsonl").write_text('{"prediction":"local"}\n', encoding="utf-8")
    result = log_comparison(output, tmp_path / "tracking")
    client = mlflow.MlflowClient(tracking_uri=f"sqlite:///{result['sqlite']}")
    run = client.get_run(result["child_run_ids"]["dense"])
    assert run.data.tags["mlflow.parentRunId"] == result["parent_run_id"]
    assert run.data.metrics["geoai.deterministic.mrr.mean"] == 0.5
    assert "geoai.deterministic.numerical.mean" not in run.data.metrics
    assert run.info.artifact_uri.startswith("file:")
    assert "dense.jsonl" in {
        artifact.path for artifact in client.list_artifacts(run.info.run_id)
    }


def test_dvc_fixture_pipeline_reproduces_canonical_metrics(tmp_path):
    import runpy

    stages = runpy.run_path(str(Path("scripts/task008_dvc.py")))
    for stage in ("corpus", "dataset", "index", "evaluation"):
        stages[stage](tmp_path)
    evaluation = tmp_path / "evaluation.json"
    first = evaluation.read_bytes()
    for stage in ("corpus", "dataset", "index", "evaluation"):
        stages[stage](tmp_path)
    assert first == evaluation.read_bytes()
    observed = json.loads(first)
    assert len(observed["cases"]) == 7 and observed["llm_calls"] == 0


def test_freeze_requires_current_complete_validation(tmp_path):
    from raglab.experiments.checkpoints import implementation_fingerprint
    from raglab.experiments.comparison import freeze_manifest

    manifest = tmp_path / "validation.json"
    frozen = tmp_path / "frozen.json"
    data = {
        "implementation_fingerprint": implementation_fingerprint(),
        "datasets": {"geoai": {"split": "validation", "cases": 2}},
        "experiments": {
            "selected": {
                "status": "completed",
                "configuration_fingerprint": "pinned",
                "datasets": {"geoai": {"count": 1}},
            }
        },
    }
    manifest.write_bytes(json_bytes(data))
    with pytest.raises(ValueError, match="no complete validation"):
        freeze_manifest(manifest, frozen, ["selected"])
    data["experiments"]["selected"]["datasets"]["geoai"]["count"] = 2
    manifest.write_bytes(json_bytes(data))
    freeze_manifest(manifest, frozen, ["selected"])
    assert json.loads(frozen.read_bytes())["configurations"] == {"selected": "pinned"}
    with pytest.raises(ValueError, match="new file"):
        freeze_manifest(manifest, frozen, ["selected"])
