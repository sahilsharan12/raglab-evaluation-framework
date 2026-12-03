import asyncio
import json
from contextlib import contextmanager
from pathlib import Path
from shutil import copytree
from threading import Event
from time import monotonic, sleep

import httpx
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("prometheus_client")


from raglab_app import api
from raglab_app.contracts import (
    Answer,
    Evidence,
    Provenance,
    Registry,
    RegistryItem,
    Result,
    System,
)
from raglab_app.engine import Engine
from raglab_app.jobs import JobStore
from raglab_app.settings import Settings, local_path


@pytest.fixture(autouse=True)
def mocked_endpoint_dispatch(monkeypatch):
    # The test transport uses synchronous local doubles. Worker concurrency is
    # exercised separately by the real dispatcher thread and live API smoke.
    async def inline(function, /, *args, **kwargs):
        return function(*args, **kwargs)

    monkeypatch.setattr("fastapi.routing.run_in_threadpool", inline)


@contextmanager
def client_for(app):
    with asyncio.Runner() as runner:
        lifespan = app.router.lifespan_context(app)
        runner.run(lifespan.__aenter__())
        client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        )

        class Client:
            def get(self, path, **kwargs):
                return runner.run(client.get(path, **kwargs))

            def post(self, path, **kwargs):
                return runner.run(client.post(path, **kwargs))

        try:
            yield Client()
        finally:
            runner.run(client.aclose())
            runner.run(lifespan.__aexit__(None, None, None))


class MockEngine(Engine):
    def inventory(self):
        return {"qwen3.5:9b": {"digest": "fixture"}}

    def registry(self):
        return Registry(
            architectures=[RegistryItem(id="dense", label="Dense RAG", available=True)],
            embeddings=[RegistryItem(id="nomic", label="Nomic", available=True)],
            generators=[RegistryItem(id="qwen", label="Qwen", available=True)],
            chunking=["fixed"],
        )

    def query(self, request):
        return Answer(
            architecture=request.settings.architecture,
            answer="10 metres",
            evidence=[
                Evidence(
                    id="known:0:9",
                    document_id="known",
                    rank=1,
                    score=0.8,
                    text="10 metres",
                    cited=True,
                    provenance=Provenance(title="Sentinel-2", start=0, end=9),
                )
            ],
            timings={"total_ms": 1.0},
            execution={"llm_calls": 1},
            models={},
            fingerprint="fixture",
        )

    def compare(self, request):
        return [
            Result(
                architecture=name,
                result=self.query(
                    request.model_copy(
                        update={
                            "settings": request.settings.model_copy(
                                update={"architecture": name}
                            )
                        }
                    )
                ),
            )
            for name in request.architectures
        ]


def fixture_settings(tmp_path):
    for sub in ("data", "runs", "tests/fixtures"):
        (tmp_path / sub).mkdir(parents=True, exist_ok=True)
    (tmp_path / "tests/fixtures/task007_challenge.json").write_text('[{"id":"one"}]')
    return Settings(tmp_path, tmp_path / "state", tmp_path / "cache")


def create_artifacts(root):
    run = root / "runs/task008-smoke"
    run.mkdir()
    (run / "manifest.json").write_text(
        json.dumps(
            {
                "datasets": {"challenge": {"split": "development"}},
                "experiments": {
                    "dense": {
                        "status": "completed",
                        "configuration_fingerprint": "printed",
                        "datasets": {
                            "challenge": {
                                "count": 1,
                                "deterministic": {"mrr": {"mean": 1, "n": 1}},
                            }
                        },
                    }
                },
            }
        )
    )
    (run / "dense.jsonl").write_text(
        json.dumps(
            {
                "dataset": "challenge",
                "review_status": "development_fixture",
                "record": {
                    "case_id": "one",
                    "question": "=odd",
                    "reference_answer": "10",
                    "answer": {"text": "10"},
                },
                "scores": {"deterministic": {"reciprocal_rank": 1}},
            }
        )
        + "\n"
    )
    (run / "mlflow-runs.json").write_text(
        '{"parent_run_id":"parent","child_run_ids":{"dense":"child"}}'
    )
    study = root / "runs/task008-optuna"
    study.mkdir()
    (study / "trials.json").write_text(
        '{"study":"fixture","objectives":["mrr"],"trials":[{"number":0,"state":"COMPLETE","values":[1]}],"pareto":[]}'
    )
    return run


def wait_job(client, identity, expected):
    deadline = monotonic() + 3
    while monotonic() < deadline:
        row = client.get(f"/v1/jobs/{identity}").json()
        if row["status"] == expected:
            return row
        sleep(0.03)
    pytest.fail(f"Job did not reach {expected}: {row}")


def test_api_registries_query_evidence_exports_and_monitoring(tmp_path, monkeypatch):
    settings = fixture_settings(tmp_path)
    create_artifacts(tmp_path)
    monkeypatch.setattr(api, "mlflow_ready", lambda _: False)
    monkeypatch.setattr(
        api,
        "observe",
        lambda *_: System(
            cpu_percent=10,
            memory_used_bytes=100,
            memory_total_bytes=500,
            disk_free_bytes=700,
            disk_total_bytes=900,
            cache_bytes=None,
            gpu=None,
            ollama=True,
            mlflow=False,
            jobs={},
        ),
    )
    with client_for(api.create_app(settings, engine=MockEngine(settings))) as client:
        assert client.get("/health").json()["queue"]
        assert client.get("/ready").json()["ollama"]
        assert client.get("/openapi.json").json()["paths"]["/v1/query"]
        assert client.get("/v1/registry").json()["generators"][0]["revision"] is None
        assert (
            client.get("/v1/catalog").json()["datasets"][0]["counts"]["development"]
            == 1
        )
        answer = client.post("/v1/query", json={"question": "What resolution?"}).json()
        assert answer["answer"] == "10 metres" and answer["evidence"][0]["cited"]
        compare = client.post(
            "/v1/compare",
            json={"question": "Shared question", "architectures": ["dense", "sparse"]},
        )
        assert [item["architecture"] for item in compare.json()["results"]] == [
            "dense",
            "sparse",
        ]
        assert (
            client.get("/v1/runs/task008-smoke").json()["mlflow_children"]["dense"]
            == "child"
        )
        result = client.get("/v1/runs/task008-smoke/evaluation").json()
        assert result["aggregates"][0]["mean"] == 1
        assert "'=odd" in client.get("/v1/runs/task008-smoke/export").text
        assert (
            client.get("/v1/runs/task008-smoke/export?format=json").json()["cases"][0][
                "case_id"
            ]
            == "one"
        )
        assert len(client.get("/v1/studies").json()[0]["trials"]) == 1
        assert client.get("/v1/system").json()["gpu"] is None
        assert "raglab_http_requests_total" in client.get("/metrics").text


def test_invalid_requests_and_held_out_run_are_denied(tmp_path):
    settings = fixture_settings(tmp_path)
    run = create_artifacts(tmp_path)
    (run / "manifest.json").write_text('{"held_out":true}')
    # Malformed predictions must remain unread.
    (run / "dense.jsonl").write_text("forbidden")
    with client_for(api.create_app(settings, engine=MockEngine(settings))) as client:
        assert (
            client.post(
                "/v1/query", json={"question": "a", "corpus": "../private"}
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/v1/query", json={"question": "q", "settings": {"cache_dir": "/tmp"}}
            ).status_code
            == 422
        )
        assert client.post("/v1/jobs", json={"dataset": "held-out"}).status_code == 422
        assert (
            client.post(
                "/v1/query",
                json={"question": "a"},
                headers={"origin": "https://outside.invalid"},
            ).status_code
            == 403
        )
        assert client.post("/v1/query", content=b"x" * 30_000).status_code == 413
        assert (
            client.get("/health", headers={"host": "evil.invalid"}).status_code == 400
        )
        assert client.get("/v1/runs/task008-smoke/evaluation").status_code == 404
        assert client.get("/v1/runs/task008-smoke/export").status_code == 404
        assert all(
            run["id"] != "task008-smoke" for run in client.get("/v1/runs").json()
        )
        assert client.get("/v1/jobs/unknown").status_code == 404
    target = tmp_path / "data/escape"
    (tmp_path / "data").mkdir(exist_ok=True)
    target.symlink_to(Path("/etc/passwd"))
    with pytest.raises(ValueError, match="outside"):
        local_path(tmp_path / "data", "escape")


def test_background_cancel_resume_and_progress(tmp_path):
    settings = fixture_settings(tmp_path)
    entered = Event()
    proceed = Event()
    execution = []

    def worker(row):
        execution.append(row["attempts"])
        entered.set()
        assert proceed.wait(3)
        return "completed", None

    with client_for(
        api.create_app(settings, engine=MockEngine(settings), worker=worker)
    ) as client:
        response = client.post("/v1/jobs", json={})
        assert response.status_code == 202
        identity = response.json()["id"]
        assert entered.wait(3)
        assert wait_job(client, identity, "running")["planned_cases"] == 2
        assert client.post(f"/v1/jobs/{identity}/cancel").status_code == 200
        proceed.set()
        assert wait_job(client, identity, "cancelled")["resumable"]
        assert client.post(f"/v1/jobs/{identity}/resume").status_code == 200
        assert wait_job(client, identity, "completed")["status"] == "completed"
        assert execution == [1, 2]
        assert client.post(f"/v1/jobs/{identity}/resume").status_code == 409


def test_persisted_claim_is_interrupted_on_worker_restart(tmp_path):
    settings = fixture_settings(tmp_path)
    dba = JobStore(settings)
    from raglab_app.contracts import JobRequest

    row = dba.submit(JobRequest())
    assert dba.claim()["status"] == "running"
    dbb = JobStore(settings)
    dbb.recover()
    assert dbb.get(row["id"])["status"] == "interrupted"
    assert dbb.resume(row["id"])["status"] == "queued"


def test_new_job_artifacts_appear_in_history(tmp_path):
    from raglab_app.contracts import JobRequest

    settings = fixture_settings(tmp_path)
    run = create_artifacts(tmp_path)
    store = JobStore(settings)
    job = store.submit(JobRequest())["id"]
    study = store.submit(JobRequest(kind="optimization"))["id"]
    copytree(run, store.directory(job))
    copytree(tmp_path / "runs/task008-optuna", store.directory(study))
    with client_for(api.create_app(settings, engine=MockEngine(settings))) as client:
        assert job in {row["id"] for row in client.get("/v1/runs").json()}
        assert (
            client.get(f"/v1/runs/{job}/evaluation").json()["cases"][0]["case_id"]
            == "one"
        )
        assert study in {row["id"] for row in client.get("/v1/studies").json()}
        assert client.get(f"/v1/studies/{study}").json()["trials"]


def test_allowlisted_validation_matrix_loads_without_exposing_held_out(tmp_path):
    settings = fixture_settings(tmp_path)
    source = create_artifacts(tmp_path)
    validation = tmp_path / "runs/task010/architecture"
    copytree(source, validation)
    manifest = validation / "manifest.json"
    payload = json.loads(manifest.read_bytes())
    payload["datasets"]["challenge"]["split"] = "validation"
    manifest.write_text(json.dumps(payload))
    retrieval = tmp_path / "runs/task010/embedding"
    retrieval.mkdir()
    (retrieval / "manifest.json").write_text(json.dumps(payload))
    with client_for(api.create_app(settings, engine=MockEngine(settings))) as client:
        runs = {run["id"]: run for run in client.get("/v1/runs").json()}
        assert runs["task010-architecture"]["kind"] == "validation"
        assert client.get("/v1/runs/task010-architecture/evaluation").json()["cases"]
        export = client.get("/v1/runs/task010-embedding/export")
        assert export.is_success
        assert "experiment,dataset,section,metric,mean,n" in export.text
        assert "dense,challenge,deterministic,mrr,1,1" in export.text
        payload["datasets"]["challenge"]["split"] = "held-out"
        manifest.write_text(json.dumps(payload))
        assert client.get("/v1/runs/task010-architecture/evaluation").status_code == 404


def test_held_out_summary_never_reads_case_artifacts(tmp_path):
    settings = fixture_settings(tmp_path)
    source = create_artifacts(tmp_path)
    target = tmp_path / "runs/task010b/held-out-summary"
    target.parent.mkdir()
    copytree(source, target)
    manifest = target / "manifest.json"
    payload = json.loads(manifest.read_bytes())
    payload["held_out"] = True
    payload["datasets"]["challenge"]["split"] = "held-out"
    manifest.write_text(json.dumps(payload))
    (target / "dense.jsonl").write_text("sentinel private text")
    (target / "dense.failures.json").write_text("sentinel private text")
    with client_for(api.create_app(settings, engine=MockEngine(settings))) as client:
        url = "/v1/runs/task010b-held-out-summary"
        assert client.get(url).json()["predictions_available"] is False
        result = client.get(url + "/evaluation").json()
        assert result["run"]["kind"] == "held-out"
        assert result["aggregates"]
        assert result["cases"] == []
        assert "sentinel private text" not in client.get(url + "/export").text
