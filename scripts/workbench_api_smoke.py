"""Live localhost check for the bounded Task 009 API workflows."""

import json
from time import monotonic, sleep

import httpx


def wait(client, job, targets):
    deadline = monotonic() + 130
    while monotonic() < deadline:
        response = client.get(f"/v1/jobs/{job}")
        response.raise_for_status()
        item = response.json()
        if item["status"] in targets:
            return item
        sleep(0.4)
    raise TimeoutError(job)


def main():
    with httpx.Client(
        base_url="http://127.0.0.1:8000", timeout=90, trust_env=False
    ) as client:
        ready = client.get("/ready").json()
        assert ready["ollama"]
        models = client.get("/v1/registry").json()
        assert len(models["architectures"]) == 15 and len(models["embeddings"]) == 6
        catalog = client.get("/v1/catalog").json()
        assert any(row["id"] == "geoai" for row in catalog["corpora"])
        assert client.get("/v1/system").json()["ollama"]
        history = client.get("/v1/runs").json()
        assert history and {row["kind"] for row in history} <= {
            "development",
            "validation",
        }
        export = client.get(
            f"/v1/runs/{history[0]['id']}/export", params={"format": "csv"}
        )
        assert export.is_success and "case_id" in export.text
        assert client.get("/v1/studies").json()
        assert client.get("/metrics").is_success
        assert client.post("/v1/jobs", json={"dataset": "held-out"}).status_code == 422

        response = client.post(
            "/v1/jobs",
            json={
                "case_limit": 1,
                "max_llm_calls": 3,
                "timeout_seconds": 55,
                "settings": [{"architecture": "sparse"}],
            },
        )
        response.raise_for_status()
        job = response.json()["id"]
        cancel = client.post(f"/v1/jobs/{job}/cancel")
        cancel.raise_for_status()
        wait(client, job, {"cancelled"})
        client.post(f"/v1/jobs/{job}/resume").raise_for_status()
        outcome = wait(client, job, {"completed", "failed"})
        assert outcome["status"] == "completed", outcome
        assert outcome["completed_cases"] == 1
        result = client.get(f"/v1/runs/{job}/evaluation")
        result.raise_for_status()
        assert result.json()["cases"]
        optimization = client.post(
            "/v1/jobs",
            json={
                "kind": "optimization",
                "settings": [{"architecture": "sparse"}],
                "case_limit": 1,
                "trials": 1,
                "timeout_seconds": 50,
            },
        )
        optimization.raise_for_status()
        study = optimization.json()["id"]
        outcome = wait(client, study, {"completed", "failed"})
        assert outcome["status"] == "completed", outcome
        trial = client.get(f"/v1/studies/{study}")
        trial.raise_for_status()
        assert len(trial.json()["trials"]) == 1
        print(
            json.dumps(
                {
                    "readiness": ready,
                    "benchmark": job,
                    "cancel_resume": "passed",
                    "optimization": study,
                    "held_out_rejected": True,
                }
            )
        )


if __name__ == "__main__":
    main()
