"""FastAPI routes for the single-user local research application."""

import json
import logging
from contextlib import asynccontextmanager
from time import monotonic
from typing import Literal

from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from starlette.middleware.trustedhost import TrustedHostMiddleware

from raglab.utilities.ollama import OllamaError
from raglab_app.contracts import (
    Answer,
    Catalog,
    Comparison,
    ComparisonRequest,
    Evaluation,
    Health,
    Job,
    JobRequest,
    QueryRequest,
    Registry,
    Run,
    RunDetail,
    Study,
    System,
)
from raglab_app.engine import INFERENCE_FAILURES, Busy, Engine
from raglab_app.history import History, csv_export
from raglab_app.jobs import Dispatcher, JobStore
from raglab_app.resources import mlflow_ready, observe
from raglab_app.settings import Settings

LOG = logging.getLogger("raglab.application")
if not LOG.handlers:
    LOG.addHandler(logging.StreamHandler())
    LOG.setLevel(logging.INFO)
    LOG.propagate = False
REQUESTS = Counter(
    "raglab_http_requests_total", "Handled HTTP requests", ["method", "route", "status"]
)
LATENCY = Histogram(
    "raglab_http_request_duration_seconds", "HTTP request wall time", ["route"]
)
JOBS = Gauge("raglab_jobs", "Job count by state", ["status"])
PROGRESS = Gauge("raglab_experiment_cases", "Cases in local job journals", ["status"])
MAX_BODY = 24_576


class LocalBoundary:
    """Limit request bodies before FastAPI parses them and reject cross-origin writes."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        method = scope["method"]
        if method in {"GET", "HEAD", "OPTIONS"}:
            await self.app(scope, receive, send)
            return
        headers = dict(scope["headers"])
        expected = b"http://" + headers.get(b"host", b"")
        if headers.get(b"origin", expected) != expected:
            await Response(
                '{"detail":"Cross-origin write denied"}',
                403,
                media_type="application/json",
            )(scope, receive, send)
            return
        parts = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            parts.extend(message.get("body", b""))
            if len(parts) > MAX_BODY:
                await Response(
                    '{"detail":"Request body too large"}',
                    413,
                    media_type="application/json",
                )(scope, receive, send)
                return
            if not message.get("more_body"):
                break
        delivered = False

        async def replay():
            nonlocal delivered
            if delivered:
                return await receive()
            delivered = True
            return {"type": "http.request", "body": bytes(parts), "more_body": False}

        await self.app(scope, replay, send)


class RequestMetrics:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = monotonic()
        status = 500

        async def measured(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)

        try:
            await self.app(scope, receive, measured)
        finally:
            route = getattr(scope.get("route"), "path", "unmatched")
            method = scope["method"]
            method = method if method in {"GET", "HEAD", "POST", "OPTIONS"} else "other"
            REQUESTS.labels(method, route, str(status)).inc()
            LATENCY.labels(route).observe(monotonic() - started)
            LOG.info(
                json.dumps(
                    {
                        "event": "http",
                        "route": route,
                        "method": method,
                        "status": status,
                        "ms": round((monotonic() - started) * 1000, 1),
                    }
                )
            )


def create_app(settings=None, *, engine=None, worker=None):
    settings = settings or Settings.from_env()
    engine = engine or Engine(settings)
    store = JobStore(settings)
    dispatcher = Dispatcher(settings, store, engine, execute=worker)
    history = History(settings, store)

    @asynccontextmanager
    async def lifespan(app):
        dispatcher.start()
        try:
            yield
        finally:
            dispatcher.close()

    app = FastAPI(
        title="RAGLab Workbench",
        version="0.9.0",
        lifespan=lifespan,
        description="Local experimental retrieval, development jobs, and result inspection.",
    )
    app.state.jobs = store
    app.add_middleware(LocalBoundary)
    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=["localhost", "127.0.0.1", "[::1]", "api", "testserver"],
    )

    app.add_middleware(RequestMetrics)

    def missing(exc):
        return HTTPException(404, "The requested local artifact or job is unavailable")

    @app.get("/health", response_model=Health)
    def health():
        return Health(status="ok", queue=dispatcher.alive)

    @app.get("/ready", response_model=Health)
    def ready():
        online = engine.inventory() is not None
        return Health(
            status="ok" if online and dispatcher.alive else "degraded",
            queue=dispatcher.alive,
            ollama=online,
            mlflow=mlflow_ready(settings),
        )

    @app.get("/v1/registry", response_model=Registry)
    def registry():
        return engine.registry()

    @app.get("/v1/catalog", response_model=Catalog)
    def catalog():
        return engine.catalog.describe()

    @app.post("/v1/query", response_model=Answer)
    def query(payload: QueryRequest):
        try:
            return engine.query(payload)
        except Busy as exc:
            raise HTTPException(409, str(exc)) from exc
        except (OllamaError, ValueError, OSError, RuntimeError) as exc:
            INFERENCE_FAILURES.labels("query").inc()
            raise HTTPException(
                503,
                "Local inference failed. Check readiness, model availability and selected corpus.",
            ) from exc

    @app.post("/v1/compare", response_model=Comparison)
    def compare(payload: ComparisonRequest):
        try:
            return Comparison(results=engine.compare(payload))
        except Busy as exc:
            raise HTTPException(409, str(exc)) from exc
        except (OllamaError, OSError, ValueError, RuntimeError) as exc:
            INFERENCE_FAILURES.labels("comparison").inc()
            raise HTTPException(503, "Local comparison could not start.") from exc

    @app.post("/v1/jobs", status_code=202, response_model=Job)
    def submit(payload: JobRequest):
        if payload.dataset != "challenge":
            try:
                engine.catalog.validation_path(payload.dataset)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
        try:
            return store.display(store.submit(payload))
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/v1/jobs", response_model=list[Job])
    def jobs():
        return [store.display(row) for row in store.list()]

    @app.get("/v1/jobs/{identity}", response_model=Job)
    def job(identity: str):
        try:
            return store.display(store.get(identity))
        except (KeyError, ValueError) as exc:
            raise missing(exc) from exc

    @app.post("/v1/jobs/{identity}/cancel", response_model=Job)
    @app.post("/v1/jobs/{identity}/resume", response_model=Job)
    def transition(identity: str, request: Request):
        try:
            store.get(identity)
        except (KeyError, ValueError) as exc:
            raise missing(exc) from exc
        try:
            operation = (
                store.cancel if request.url.path.endswith("/cancel") else store.resume
            )
            return store.display(operation(identity))
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/v1/runs", response_model=list[Run])
    def runs():
        return history.list()

    @app.get("/v1/runs/{identity}", response_model=RunDetail)
    def run(identity: str):
        try:
            return history.detail(identity)
        except (KeyError, ValueError, OSError) as exc:
            raise missing(exc) from exc

    @app.get("/v1/runs/{identity}/evaluation", response_model=Evaluation)
    def evaluation(identity: str, dataset: str | None = None):
        try:
            return history.evaluation(identity, dataset)
        except (KeyError, OSError, ValueError) as exc:
            raise missing(exc) from exc

    @app.get("/v1/runs/{identity}/export")
    def export(
        identity: str,
        format: Literal["csv", "json"] = "csv",
        dataset: str | None = None,
    ):
        value = evaluation(identity, dataset)
        return Response(
            csv_export(value) if format == "csv" else value.model_dump_json(),
            media_type="text/csv" if format == "csv" else "application/json",
            headers={
                "Content-Disposition": f'attachment; filename="raglab-evaluation.{format}"'
            },
        )

    @app.get("/v1/studies", response_model=list[Study])
    def studies():
        return history.studies()

    @app.get("/v1/studies/{identity}", response_model=Study)
    def study(identity: str):
        try:
            return history.study(identity)
        except (KeyError, OSError, ValueError) as exc:
            raise missing(exc) from exc

    @app.get("/v1/system", response_model=System)
    def system():
        return observe(settings, engine, store.counts())

    @app.get("/metrics")
    def metrics():
        counts = store.counts()
        for status in (
            "queued",
            "running",
            "completed",
            "failed",
            "cancelled",
            "interrupted",
        ):
            JOBS.labels(status).set(counts.get(status, 0))
        case_counts = [store.progress(row) for row in store.list()]
        PROGRESS.labels("complete").set(sum(row[0] for row in case_counts))
        PROGRESS.labels("failed").set(sum(row[1] for row in case_counts))
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app
