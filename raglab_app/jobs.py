"""Single local dispatcher with durable job state and cooperative interruption."""

import fcntl
import json
import os
import signal
import sqlite3
import subprocess
import sys
from contextlib import closing
from datetime import UTC, datetime
from threading import Event, Thread
from time import monotonic
from uuid import UUID, uuid4

from raglab_app.contracts import Job, JobRequest
from raglab_app.settings import Settings, local_path

ACTIVE = ("queued", "running")
RESUMABLE = ("failed", "cancelled", "interrupted")


def timestamp():
    return datetime.now(UTC).isoformat(timespec="seconds")


class JobStore:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.settings.state.mkdir(parents=True, exist_ok=True)
        self.database = local_path(settings.state, "jobs.db")
        with closing(self.connect()) as db, db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""
                CREATE TABLE IF NOT EXISTS jobs(
                    id TEXT PRIMARY KEY, payload TEXT NOT NULL, status TEXT NOT NULL,
                    created TEXT NOT NULL, updated TEXT NOT NULL, cancel INTEGER NOT NULL DEFAULT 0,
                    attempts INTEGER NOT NULL DEFAULT 0, error TEXT
                )
            """)

    def connect(self):
        db = sqlite3.connect(self.database, timeout=3)
        db.row_factory = sqlite3.Row
        return db

    def directory(self, job_id: str):
        if str(UUID(job_id)) != job_id:
            raise ValueError("Invalid job ID")
        return local_path(self.settings.state, f"results/{job_id}")

    def get(self, job_id):
        self.directory(job_id)
        with closing(self.connect()) as db:
            row = db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        if row is None:
            raise KeyError(job_id)
        return dict(row)

    def list(self):
        with closing(self.connect()) as db:
            return [
                dict(row)
                for row in db.execute(
                    "SELECT * FROM jobs ORDER BY created DESC, rowid DESC LIMIT 100"
                )
            ]

    def counts(self):
        with closing(self.connect()) as db:
            return {
                row["status"]: row["n"]
                for row in db.execute(
                    "SELECT status,count(*) AS n FROM jobs GROUP BY status"
                )
            }

    def _capacity(self, db):
        count = db.execute(
            "SELECT count(*) FROM jobs WHERE status IN ('queued','running')"
        ).fetchone()[0]
        if count >= self.settings.queue_limit:
            raise ValueError("The local job queue is full")

    def submit(self, request):
        identity = str(uuid4())
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            self._capacity(db)
            stamp = timestamp()
            db.execute(
                "INSERT INTO jobs(id,payload,status,created,updated) VALUES(?,?,'queued',?,?)",
                (identity, request.model_dump_json(), stamp, stamp),
            )
        return self.get(identity)

    def resume(self, identity):
        self.directory(identity)
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            self._capacity(db)
            row = db.execute(
                "SELECT status FROM jobs WHERE id=?", (identity,)
            ).fetchone()
            if row is None:
                raise KeyError(identity)
            if row["status"] not in RESUMABLE:
                raise ValueError(
                    "Only failed, cancelled, or interrupted jobs can resume"
                )
            db.execute(
                "UPDATE jobs SET status='queued',cancel=0,error=NULL,updated=? WHERE id=?",
                (timestamp(), identity),
            )
        return self.get(identity)

    def cancel(self, identity):
        self.directory(identity)
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT status FROM jobs WHERE id=?", (identity,)
            ).fetchone()
            if row is None:
                raise KeyError(identity)
            if row["status"] not in ACTIVE:
                raise ValueError("Only queued or running jobs can be cancelled")
            status = "cancelled" if row["status"] == "queued" else "running"
            db.execute(
                "UPDATE jobs SET status=?, cancel=1, updated=? WHERE id=?",
                (status, timestamp(), identity),
            )
        return self.get(identity)

    def claim(self):
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT id FROM jobs WHERE status='queued' ORDER BY created, rowid LIMIT 1"
            ).fetchone()
            if row is None:
                return None
            identity = row["id"]
            db.execute(
                "UPDATE jobs SET status='running', attempts=attempts+1, updated=? WHERE id=?",
                (timestamp(), identity),
            )
        return self.get(identity)

    def finish(self, identity, status, error=None):
        with closing(self.connect()) as db, db:
            db.execute(
                "UPDATE jobs SET status=CASE WHEN cancel=1 THEN 'cancelled' ELSE ? END, error=?, updated=? WHERE id=? AND status='running'",
                (status, error, timestamp(), identity),
            )

    def recover(self):
        with closing(self.connect()) as db, db:
            db.execute(
                "UPDATE jobs SET status=CASE WHEN cancel=1 THEN 'cancelled' ELSE 'interrupted' END, updated=? WHERE status='running'",
                (timestamp(),),
            )

    def progress(self, row):
        output = self.directory(row["id"])
        request = JobRequest.model_validate_json(row["payload"])
        if request.kind == "optimization":
            database = output / "study.db"
            if database.is_file() and not database.is_symlink():
                try:
                    with closing(
                        sqlite3.connect(
                            database.as_uri() + "?mode=ro", uri=True, timeout=0.1
                        )
                    ) as db:
                        states = dict(
                            db.execute(
                                "SELECT state, count(*) FROM trials GROUP BY state"
                            )
                        )
                    return (
                        states.get("COMPLETE", 0),
                        states.get("FAIL", 0),
                        request.trials,
                    )
                except sqlite3.Error:
                    pass
            return 0, 0, request.trials
        successes = failures = 0
        for file in (output / "checkpoints").glob("*/*.json"):
            if file.name == "compatibility.json" or file.is_symlink():
                continue
            try:
                state = json.loads(file.read_bytes()).get("status")
                successes += state == "complete"
                failures += state == "failed"
            except (OSError, ValueError):
                continue
        planned = len(request.settings) * request.case_limit
        manifest = output / "manifest.json"
        if manifest.is_file() and not manifest.is_symlink():
            try:
                experiments = json.loads(manifest.read_bytes())["experiments"]
                planned = sum(
                    int(item["selected_cases"]) for item in experiments.values()
                )
            except (OSError, ValueError, KeyError, TypeError):
                pass
        return successes, failures, planned

    def display(self, row):
        request = JobRequest.model_validate_json(row["payload"])
        complete, failed, planned = self.progress(row)
        return Job(
            id=row["id"],
            status=row["status"],
            kind=request.kind,
            dataset=request.dataset,
            created=row["created"],
            updated=row["updated"],
            error=row["error"],
            completed_cases=complete,
            failed_cases=failed,
            planned_cases=planned,
            resumable=row["status"] in RESUMABLE,
        )


class Dispatcher:
    def __init__(self, settings, store, engine, execute=None):
        self.settings, self.store, self.engine = settings, store, engine
        self.execute = execute or self._execute
        self.stop = Event()
        self.thread = None
        self.lock = None

    @property
    def alive(self):
        return self.thread is not None and self.thread.is_alive()

    def start(self):
        self.lock = local_path(self.settings.state, "dispatcher.lock").open("a")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.lock.close()
            raise RuntimeError(
                "Only one dispatcher may use this local job database"
            ) from None
        self.store.recover()
        self.stop.clear()
        self.thread = Thread(target=self._loop, name="raglab-jobs", daemon=True)
        self.thread.start()

    def close(self):
        self.stop.set()
        if self.thread:
            self.thread.join(timeout=8)
        if self.lock and not self.alive:
            self.lock.close()

    def _loop(self):
        while not self.stop.is_set():
            if not self.engine.slot.acquire(timeout=0.2):
                continue
            row = None
            try:
                row = self.store.claim()
                if row:
                    status, error = self.execute(row)
                    if status == "failed":
                        from raglab_app.engine import INFERENCE_FAILURES

                        INFERENCE_FAILURES.labels("job").inc()
                    self.store.finish(row["id"], status, error)
            except (OSError, sqlite3.Error, ValueError, RuntimeError):
                if row:
                    self.store.finish(
                        row["id"], "failed", "The local worker could not complete."
                    )
            finally:
                self.engine.slot.release()
            if row is None:
                self.stop.wait(0.2)

    def _execute(self, row):
        request = JobRequest.model_validate_json(row["payload"])
        environment = dict(os.environ) | {
            "RAGLAB_ROOT": str(self.settings.root),
            "RAGLAB_APP_STATE": str(self.settings.state),
            "RAGLAB_APP_CACHE": str(self.settings.cache),
            "RAGLAB_OLLAMA_URL": self.settings.ollama,
            "RAGLAB_MLFLOW_URL": self.settings.mlflow,
            "PYTHONPATH": str(self.settings.root),
        }
        process = subprocess.Popen(
            [sys.executable, "-m", "raglab_app.worker", row["id"]],
            cwd=self.settings.root,
            env=environment,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        deadline = monotonic() + request.timeout_seconds + 8
        while process.poll() is None:
            cancelled = self.store.get(row["id"])["cancel"]
            if self.stop.is_set() or cancelled or monotonic() >= deadline:
                process.send_signal(signal.SIGINT)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.terminate()
                    try:
                        process.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                if cancelled:
                    return "cancelled", None
                if self.stop.is_set():
                    return "interrupted", "Application stopped during the run."
                return "failed", "The worker reached its execution deadline."
            self.stop.wait(0.15)
        if process.returncode == 0:
            return "completed", None
        return (
            "failed",
            "The run did not finish. Check model availability, budgets, or checkpoint compatibility.",
        )
