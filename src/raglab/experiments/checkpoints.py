"""Atomic case journals and compatibility guards for local experiments."""

import fcntl
import json
from contextlib import contextmanager
from pathlib import Path

from raglab.datasets.acquisition import atomic_write, checksum, json_bytes
from raglab.utilities.artifacts import fingerprint


def implementation_fingerprint() -> str:
    package = Path(__file__).resolve().parents[1]
    return fingerprint(
        [
            (path.relative_to(package).as_posix(), checksum(path))
            for path in sorted(package.rglob("*.py"))
        ]
    )


@contextmanager
def output_lock(directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"An experiment already owns {directory}") from exc
        yield


class CaseJournal:
    def __init__(self, directory: Path, compatibility: dict, *, resume: bool):
        self.directory = directory
        self.identity = fingerprint(compatibility)
        manifest = directory / "compatibility.json"
        if manifest.exists():
            saved = json.loads(manifest.read_bytes())
            if saved != {"fingerprint": self.identity, "inputs": compatibility}:
                raise ValueError(f"Incompatible resume for {directory.name}")
            if not resume:
                raise ValueError(
                    f"Existing checkpoints for {directory.name}; use --resume"
                )
        else:
            atomic_write(
                manifest,
                json_bytes({"fingerprint": self.identity, "inputs": compatibility}),
            )

    def _path(self, dataset: str, case_id: str) -> Path:
        return self.directory / f"{fingerprint([dataset, case_id])}.json"

    def load(self, dataset: str, case_id: str) -> dict | None:
        path = self._path(dataset, case_id)
        if not path.exists():
            return None
        row = json.loads(path.read_bytes())
        if (row.get("dataset"), row.get("case_id"), row.get("fingerprint")) != (
            dataset,
            case_id,
            self.identity,
        ) or row.get("status") not in {"complete", "failed"}:
            raise ValueError(f"Invalid checkpoint for {dataset}/{case_id}")
        return row

    def save(self, dataset: str, case_id: str, status: str, payload: dict) -> dict:
        row = {
            "dataset": dataset,
            "case_id": case_id,
            "fingerprint": self.identity,
            "status": status,
            "payload": payload,
        }
        atomic_write(self._path(dataset, case_id), json_bytes(row))
        return row
