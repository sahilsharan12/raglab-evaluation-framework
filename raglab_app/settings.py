"""Settings owned by the local operator, never by API requests."""

import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit


@dataclass(frozen=True)
class Settings:
    root: Path
    state: Path
    cache: Path
    ollama: str = "http://127.0.0.1:11434"
    mlflow: str = "http://127.0.0.1:5000"
    queue_limit: int = 8

    @classmethod
    def from_env(cls):
        root = Path(os.getenv("RAGLAB_ROOT", ".")).resolve()
        return cls(
            root,
            Path(
                os.getenv("RAGLAB_APP_STATE", str(root / "runs/task009-app"))
            ).resolve(),
            Path(os.getenv("RAGLAB_APP_CACHE", str(root / ".cache/task009"))).resolve(),
            os.getenv("RAGLAB_OLLAMA_URL", "http://127.0.0.1:11434"),
            os.getenv("RAGLAB_MLFLOW_URL", "http://127.0.0.1:5000"),
        )

    def __post_init__(self):
        for value in (self.ollama, self.mlflow):
            url = urlsplit(value)
            if (
                url.scheme != "http"
                or url.hostname
                not in {
                    "localhost",
                    "127.0.0.1",
                    "::1",
                    "host.docker.internal",
                    "ollama",
                    "mlflow",
                }
                or url.username
                or url.password
                or url.query
                or url.fragment
                or url.path not in {"", "/"}
            ):
                raise ValueError("Service endpoints must be local HTTP origins")


def local_path(root: Path, path: str | Path) -> Path:
    """Resolve even symlinked paths before checking containment."""
    root = root.resolve()
    candidate = (root / path).resolve()
    if not candidate.is_relative_to(root):
        raise ValueError("Artifact is outside its configured root")
    return candidate
