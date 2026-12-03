"""System observations with explicit unavailable values."""

import subprocess

import httpx
import psutil

from raglab_app.contracts import System


def mlflow_ready(settings) -> bool:
    try:
        with httpx.Client(timeout=1, trust_env=False) as client:
            return (
                client.get(f"{settings.mlflow.rstrip('/')}/health").status_code == 200
            )
    except httpx.HTTPError:
        return False


def _gpu():
    try:
        results = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2,
            check=True,
        )
        return [
            {
                "device": int(index),
                "utilization_percent": float(util),
                "used_mib": float(used),
                "total_mib": float(total),
            }
            for index, util, used, total in (
                line.split(",") for line in results.stdout.splitlines()
            )
        ] or None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def _cache(root):
    if not root.is_dir():
        return None
    try:
        count = 0
        total = 0
        for file in root.rglob("*"):
            count += 1
            if count > 20_000:
                return None
            if file.is_file() and not file.is_symlink():
                total += file.stat().st_size
        return total
    except OSError:
        return None


def observe(settings, engine, jobs):
    try:
        cpu = psutil.cpu_percent(interval=0.08)
        memory = psutil.virtual_memory()
        disk = psutil.disk_usage(str(settings.root))
    except (OSError, RuntimeError):
        cpu = memory = disk = None
    return System(
        cpu_percent=cpu,
        memory_used_bytes=memory.total - memory.available if memory else None,
        memory_total_bytes=memory.total if memory else None,
        disk_free_bytes=disk.free if disk else None,
        disk_total_bytes=disk.total if disk else None,
        cache_bytes=_cache(settings.cache),
        gpu=_gpu(),
        ollama=engine.inventory() is not None,
        mlflow=mlflow_ready(settings),
        jobs=jobs,
    )
