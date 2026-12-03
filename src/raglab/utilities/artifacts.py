"""Atomic, content-addressed local JSON artifacts."""

import json
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from typing import TypeVar

from raglab.datasets.acquisition import atomic_write, json_bytes

T = TypeVar("T")


def fingerprint(value: object) -> str:
    return sha256(json_bytes(value)).hexdigest()


class ArtifactCache:
    def __init__(self, root: Path):
        self.root = root

    def get_or_build(
        self,
        stage: str,
        inputs: object,
        build: Callable[[], object],
        decode: Callable[[object], T],
    ) -> T:
        key = fingerprint([1, stage, inputs])
        path = self.root / stage / f"{key}.json"
        try:
            entry = json.loads(path.read_bytes())
            payload = entry["payload"]
            if entry["key"] == key and entry["checksum"] == fingerprint(payload):
                return decode(payload)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            pass
        payload = build()
        value = decode(payload)
        atomic_write(
            path,
            json_bytes(
                {"key": key, "payload": payload, "checksum": fingerprint(payload)}
            ),
        )
        return value
