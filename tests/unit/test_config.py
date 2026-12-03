from pathlib import Path

import pytest
from pydantic import ValidationError

from raglab.config import load_config


def test_load_default_config():
    config = load_config(Path(__file__).resolve().parents[2] / "configs/default.yaml")
    assert str(config.ollama.endpoint) == "http://localhost:11434/"
    assert config.ollama.generation_model == "qwen3.5:9b"
    assert config.ollama.embedding_model == "nomic-embed-text"


def test_load_config_with_defaults(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("{}", encoding="utf-8")
    assert load_config(path).ollama.connect_timeout_seconds == 5


@pytest.mark.parametrize(
    "content",
    ["[]", "ollama: {timeout_seconds: 0}", "ollama: {endpoint: ftp://host}", "typo: 1"],
)
def test_reject_invalid_config(tmp_path, content):
    path = tmp_path / "config.yaml"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValidationError):
        load_config(path)
