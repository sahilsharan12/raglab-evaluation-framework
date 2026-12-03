# Contributing

Use Python 3.12 through uv and keep dependency changes synchronized with `uv.lock`.
Read [AGENTS.md](AGENTS.md), [Architecture](ARCHITECTURE.md), and the
[code walkthrough](docs/CODE_WALKTHROUGH.md) before changing a stage.

```sh
uv sync --locked --extra application --extra retrieval --extra experimentation --extra judges
uv run --locked --no-sync ruff check .
uv run --locked --no-sync ruff format --check .
uv run --locked --no-sync pytest
uv lock --offline --check
```

Tests under `tests/unit` use fixtures and mocked HTTP. Live Ollama checks belong
under `tests/smoke`. Use a separate local output directory for experimental
results. Record model revisions, source fingerprints, cases, failures and
metrics. Keep held-out evaluation gated. Do not include model weights, raw
datasets, private documents, labels, environment inventories, secrets or
generated caches in a change.
