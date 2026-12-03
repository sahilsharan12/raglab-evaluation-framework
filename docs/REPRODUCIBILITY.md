# Reproduce validation locally

Use the locked environment, the prepared validation manifests and the separate
local Ollama model assets already present. Run stages sequentially and check
`runs/task010/stages.log` before starting a recovery command. The commands
below assume the previous process has released its output directory.

```sh
uv sync --locked --extra application --extra retrieval --extra experimentation --extra judges
export MLFLOW_DISABLE_TELEMETRY=true DO_NOT_TRACK=true OTEL_SDK_DISABLED=true
```

Task 010 saved the precise architecture and bounded generation matrices,
pre-run hashes, model inventory, runtime versions and selection protocol under
`runs/task010/`. Keep that local directory with the results. To resume
compatible architecture or generation outputs, use the same matrix and add
`--resume --retry-failed` to the matching comparison command. Omit those flags
only with a fresh output directory.

```sh
uv run --offline --locked --no-sync python -m raglab.experiments.comparison \
  --matrix runs/task010/architecture.yaml --output runs/task010/architecture --resume --retry-failed
uv run --offline --locked --no-sync python scripts/task010_retrieval.py \
  configs/experiments/task008-B-embedding.yaml runs/task010/embedding --seconds 920
uv run --offline --locked --no-sync python scripts/task010_retrieval.py \
  configs/experiments/task008-D-chunking.yaml runs/task010/chunking --seconds 650
uv run --offline --locked --no-sync python -m raglab.experiments.comparison \
  --matrix runs/task010/generation.yaml --output runs/task010/generation --resume --retry-failed
uv run --offline --locked --no-sync python -m raglab.experiments.optimization \
  --config configs/experiments/task008-E-optuna-validation.yaml --trials 10 --output runs/task010/optuna
uv run --offline --locked --no-sync python scripts/task010_profile.py \
  --output runs/task010/profile-reproduction.json
MPLCONFIGDIR=/tmp/raglab-matplotlib uv run --offline --locked --no-sync \
  python scripts/task010_report.py
```

Embedding and chunking automatically reuse successful entries in
`retrieval.json`. The Optuna command targets a total of ten attempts in the
compatible SQLite study. Run profiling once per intended cache and model
residency state and use a fresh output filename for each observation.
The report exports CSV, JSON and PNG without case text,
including per-configuration coverage in `report/coverage.json`. Compare
downloaded artifact fingerprints before attempting reproduction. Timing varies
with cache state, hardware and model residency. The presets configure
temperature zero and use Ollama's default seed behavior. Optuna uses seed 19.

## Held-out gate

After the complete architecture comparison, use the preserved selection
protocol to generate the finalist manifest and held-out matrix locally.

```sh
uv run --offline --locked --no-sync python scripts/task010_select.py
```

Run the following command only after explicit owner authorization and with
the frozen artifacts present. The runner verifies the frozen configuration
and runtime compatibility before opening held-out labels. Use the same output
directory with `--resume --retry-failed` only if an authorized run was interrupted.

```sh
uv run --offline --locked --no-sync python -m raglab.experiments.comparison \
  --matrix runs/task010/held-out-finalists.yaml --allow-held-out \
  --output runs/task010/held-out
```

The Task 010B owner explicitly authorized that invocation for Dense and
Agentic. The aggregate exporter reads the completed run manifest and
writes a separate dashboard summary. Case text and references remain in
the original local records.

```sh
MPLCONFIGDIR=/tmp/raglab-matplotlib uv run --offline --locked --no-sync \
  python scripts/task010b_report.py
```

## MiniLM compact validation

The original all-MiniLM-L6-v2 fixed-chunk run remains under
`runs/task010/embedding/`. Use the distinct recursive-chunk preset and
directory below. The retrieval runner reuses successful rows if interrupted.

```sh
uv run --offline --locked --no-sync python scripts/task010b_minilm_budget.py \
  runs/task010b/minilm-tokenizer.json
uv run --offline --locked --no-sync python scripts/task010_retrieval.py \
  configs/experiments/task010b-minilm-compact.yaml runs/task010b/minilm --seconds 520
```

## Task 010B Llama validation

The local Llama development and validation matrices are
`runs/task010b/llama-smoke.yaml` and `runs/task010b/llama-validation.yaml`.
The outputs live in the corresponding directories without the `.yaml`
suffix. No current Llama run needs resumption. For an interrupted copy of
this run, use its same matrix and output with `--resume --retry-failed`.
