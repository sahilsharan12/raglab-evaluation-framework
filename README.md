# RAGLab

RAGLab is a local research workbench for comparing how retrieval, chunking and
model choices affect evidence coverage, answer quality and latency. It provides
15 registered RAG architectures, six embedding profiles, four chunking
strategies, and a FastAPI and Streamlit application for inspecting results.

Use the [code walkthrough](docs/CODE_WALKTHROUGH.md) to follow a question
through the implementation. Follow the [custom PDF corpus guide](docs/CUSTOM_CORPUS_GUIDE.md)
to reuse the CLI with your own papers. [Reproduction](docs/REPRODUCIBILITY.md),
[validation results](docs/TASK010_VALIDATION_RESULTS.md), and the
[proposed release notes](docs/RELEASE_NOTES_v1.0.0.md) cover evaluation and release status.

```mermaid
flowchart LR
  PDFs[Approved sources] --> Text[Canonical text and provenance]
  Text --> Index[Chunking and local indexes]
  UI[Streamlit] --> API[FastAPI]
  API --> R[Registered RAG pipeline]
  CLI[CLI and experiment runner] --> R
  Index --> R
  R --> O[Local Ollama generation]
  O --> A[Cited answer and trace]
  A --> E[Evaluation and local artifacts]
```

The stack uses Python 3.12, uv, Pydantic, NumPy or FAISS CPU, BM25, local
ONNX models where configured, Ollama, SQLite, Plotly, MLflow, DVC, Optuna
and Prometheus. The walkthrough lists the implementation of every architecture.

All 15 architectures completed the same 64 validation questions. Agentic RAG
had the highest equal-weight evidence-group Recall@3 across GeoAI, SQuAD 2.0
and HotpotQA (**0.968**, query P95 **4.076 s**). Dense reached **0.963** with
query P95 **1.831 s** across the same 61 questions. Both had source MRR
**0.992**. The [validation report](docs/TASK010_VALIDATION_RESULTS.md) gives
case denominators, the separate RAGBench results and the frozen finalists.

The authorized held-out comparison completed **326/326** evaluations.
Across GeoAI, SQuAD 2.0 and HotpotQA, Dense reached **0.927** evidence-group
Recall@3 at **2.172 s** query P95. Agentic reached **0.920** at **4.370 s**.
See the [held-out report](docs/TASK010B_HELD_OUT_RESULTS.md) for dataset-specific
results, answer and abstention metrics, and limitations.

## Local development

Use uv with Python 3.12.

```sh
uv sync --locked
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest --cov=raglab
```

## Run the dense baseline

With Ollama running and the models from `configs/default.yaml` installed:

```sh
uv run --locked python -m raglab --question "What does the handbook say about lab access?" handbook.txt lab-notes.txt
```

The CLI prints JSON with the answer, cited chunk IDs, available generation telemetry, and ranked evidence. Pass `--config path/to/config.yaml` to override the baseline defaults of 1000 characters per chunk, 200 characters of overlap, top 3 retrieval, temperature 0, and a 4096-token context window. These are starting values for benchmarking.

For repeated queries, build the index once in Python:

```python
from raglab.config import load_config
from raglab.pipelines.dense import DensePipeline
from raglab.utilities.ollama import OllamaClient

config = load_config("configs/default.yaml")
with OllamaClient(config.ollama) as client:
    pipeline = DensePipeline(client, config.dense)
    pipeline.index_documents(["handbook.txt", "lab-notes.txt"])
    answer, evidence = pipeline.query("What does the handbook say about lab access?")
    follow_up, evidence = pipeline.query("Who can approve access?")
```

The context check uses UTF-8 prompt bytes as a conservative token estimate, with reserves for the Ollama template and output. If the full evidence exceeds the budget, the pipeline raises `ContextBudgetError`. Adjust `top_k`, chunk size, or the context window to fit.

## Live smoke tests

Run the optional live smoke tests with an existing Ollama server and the two models named in the configuration.

```sh
uv run --locked pytest tests/smoke
```

Set `RAGLAB_SMOKE_CONFIG` to use another configuration file. The smoke tests use existing models.

See [ARCHITECTURE.md](ARCHITECTURE.md) for module boundaries and [PROJECT_STATUS.md](PROJECT_STATUS.md) for validation results.

## Run a benchmark

The example JSONL cases reference the existing sample corpus.

```sh
uv run --locked python -m raglab.experiments.dense_benchmark \
  --cases data/benchmarks/sample.jsonl --output artifacts/dense-sample.jsonl \
  data/raw/sample/sentinel2.txt data/raw/sample/landsat8.txt data/raw/sample/ndvi.txt
```

Each case requires a unique `case_id`, `question`, `reference_answer`, and at least one `expected_source_ids` or `expected_chunk_ids` entry. Source IDs are the `document_id` values in retrieved chunks. Output is one JSONL record per case. Each record includes the reference, extracted answer, raw model response, ranked evidence, indexing time, retrieval time including query embedding, generation time, total query time, Recall@k, and reciprocal rank. The CLI reports mean Recall@k, MRR, and total pipeline time across the indexing pass and all queries.

Recall@k counts unique labeled sources and chunks found in the retrieved set. Reciprocal rank uses the first matching result. Reference answers are recorded for comparison. The sample cases are for development smoke testing.

## Acquire the GeoAI documentation pilot

Run from the repository root with the existing uv environment. The manifest allowlists two public documents per publisher. HTML and PDF originals are stored under `data/raw/geoai/`; lightweight receipts remain in `data/manifests/geoai/geoai-pilot-v1/`. PDF validation uses the local Poppler `pdftotext` executable. CI uses mocked HTTP and does not need Poppler.

```sh
# Acquire all eight sources, or resume an interrupted run.
uv run --locked python scripts/download_geoai_documents.py --limit 2

# Resume selected sources with explicit network settings.
uv run --locked python scripts/download_geoai_documents.py --sources nasa snap --limit 2 --timeout 30 --attempts 2 --delay 1

# Verify the complete local snapshot without network access.
uv run --locked python scripts/download_geoai_documents.py --limit 2 --offline
```

Use `--manifest FILE` to supply a reviewed allowlist and `--data-dir DIR` to change the storage root. The downloader checks robots.txt for its named user agent, honors origin-level delay, and checks response type, substantive content, and duplicates before writing. A verified receipt skips the download. A changed upstream copy requires a new reviewed snapshot version. Use a distinct file slug when preserving differing versions side by side. The selection fingerprint and per-file SHA-256 hashes identify the verified bytes.

The pilot contains 16 files, all under the paths below relative to `data/raw/geoai/`.

| Source | Local files | Reuse conditions |
| --- | --- | --- |
| NASA Earthdata | `nasa/earth-observation-data-basics.html`, `nasa/spaceborne-sar.html` | NASA use guidelines. Credit NASA and review third-party assets. |
| USGS Landsat | `usgs/landsat-collection-2-level-2.pdf`, `usgs/landsat-vegetation-water-indices.pdf` | USGS-authored material is in the U.S. public domain. Review credited exceptions. |
| Copernicus SentiWiki | `copernicus/sentinel-1-products.html`, `copernicus/sentinel-2-mission.html` | Local non-commercial copies with ESA credit. Hold extraction and redistribution pending permission. |
| Google Earth Engine | `gee/supervised-classification.html`, `gee/resample-and-reduce-resolution.html` | CC BY 4.0 for page content and Apache 2.0 for code samples, subject to notices. |
| GDAL | `gdal/gdalwarp.html`, `gdal/ogr2ogr.html` | Retain MIT-style and applicable individual notices. |
| Rasterio | `rasterio/reprojection.html`, `rasterio/resampling.html` | Review individual notices and retain the BSD-3-Clause conditions. |
| TorchGeo | `torchgeo/semantic-segmentation.html`, `torchgeo/transforms.html` | Retain MIT notices. Datasets, model weights, and third-party assets have separate terms. |
| ESA SNAP | `snap/range-doppler-terrain-correction.html`, `snap/speckle-filter.html` | SNAP 14.0.0 web help retained as local copies. Hold extraction and redistribution pending documentation-specific review. |

The [source manifest](data/manifests/geoai/sources.json) records official URLs, topic categories, documentation versions, and terms links. Mutable documentation is tied to the acquired checksums. The older USGS Landsat Data Series report is a dated example for indices. Use current mission documentation for operational specifications.

## Prepare and inspect the GeoAI corpus

Preparation reads the local acquisition snapshot and verifies checksums before extraction. The two SentiWiki pages and two SNAP pages stay on hold. It needs the locked Beautiful Soup and pypdf dependencies, including pypdf's optional fontTools support for CFF fonts.

```sh
uv sync --locked
uv run --locked python scripts/prepare_geoai_corpus.py --offline
uv run --locked python scripts/prepare_geoai_corpus.py --offline --force-rebuild
```

Use `--manifest FILE`, `--version VERSION`, or `--output-dir DIR` to select an alternate reviewed input or output. Reruns reuse extraction only when the source receipt, raw checksum, extractor version, and cached text and sidecar checksums match. Use a separate output directory for a different document selection.

```sh
corpus=data/processed/geoai/geoai-pilot-v1
cat "$corpus/manifest.json"
head -n 2 "$corpus/sections.jsonl"
rg -n '4–8 GHz|nearest neighbor|EPSG:4326' "$corpus/documents"
```

`documents/` contains canonical TXT files for the dense pipeline. `metadata.jsonl` and `sections.jsonl` join on the processed TXT ingestion ID. The section ranges use zero-based, end-exclusive character offsets into canonical text. `ATTRIBUTION.md` records publisher notices and usage terms. The fingerprint excludes extraction duration and machine paths. Keep these outputs local.

pypdf and PyMuPDF both extracted text from 42 of 44 pilot PDF pages. PyMuPDF preserved some equation glyph ordering better, while both layout outputs could interleave adjacent columns. pypdf was selected for its BSD-3-Clause license and sufficient native-text coverage. PyMuPDF was evaluated in a temporary directory and is offered under AGPL or a commercial license. The corpus records missing text and rotated-glyph warnings by page. Consult the original PDFs before citing multi-column formulas. [pypdf license](https://github.com/py-pdf/pypdf/blob/main/LICENSE), [PyMuPDF licensing](https://pymupdf.io/licensing).

## Validate or run the GeoAI development pilot

The 30 local cases in `data/benchmarks/geoai-pilot-v1/` are development-only. They bind to the existing corpus fingerprint. The validator checks the corpus and sidecar checksums, original document and section provenance, exact character offsets, configured chunk coverage, excluded PDF pages, and duplicate or near-duplicate questions. Each case has an authored support rationale or a corpus-relative absence note and a provisional review label. Lexical duplicate and absence checks can miss paraphrases and implicit answers.

```sh
uv run --locked python scripts/geoai_pilot.py
uv run --locked python scripts/geoai_pilot.py --run --context-window 6144
```

The first command writes `manifest.json` and `case-review.jsonl`; inspect them together with `cases.jsonl` and `pdf-review.json`. The second indexes the verified 12 TXT files once and writes `dense-results.jsonl` and `dense-summary.json`. It uses the existing models and top-3 retrieval. The larger context window fits full evidence prompts under the existing budget check. References, span labels, and review notes stay in the evaluator. Retrieval receives only the query and indexed source text.

The run reports source Recall@3 and MRR over answerable cases, exact-span coverage, strict answer exact match, heuristic abstention, errors, and latency. Exact match can miss valid paraphrases. Neither metric establishes independent semantic correctness. For future validation and test sets, use fresh IDs, run the pooled duplicate check across all splits, and keep test labels separate from tuning. Development IDs are rejected in validation and test splits.

### Audit saved GeoAI predictions offline

```sh
uv run --locked python scripts/audit_geoai_pilot.py
```

This reads the original cases, corpus and saved run, and rebuilds the local review artifacts under `data/benchmarks/geoai-pilot-v1/reviews/geoai-dev-v1-audit-v1/` from the assessment notes. It checks the original fingerprints and saved chunk offsets, leaves independent reviewer decisions blank, and refuses to overwrite a CSV containing independent review edits. The CSV is UTF-8 and includes structured evidence in a JSON cell. Read generated answer and evidence columns as text when importing into a spreadsheet.

Deterministic lexical exact match and token F1 measure word-level agreement. Numerical matching applies only to standalone scalars, explicitly supported units and ranges, or ordered shapes. Abstention precision, recall, and F1 use the saved detector and the corpus-relative labels. Proposed semantic judgments remain provisional and are recorded separately.

## Task 005 benchmark data

Rebuild the expanded GeoAI snapshot and the prepared benchmark splits from the verified local inputs.

```sh
export UV_CACHE_DIR=/tmp/raglab-uv-cache
uv run --offline --no-sync python scripts/expand_geoai_corpus.py --offline
uv run --offline --no-sync python scripts/prepare_benchmark_datasets.py
uv run --offline --no-sync ruff check .
uv run --offline --no-sync ruff format --check .
uv run --offline --no-sync python -m pytest
uv lock --offline --check
```

The [GeoAI expansion allowlist](data/manifests/geoai/expansion-task005.json) records the official URLs and reuse terms. The expansion tool uses a separate snapshot, reuses verified receipts and extracted text, and throttles requests per origin in network mode. The local benchmark retrieval manifest lists 58 usable documents from the 59-document canonical snapshot. The report with known PDF extraction problems is withheld from retrieval. The expansion extraction drops Google Earth Engine's generated page summaries. The existing 30-case GeoAI development set keeps its own corpus and fingerprints. [GDAL license](https://gdal.org/en/stable/license.html), [Google Developers site policies](https://developers.google.com/terms/site-policies), [Rasterio license](https://rasterio.readthedocs.io/en/stable/intro.html#rasterio-license).

The prepared data contains 227 new cases across 64 validation and 163 held-out cases. It uses 100 SQuAD 2.0, 75 HotpotQA, 12 RAGBench, and 40 provisional GeoAI questions. The GeoAI questions are AI-assisted and use new official HTML sources. The local GeoAI seed file is `data/benchmarks/prepared/geoai-task005-labels.jsonl`; pass `--geoai-labels FILE` to use a different local seed file. The RAGBench adapter requires the same question and upstream ID in HotpotQA and verifies that all upstream supporting facts occur in the RAGBench passages. It uses the original HotpotQA answers and reserves those questions against duplicate HotpotQA selection. SQuAD and HotpotQA are CC BY-SA 4.0. RAGBench is CC BY 4.0, with the upstream HotpotQA license retained for transferred material. [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/), [HotpotQA](https://hotpotqa.github.io/), [RAGBench](https://huggingface.co/datasets/galileo-ai/ragbench).

Each directory at `data/benchmarks/prepared/task005-v1/<dataset>/<split>/` contains a checksum manifest, separate case and support labels, a scope map, and TXT retrieval inputs. The scope map preserves the original SQuAD paragraph, HotpotQA distractor context, RAGBench passages, or GeoAI guide for each query. SQuAD and GeoAI abstentions apply to the specified scope. The split selector groups related articles and matching passages and excludes lexical near-duplicates.

Use the existing benchmark runner with `--prepared` to enforce the per-case corpus scope. This command performs inference and is separate from the offline validation commands above.

```sh
uv run --offline --no-sync python -m raglab.experiments.dense_benchmark \
  --config configs/default.yaml \
  --prepared data/benchmarks/prepared/task005-v1/squad/validation \
  --output runs/task005-squad-validation.jsonl
```

The runner opens only the chosen split and sends the query and retrieved source text to generation. Use the validation split for tuning. Hold the separate `held-out` directories for final evaluation. Prepared runs report evidence-group retrieval and primary exact-span retrieval on answerable cases.

### Chunking strategies and persistent caching

Set `dense.chunking.strategy` to `fixed`, `recursive`, `semantic`, or `parent_child`. All methods use canonical character offsets and retain source provenance. Set `size` and `overlap` in characters.

| Strategy | Behavior |
| --- | --- |
| `fixed` | Uses the existing fixed-size overlapping windows. |
| `recursive` | Looks for paragraph, sentence, and then whitespace boundaries within the size limit. |
| `semantic` | Batches sentence embeddings with the configured Nomic model and splits at topic changes below `semantic_threshold` or at the size limit. |
| `parent_child` | Ranks small child chunks. The generation prompt includes their larger parent text, with the parent ID and offsets recorded alongside child provenance. Set `parent_size` and `parent_overlap` and allow a generation context window large enough for the selected parents. |

To enable persistent caching, set `dense.cache_dir` to an ignored local directory such as `.cache/raglab`. The cache verifies content-addressed document, chunk, and parent metadata artifacts. Set `ollama.embedding_revision` to the installed model's digest or another immutable revision to cache semantic boundaries and embedding vectors. If it is omitted, model-dependent artifacts are recomputed. Configuration, source bytes, and model revision changes select different artifact keys. Corrupt entries are rebuilt. Prepared datasets and the GeoAI extractor also keep checksum-verified corpus and dataset manifests.

## Task 006 pipeline registry

Both the query CLI and benchmark runner accept repeatable `--pipeline NAME` flags. Use `--list-pipelines` to see the registry. Each name has a matching [YAML preset](configs/pipelines/). The presets use the existing Qwen and Nomic defaults and a common 8,192-token context setting. A multi-pipeline command uses one YAML file for the shared settings and runs configurations sequentially.

```sh
uv run --locked python -m raglab --list-pipelines
uv run --locked python -m raglab --config configs/pipelines/dense.yaml \
  --pipeline dense --pipeline sparse --pipeline hybrid \
  --question 'What is the spatial resolution of Sentinel-2 Band 8?' data/raw/sample/*.txt
uv run --locked python -m raglab.experiments.dense_benchmark --list-pipelines
```

The benchmark runner accepts the same flags with its existing `--cases` or `--prepared` inputs. It records the configuration ID, retrieval and generation wall times, index reuse, candidate counts, selected evidence, expanded context, model calls, and reported generation tokens. A missing generation token counter appears as incomplete token usage in the trace. The adaptive pipeline records its route and rationale.

Set `pipeline.dense_backend: faiss` to use the optional CPU flat inner-product index. The hybrid reranker uses a local ONNX cross-encoder with a matching `tokenizer.json`. Set `pipeline.cross_encoder_model` and `pipeline.cross_encoder_tokenizer` to existing files. The preset expects MS MARCO MiniLM-L6-v2. Missing dependencies or files produce an error when the corresponding backend is requested. [FAISS CPU package](https://pypi.org/project/faiss-cpu/1.13.2/) · [MiniLM cross-encoder](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/tree/main/onnx)

```sh
uv sync --locked --extra retrieval
uv run --locked --no-sync python -m pytest
uv run --locked --no-sync python -m pytest -q -s tests/smoke/test_registered_ollama.py
uv run --locked --no-sync python scripts/check_hotpot_ragbench_overlap.py
```

Use `pipeline.max_llm_calls`, `max_hops`, `max_queries`, `candidates`, and `timeout_seconds` to set execution limits. Requests use the remaining deadline to cap Ollama phase timeouts. Local computation checks the deadline at stage boundaries. The agent's tools are local search and bounded arithmetic. Corrective, reflective, and graph modes are CRAG-inspired, Self-RAG-inspired, and GraphRAG-inspired respectively. The live smoke uses the development sample corpus.

## Task 007 model comparison

Run an explicit matrix on the development fixtures or on a bounded selection from a prepared validation split. Each YAML entry selects one architecture, embedding model, generation model, case subset, and optional chunking, top-k, and candidate overrides. Add entries to compare settings directly. The runner accepts prepared validation directories only and reports each dataset separately because RAGBench inherits HotpotQA questions and source material.

```sh
uv sync --locked --extra retrieval
uv run --locked --no-sync python -m raglab.experiments.comparison \
  --matrix configs/experiments/task007-architectures.yaml --output runs/task007-architectures
uv run --locked --no-sync python -m raglab.experiments.comparison \
  --matrix configs/experiments/task007-models.yaml --output runs/task007-models
```

The embedding registry supports Nomic, all-MiniLM-L6-v2, BGE-small-en-v1.5, BGE-base-en-v1.5, E5-base-v2, and dense BGE-M3. Each profile specifies prefixes, expected dimensions, normalization, batching, and input limits. Select a profile under `dense.embedding`. For local encoders, set `onnx_model` and `tokenizer`; CPU ONNX validates length before executing. For Ollama profiles, the server enforces its installed model's limit with truncation disabled. The comparison runner binds cache keys to verified Ollama digests or the local artifact hashes. The CPU implementation uses ONNX Runtime and does not depend on PyTorch or require CUDA.

The generation registry resolves `qwen`, `llama3.1`, and `gemma3` to `qwen3.5:9b`, `llama3.1:8b`, and `gemma3:4b`. The model comparison records locally installed digests, quantization, and advertised context. The generation context is configured separately. Missing assets or tags are recorded as unavailable. Use the official acquisition script for the pinned CPU ONNX files. It validates downloaded bytes against the pinned publisher revision before opening the model. The local cross-encoder smoke checks that retrieval returned distinct neural scores and a valid cited answer. [Cross-encoder publisher model card](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/tree/9cc09816f0a7a8aaceefa40a3cfbb843c1bfa579)

The comparison evaluator records retrieval precision, recall, hit rate, MRR, NDCG, exact spans, evidence groups, and complete evidence retrieval. It places lexical and unit-aware correctness, symmetric embedding similarity, and native Ollama judge scores in separate fields. The judge assesses semantic correctness, relevance, completeness, faithfulness, citation support, and unsupported claims. The deterministic evaluator reports citation validity and heuristic abstention precision, recall, F1, and correct and false abstention rates. Run summaries include timing P50/P95, calls, reported generation tokens, final-answer token rate, process CPU/RSS, and a system GPU/VRAM sample where available. JSON `null` means unavailable or inapplicable. Human judgments are unmeasured.

Install `--extra judges` for the opt-in RAGAS and DeepEval faithfulness adapters. Their local Ollama wrappers apply call limits and disable framework tracking before import. The default tests exercise both with mocked HTTP when the extra is installed. Live third-party judge validation remains pending in an environment that permits Ollama loopback and denies all outbound traffic. [RAGAS evaluation guide](https://docs.ragas.io/en/v0.3.7/getstarted/evals/) · [DeepEval faithfulness metric](https://deepeval.com/docs/metrics-faithfulness)

## Task 008 local experiment operations

Install the optional tools with the locked environment.

```sh
uv sync --locked --extra retrieval --extra experimentation
```

### Run, resume, and track a comparison

```sh
uv run --locked --no-sync python -m raglab.experiments.comparison \
  --matrix configs/experiments/task008-smoke.yaml --output runs/task008-smoke
uv run --locked --no-sync python -m raglab.experiments.comparison \
  --matrix configs/experiments/task008-smoke.yaml --output runs/task008-smoke --resume
uv run --locked --no-sync python -m raglab.experiments.tracking \
  --output runs/task008-smoke --store runs/task008-mlflow
```

Pass `--resume --retry-failed` to retry failed cases. Each completed case is saved atomically before the next case starts. The runner checks selected case IDs, corpus and dataset fingerprints, resolved model revisions, configuration, and implementation on resume. Choose a new output directory when those inputs change. An interrupted case that was still in flight can be attempted again. `max_run_seconds` and `max_run_llm_calls` apply per invocation, including judge calls. Each invocation writes independent JSONL predictions, failure files, a manifest, and a summary CSV.

The tracker can also be invoked with `--mlflow-dir runs/task008-mlflow` on the comparison command. It uses SQLite and a local file artifact root and disables MLflow telemetry. The parent run stores the manifest, CSV, and environment metadata. Child runs store metrics, predictions, model metadata, and availability/failures. To open the built-in tracking UI on loopback:

```sh
export MLFLOW_DISABLE_TELEMETRY=true DO_NOT_TRACK=true
uv run --locked --no-sync mlflow server --host 127.0.0.1 --port 5000 \
  --backend-store-uri "sqlite:///$PWD/runs/task008-mlflow/tracking.db" \
  --default-artifact-root "$PWD/runs/task008-mlflow/artifacts" --no-serve-artifacts
```

Open `http://127.0.0.1:5000`. [MLflow local tracking documentation](https://www.mlflow.org/docs/latest/ml/tracking/tutorials/local-database/)

### Reproduce development data with DVC

The repository uses local no-SCM DVC mode and no configured remote. The fixture pipeline materializes its local corpus, prepares labels and scopes, builds fixed-size chunks, and runs BM25 retrieval evaluation for seven development cases. It makes zero generation calls.

```sh
export DVC_NO_ANALYTICS=1 DVC_SITE_CACHE_DIR=/tmp/raglab-dvc-site
uv run --locked --no-sync dvc repro development_evaluation
uv run --locked --no-sync dvc repro development_evaluation
```

The second invocation reuses all four stages when inputs match. To cache the explicitly approved snapshot locally, materialize and commit the frozen snapshot stage.

```sh
uv run --locked --no-sync python scripts/task008_dvc.py snapshot
uv run --locked --no-sync dvc commit --force private_local_snapshot
```

The snapshot contains the 58 retrieval-eligible GeoAI documents, four prepared validation splits, and their source manifests and fingerprints. DVC metadata can be versioned in Git. The generated outputs and cache remain ignored. [DVC local configuration](https://doc.dvc.org/user-guide/project-structure/configuration)

### Optimize retrieval only

```sh
uv run --locked --no-sync python -m raglab.experiments.optimization \
  --config configs/experiments/task008-optuna-smoke.yaml --output runs/task008-optuna --trials 2
uv run --locked --no-sync python -m raglab.experiments.optimization \
  --config configs/experiments/task008-optuna-smoke.yaml --output runs/task008-optuna --trials 4
```

`--trials` is the total study target. The same SQLite directory and compatible configuration resume the study. Failed trials stay recorded and count toward the total. The runner searches top-k, chunk size and overlap, applies fusion settings only to hybrid retrieval, and applies reranking candidates only to the reranker. Threshold ranges are explicit per architecture because score scales differ. It exports per-dataset measurements and Pareto configurations. The development smoke used evidence-group Recall, MRR, and query latency. Latency excludes indexing. [Optuna study API](https://optuna.readthedocs.io/en/stable/reference/generated/optuna.study.Study.html)

### Historical benchmark plan

These estimates predate the completed runs. See the validation and held-out reports above for observed coverage, settings and timings.

Use the [Task 008 presets](configs/experiments/) as controlled comparisons. Run A first and reuse its dense Nomic/Qwen/fixed baseline for B, C, and D where the resolved configuration and dataset fingerprints match. The supplied smoke commands leave all full presets unexecuted.

| Stage | Scope and controls | Query-time planning estimate |
| --- | --- | ---: |
| A | 15 architectures × 64 validation cases, fixed embedding, model, and context | 28.8 min |
| B | Six embeddings with dense retrieval and Qwen, five additional passes after baseline reuse | 13.1 min |
| C | Qwen and Gemma with fixed retrieval and chunking, one additional pass | 25.3 min using the cold Gemma sample |
| D | Four chunking strategies with fixed architecture and models, three additional passes | 3.2 min before semantic indexing |
| E | Up to 12 retrieval-only trials on at most 32 GeoAI and SQuAD validation cases per trial | 20 min configured cap, zero generation calls |
| F | One frozen configuration on 163 held-out cases after explicit authorization | 3–10 min allowance for dense/Qwen, reassess if another configuration is selected |

A–D estimate about **70 minutes of query time** and **2,176 generation calls** after baseline reuse, using observed Task 007 development latencies and calls. Reserve approximately **90–125 minutes for validation and tuning**, including indexing, model switches, and the E time budget. Single development observations are sensitive to cold starts and do not establish throughput on the prepared corpora. Check the first validation batches before committing the remaining run budget. Report results by dataset. HotpotQA and RAGBench remain dependent, so do not pool their case counts as independent observations.

Evaluate any selected optimization configuration on prepared validation first. Freeze the exact settings and model revisions from the completed validation manifest. The held-out runner verifies that selection and the implementation before opening held-out labels. For the dense example, the freeze command is:

```sh
uv run --locked --no-sync python -m raglab.experiments.comparison \
  --freeze-from runs/task008-validation-a/manifest.json --select dense --output runs/task008-frozen.json
```

The F preset expects that file and requires `--allow-held-out` on a future, explicitly authorized run. Use a separate local output directory for held-out results.

## Local research workbench

Use Python 3.12, uv, and the existing local Ollama service and model assets. From
the repository root, install the locked application environment and start the
three loopback services:

```sh
uv sync --locked --extra application --extra retrieval --extra experimentation
bash scripts/workbench.sh start
bash scripts/workbench.sh status
```

Open the [Streamlit dashboard](http://127.0.0.1:8501), [FastAPI OpenAPI UI](http://127.0.0.1:8000/docs),
or [MLflow UI](http://127.0.0.1:5000). The [readiness endpoint](http://127.0.0.1:8000/ready)
reports dependent services and [Prometheus metrics](http://127.0.0.1:8000/metrics)
can be scraped using `monitoring/prometheus.yml` from the host. Use
`bash scripts/workbench.sh stop` for native shutdown.

The dashboard has Overview, RAG Playground, Architecture Lab, Model Lab,
Evaluation, Experiments, Optimization, Datasets, and System Monitor pages.
New benchmark jobs are limited to synthetic development or prepared validation
cases. Job cancellation and resume are available in Experiments. Evaluation
provides dataset-filtered CSV and JSON. Existing smoke results, provisional
labels, and native judge metrics are identified separately. New jobs store
artifacts in the workbench run directory. The native MLflow UI opens the
existing Task 008 tracking store.

### Docker Compose on Linux

Stop the native services first to free the default ports. The containers use
Linux host networking to reach Ollama on `127.0.0.1:11434`. All three application
services bind to loopback. GPU inference stays with host Ollama. Keep the existing
`data/` and `models/` directories available. The optional `.env` file can override
the container UID and GID to match the local owner of `runs/`.

```sh
bash scripts/workbench.sh stop
mkdir -p runs/task009-mlflow-container/artifacts
docker compose config --quiet
docker compose build api
docker compose up -d --no-build
docker compose ps
docker compose down
```

Compose uses the same service URLs, a separate MLflow database under
`runs/task009-mlflow-container/`, read-only corpus and model mounts, and a
persistent named cache volume. For systems without Linux host networking, use
the native steps above.

These defaults are for a trusted single-user machine. A public multi-user
deployment would require authentication, authorization, tenant isolation, and
production network controls. Keep Ollama and the tracking server on loopback.

With the native services running, the bounded localhost smoke checks can be
reproduced with the following commands. The browser check uses a local Chrome
installation and saves four screenshots under `runs/task009-screenshots/`.

```sh
uv run --locked --no-sync python scripts/workbench_api_smoke.py
node scripts/browser_smoke.mjs
```


## API example

With the native workbench running:

```sh
curl -fsS http://127.0.0.1:8000/v1/query \
  -H 'Content-Type: application/json' \
  -d '{"corpus":"sample","question":"What is the spatial resolution of Sentinel-2 Band 8?","settings":{"architecture":"dense"}}'
```

Validation is reported per dataset. Evidence-group Recall and MRR are primary
retrieval metrics. Exact-span Recall diagnoses strict citation span coverage.
Lexical answer scores, local judge estimates, citation support, abstention and
latency are separate measurements. RAGBench overlaps HotpotQA. GeoAI labels are
provisional, and the local judge is uncalibrated. Llama and live external judge
packages remain deferred. See [third-party notices](docs/THIRD_PARTY_NOTICES.md)
and the [latency roadmap](PROJECT_STATUS.md#future-enhancement-scope--latency-optimization).

### Workbench screenshot

![Live RAG Playground on the bundled Sentinel-2 sample](docs/images/playground.png)

![Live Evaluation page showing the matched architecture validation run](docs/images/validation-evaluation.png)

The final browser smoke opened all nine pages, returned a cited Sentinel-2
answer and compared two architectures. The full local screenshot set is
under `runs/task010/screenshots/`.

## Release security

Use the workbench on trusted local loopback. The standard install and
container omit the optional third-party judges. Their dependencies have
unresolved advisories and live telemetry remains unverified. See the
[security review](docs/TASK010B_RELEASE_REVIEW.md#task-011-final-review)
before distributing or deploying the image.

## License

Original RAGLab code uses the [MIT license](LICENSE). The
[third-party notices](docs/THIRD_PARTY_NOTICES.md) describe separate upstream terms.
