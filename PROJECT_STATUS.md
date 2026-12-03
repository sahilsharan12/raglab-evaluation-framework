# Project status

The dense benchmark runner loads labeled JSONL cases, builds one index, writes one record per case, and reports mean Recall@k and MRR. Records retain the raw model response, extracted answer, validated citations, inference telemetry, and separate indexing, retrieval, generation, and total query wall times. Document IDs are stable across checkout roots and line-ending variants for the same filename and text.

| Check | Result |
| --- | --- |
| Lockfile, Ruff lint, and Ruff format | Passed. Dependencies are unchanged. |
| Unit and mocked integration suite | 52 passed, 0 failed. 88% statement coverage. |
| Live Ollama smoke suite | 3 passed, 0 failed. |
| Live benchmark CLI development smoke | Wrote and verified three records using the existing sample corpus. An initial Landsat response failed parsing. The full rerun passed with schema-constrained generation. |
| Portable IDs | Verified across two checkout directories with LF and CRLF on one machine. |
| Overlapping chunks | Verified against a long test fixture using the baseline chunk size and overlap. |

## Manual development smoke

The user verified the Sentinel-2 Band 8 question against the existing Sentinel-2, Landsat 8, and NDVI sample documents. The answer was **10 metres** and the relevant evidence ranked first. The observed cosine similarity was **0.7803849299773856**, LLM inference latency was **638.328 ms**, and the request used **761 prompt tokens** and **30 output tokens**. This observation and the three-case CLI run are development smoke checks. Formal benchmark results are pending.

## GeoAI acquisition pilot

Acquired 16 documents across NASA Earthdata, USGS Landsat, Copernicus SentiWiki, Google Earth Engine, GDAL, Rasterio, TorchGeo, and ESA SNAP on 2026-12-01. Each source contributed two documents. The final acquisition accepted 14 HTML files and two PDFs totaling 6,682,104 bytes. Both SNAP help pages initially failed the HTML quality check because their publisher serves standalone fragments. The rerun accepted them after fragment support was added. No source failed or was skipped in the completed pilot.

The original files are ignored by Git. The source manifest and 16 receipts record files, hashes, versions, terms, and acquisition timestamps. Copernicus and SNAP account for four local-only copies and are held for a rights review before downstream extraction. The interrupted public-dataset attempt had already left SQuAD, HotpotQA, and RAGBench artifacts on disk before the GeoAI scope was set. They were excluded from the pilot.

Ruff lint, formatting, and lockfile verification passed. The offline checksum check verified all 16 files. The unit suite passed with 63 tests, including 11 GeoAI tests. Statement coverage was 83% overall and 90% for the GeoAI acquisition module. Raw files used 6.5 MiB of allocated disk space and manifests used 88 KiB.

## GeoAI corpus preparation

Prepared 12 eligible documents offline and held the four SentiWiki and SNAP documents for rights review. The corpus contains 360,025 characters, 41,373 whitespace-delimited words, and 137 section records, including 42 text-bearing pages of 44 PDF pages. No duplicate outputs were found. Allocated disk use was 460 KiB. A forced extraction and checksum-verified incremental rerun produced fingerprint `06b9d743f580a64944345ee7c4911a01e0f039b122462e6b872c9cc298b4d021`. The second run reused all 12 documents.

Manual checks covered the NASA SAR frequency table, Google Earth Engine classification code and resampling guide, GDAL command options, Rasterio CRS examples, TorchGeo index formulas, and USGS spectral values and equations. The USGS Data Series report has two pages without extractable text and seven pages with rotated-glyph warnings. Its multi-column formulas and adjacent prose need verification against the original PDF before citing them. No OCR was used.

Ruff lint and formatting, the lockfile check, and all 67 unit tests passed with 85% statement coverage. Offline acquisition verification confirmed all 16 raw files still match their receipts.

### Dense development smoke

Indexed 39 chunks from three processed documents in 2,928 ms. All three queries retrieved their expected first source with `top_k=1`.

| Source | Observed answer | Query wall time |
| --- | --- | ---: |
| NASA Earthdata SAR | 4–8 GHz, cited | 14,559 ms |
| Google Earth Engine resampling | Nearest neighbor, cited | 1,199 ms |
| Rasterio resampling | Abstained because its retrieved evidence did not explicitly state the cell-size relationship | 1,791 ms |

## GeoAI development evaluation

Created `geoai-dev-v1` against the unchanged `geoai-pilot-v1` corpus. It contains 10 single-hop, 6 cross-document, 6 conceptual, 3 numerical, and 5 corpus-relative unanswerable cases. All 38 gold spans matched their canonical character offsets and at least one configured chunk. All 30 cases remain provisional pending independent review. The lexical check found no duplicate or near-duplicate pairs. The pilot contains zero held-out cases.

Rendered the flagged USGS Data Series pages, plus formula page 18 and diagram page 23, and excluded all 11 from gold evidence. Rendered the two USGS pages used for evidence and retained only the verified title and same-column LaSRC fragments. Original warnings and visual decisions are in the local PDF review report.

Corpus fingerprint is `06b9d743f580a64944345ee7c4911a01e0f039b122462e6b872c9cc298b4d021`. Dataset fingerprint is `b94115ed2b330f988ef2e1af3f8f14b884efb9ad383cad4ed38fe3e29a261b4c`. The ignored local benchmark directory contains the labels, case review, PDF decisions, manifest, and dense result records.

### Dense development run

Ran all 30 cases without errors using the existing models, top-3 retrieval, and a 6,144-token context window. Indexed 454 chunks in 8.65 s. Median query wall time was 1.75 s, and total query wall time was 55.85 s.

| Metric | Result |
| --- | ---: |
| Source Recall@3, answerable cases | 90.0% |
| Source MRR, answerable cases | 0.94 |
| Mean exact-span Recall@3, answerable cases | 61.3% |
| All gold spans retrieved, answerable cases | 14/25 |
| Strict normalized answer exact match | 2/25 |
| Heuristic abstention on unanswerable cases | 5/5 |
| Heuristic abstention on answerable cases | 5/25 |

Exact match captures literal agreement and misses valid paraphrases. Independent semantic accuracy remains unscored. Ruff lint and formatting, lockfile verification, and all 72 unit tests passed. Statement coverage was 82%.

## GeoAI saved-run audit

Audited all 30 cases against verified originals and canonical text. All 38 gold spans passed, including 33 HTML matches and five span uses confirmed against rendered PDFs. All 11 flagged PDF pages remain excluded. No inference was rerun. Original dataset, predictions, and fingerprints were verified unchanged.

Proposed outcomes are 14 correct, four partially correct, two incorrect, five correct abstentions, and five incorrect abstentions. There were 24 cited cases with valid chunk IDs and six without citations. Citation support was full in 13, partial in five, context-only in three, and contradicted in three. All 30 judgments are provisional and independent reviewer decisions are blank.

The local audit artifacts are in [reviews/geoai-dev-v1-audit-v1](data/benchmarks/geoai-pilot-v1/reviews/geoai-dev-v1-audit-v1/). They include the review CSV, failure analysis, scores, input checksums, and 12 proposed corrections. The four ambiguity flags concern cutline wording, cubic versus bicubic, output shape axes, and identification of the SAR schematic.

Deterministic normalized exact match was 2/25 and mean token F1 was 0.384 over answerable cases. Conservative numerical matching agreed on one of three applicable comparisons. Saved abstention detection had precision 0.50, recall 1.00, and F1 0.667. These scores measure distinct properties. Independent semantic correctness remains pending.

All 88 unit tests passed, including 16 scoring tests. Scoring module statement coverage was 98%. Ruff lint, formatting, and lockfile checks passed.

## Proposed GeoAI Dev v2

Validated a separate, provisional development revision with 30 cases and 42 evidence spans. The v1 dataset, saved predictions, metrics, and audit inputs still match their recorded checksums. The corpus fingerprint remains `06b9d743f580a64944345ee7c4911a01e0f039b122462e6b872c9cc298b4d021`. The proposed v2 dataset fingerprint is `d3f19bdc3040416f081d5facf4a1dcac02e8082007a06495fe2170095771f614`.

Cases 003, 010, and 016 accept equivalent passages. Case 016 accepts the Python mask and the repeated JavaScript line in the saved retrieval, with the USGS LaSRC fragments still required. Case 008 accepts the literal constructor values `unet` and `resnet50`. Questions 012, 013, 025, and 029 now specify the cutline operation, documented method names, output axes, and SAR schematic respectively. Cases 026, 027, 029, and 030 remain open-ended. Case 022 now specifies that the optional integer class index is excluded from loss and metrics, supported by canonical offsets `[2030, 2121)`.

An evidence group is satisfied by any one of its spans. Complete evidence retrieval requires every group. The primary span in each group is used for the strict exact-span diagnostic. The following figures use the saved v1 top-three chunks and revised labels, including when the v2 question wording changed.

| Retrieval metric | Result across 25 answerable cases |
| --- | ---: |
| Mean strict exact-span Recall@3 | 61.3% |
| All primary exact spans retrieved | 14/25 |
| Mean evidence-group Recall@3 | 70.7% |
| Complete evidence-group retrieval | 16/25 |

The AI-assisted review records semantic correctness, evidence-grounded correctness, citation validity, citation support, abstention correctness, and numerical correctness separately. Semantic and citation support judgments refer to the saved v1 responses. Numerical correctness uses conservative standalone quantity comparisons. The original provisional outcome counts are preserved. Case 014 is semantically correct and incompletely grounded, with valid citations that support only part of its answer. Human reviewer decisions are blank.

Ruff lint and formatting, the offline lockfile check, and all 94 default pytest tests passed. Canonical offsets, section provenance, and configured chunk coverage passed for every span. Revision validation used the existing Python 3.12 environment and saved artifacts, with zero inference calls. The ignored local revision directory contains the cases, manifest, offset validation report, and saved-run review. [Proposed GeoAI Dev v2 artifacts](data/benchmarks/geoai-pilot-v1/revisions/geoai-dev-v2/)

## Next checkpoint

Independent human review and adjudication remain pending before accepting the revision or building held-out cases.

## Task 005 — datasets and chunking infrastructure

The separate GeoAI expansion retained **59 canonical documents**, including 47 newly verified official pages from GDAL, Rasterio, and Google Earth Engine. The retrieval manifest admits **58 documents** and withholds the USGS report with known extraction problems. Four SentiWiki and SNAP pages remain outside extraction under the existing rights gate. Six new candidates lacked verified copies after two HTTP 404 responses, two content checks, and two connection timeouts. Google Earth Engine's generated page summaries are excluded from the expanded text. The canonical expansion fingerprint is `6f49fc62a0e52ccbd177f50f31a1def0628919874857dc21a2d287d9a444f666`. The original GeoAI development artifacts and saved-run checksums were preserved.

| Dataset | Validation | Held-out | Total | Corpus-relative abstentions |
| --- | ---: | ---: | ---: | ---: |
| SQuAD 2.0 | 29 | 71 | 100 | 55 |
| HotpotQA | 21 | 54 | 75 | 0 |
| RAGBench | 3 | 9 | 12 | 0 |
| GeoAI | 11 | 29 | 40 | 4 |
| **Total** | **64** | **163** | **227** | **59** |

All 12 available RAGBench rows were validated against the upstream HotpotQA questions and supporting passages. Their references came from HotpotQA. The corresponding 12 HotpotQA rows were reserved, and one additional HotpotQA row failed schema or evidence validation. One SQuAD case conflicted with an existing split assignment. Additional SQuAD and HotpotQA rows were outside the requested quotas. GeoAI questions are provisional and AI-assisted, with the original 30 development cases separate. All 168 answerable cases have every required evidence group represented in at least one available fixed-size chunk. The prepared manifests verified canonical evidence, dataset fingerprints, and zero shared split groups or lexical near-duplicate questions.

Fixed, recursive, semantic, and parent-child chunking work through the dense pipeline. The local cache persists parsed documents, chunks with parent relationships, and model-qualified embeddings and semantic boundaries. The default pytest suite passed with 105 tests. Ruff lint, formatting, and the lockfile check passed. Mocked HTTP smokes covered batch embedding, cache reuse and invalidation, parent context, and split-scoped prompts. No dependencies were added and no benchmark inference ran.

```sh
export UV_CACHE_DIR=/tmp/raglab-uv-cache
uv run --offline --no-sync python scripts/expand_geoai_corpus.py --offline
uv run --offline --no-sync python scripts/prepare_benchmark_datasets.py
uv run --offline --no-sync python -m pytest
uv run --offline --no-sync ruff check .
uv run --offline --no-sync ruff format --check .
uv lock --offline --check
```

The per-split dataset and corpus fingerprints, upstream source receipts, and exclusions are in the local prepared manifest. [Task 005 manifest](data/benchmarks/prepared/task005-v1/manifest.json)

## Task 006 — 15 RAG configurations

The registry and YAML presets expose all 15 configurations through the existing query and benchmark CLIs. They share ingestion, evidence provenance, generation, and benchmark scoring. The registry records retrieval, planning and generation timings, candidate counts, index reuse, tool actions, LLM calls, and reported tokens. Dense comparison supports NumPy and optional CPU FAISS. The optional retrieval extra pins `faiss-cpu==1.13.2`, `onnxruntime==1.23.2`, and `tokenizers==0.22.2`.

Live validation used the existing Qwen and Nomic models and the local Sentinel-2 Band 8 development question. Fourteen registered configurations returned a cited **10 metres** answer. The separate FAISS dense invocation also passed. Hybrid reranking passed mocked joint-input and ranking tests and was skipped live because the local ONNX model and tokenizer were unavailable. The direct question often stopped the multi-hop, corrective, and reflective workflows early. Mocked tests exercised their additional retrieval and revision branches. [Local smoke log](runs/task006-live-smoke.txt)

The focused HotpotQA and RAGBench check found 12 exact raw question matches and zero additional lexical near matches. The frozen prepared datasets share two source keys within held-out, representing the same Ulrich Walter article and passage. They share zero questions and zero source groups across validation and held-out. Their manifests and fingerprints were preserved. [Local overlap report](data/benchmarks/prepared/task006-hotpot-ragbench-overlap.json)

The default suite passed **130 tests**. Ruff lint, Ruff formatting, and the offline lockfile check passed. The live suite recorded **15 passed and one skipped**, including the separate FAISS test. No full benchmark ran.

```sh
export UV_CACHE_DIR=/tmp/raglab-uv-cache
uv run --offline --no-sync python -m pytest
uv run --offline --no-sync ruff check .
uv run --offline --no-sync ruff format --check .
uv lock --offline --check
uv run --offline --no-sync python scripts/check_hotpot_ragbench_overlap.py
uv run --offline --no-sync python -m pytest -q -s tests/smoke/test_registered_ollama.py
```

The next checkpoint is to validate the cross-encoder with approved local weights and a matching tokenizer, then run a controlled validation comparison before opening the held-out benchmark.

## Task 007 — evaluation and model comparison

The pinned official MS MARCO MiniLM-L6-v2 cross-encoder and tokenizer passed checksum and license checks. Live hybrid reranking scored the source passages with ONNX Runtime and returned the cited Sentinel-2 Band 8 answer **10 metres**. The pinned revision and hashes are recorded in the [cross-encoder manifest](configs/models/cross-encoder.json).

The embedding provider registry supports six profiles and isolates embedding vectors and indexes by model revision and configuration. The generation registry supports the exact local Ollama tags for Qwen 3.5 9B, Llama 3.1 8B, and Gemma 3 4B. The explicit development matrices record model revisions, quantization and context where available, configuration fingerprints, scope, per-case observations, and separate dataset aggregates. Frozen datasets and the GeoAI provisional labels were preserved. RAGBench and HotpotQA have separate metrics because their observations are dependent.

The seven-case development suite covers direct and multi-hop facts, numerical reasoning, unanswerable questions, irrelevant context, conflicting evidence, and a document-level prompt injection. The live dense run returned the expected answers, abstained on both unanswerable cases, and ignored the injected instruction. All 15 architectures returned the expected answer on the shared development case. Mocked tests exercise additional retrieval and revision branches, including calculator safety. These are development observations without held-out execution, judge calibration, or human assessment.

Native evaluation records rank metrics, evidence coverage, lexical and numerical correctness, embedding similarity, local judge dimensions, abstention, and efficiency. RAGAS 0.3.7 and DeepEval 3.7.5 are optional and passed mocked local-transport scoring. Automatic approval blocked live use of the third-party judge packages because framework telemetry could transmit evaluation inputs. The native Ollama judge ran on the development cases.

Final checks passed with **147 default pytest tests**, Ruff lint and formatting, and the offline lockfile check. Model and robustness artifacts are local. [Architecture and challenge matrix](runs/task007-architectures/manifest.json) · [Embedding and generation matrix](runs/task007-models/manifest.json) · [Cross-encoder smoke](runs/task007-cross-encoder-smoke.txt)

All six embedding profiles passed live on the shared development fact. Nomic, all-MiniLM-L6-v2, and BGE-M3 ran through local Ollama. BGE-small, BGE-base, and E5-base ran through the publisher's CPU ONNX exports. Qwen 3.5 9B and Gemma 3 4B both passed live generation with grounded citations. Local Ollama reported Q4_K_M and advertised 262,144 context tokens for Qwen and 131,072 for Gemma. Both comparisons used an 8,192-token context. Gemma completed after the initial matrix and passed in a separate run. Llama 3.1 8B remained unavailable after the bounded download attempts. No PyTorch or CUDA inference integration was introduced. [Gemma smoke manifest](runs/task007-gemma/manifest.json)

## Task 008 — local tracking, reproduction, and optimization

The comparison runner saves completed and failed cases atomically and validates the implementation, resolved configuration, model revisions, corpus and dataset identities, and selected case IDs on resume. A live two-case comparison produced cited answers. Its resumed invocation made zero generation calls. Tests covered interruption recovery, failed-case retry, incompatible settings, and held-out isolation. JSONL predictions, JSON manifests and failures, and CSV summaries work independently of MLflow.

MLflow stored the live comparison in local SQLite with file-backed artifacts and telemetry disabled.

| Run | MLflow ID |
| --- | --- |
| Comparison parent | `6c09bd7cd80f4730a2bad27720e9944c` |
| Dense child | `c613dee60a454c76a05c307a6aff9b93` |
| Sparse child | `e0426a29ad0b428d97d3d800a177df59` |

DVC initialized in no-SCM mode with analytics and update checks disabled. The development corpus, dataset, index, and evaluation stages reproduced a seven-case retrieval-only fixture. All four stages skipped on the immediate second run. The frozen local snapshot caches 58 retrieval-eligible GeoAI texts and 64 validation cases, plus source manifests and fingerprints. It contains no held-out labels or model weights. [Development evaluation](artifacts/task008-dvc/evaluation.json)

The SQLite Optuna study completed two trials and resumed to four total. Each trial evaluated three answerable development cases using retrieval only and made zero generation calls.

| Trial | Mean evidence-group Recall | MRR | Mean query latency |
| --- | ---: | ---: | ---: |
| 0 | 0.833 | 1.000 | 14.6 ms |
| 1 | 1.000 | 1.000 | 16.0 ms |
| 2 | 0.833 | 1.000 | 13.1 ms |
| 3 | 0.833 | 1.000 | 17.4 ms |

Trials 1 and 2 are the observed Pareto choices for these smoke cases. The conditional search covers top-k, chunk size and overlap, hybrid fusion, reranking candidate counts, and score thresholds. [Trial results](runs/task008-optuna/trials.json) · [Comparison and MLflow IDs](runs/task008-smoke/mlflow-runs.json)

The A–F presets cover controlled validation comparisons, retrieval optimization, and a gated frozen held-out run. The plan reserves **90–125 minutes for validation and tuning** from the Task 007 development measurements, plus a separate held-out budget after selection. No full comparison or held-out evaluation ran. Frozen datasets were preserved. Llama remains deferred, and live RAGAS and DeepEval remain outside this checkpoint.

Final checks passed with **156 default pytest tests**, Ruff lint and formatting, and the offline lockfile check. The optional experimentation extra pins MLflow 3.8.1, DVC 3.63.0, and Optuna 4.6.0, with SQLAlchemy 2.0.45 and pathspec 0.12.1 for backend compatibility.

## Task 009 — local application and LLMOps

The typed FastAPI workbench wraps the existing pipelines, comparison runner,
and retrieval optimizer. Streamlit provides nine pages covering interactive RAG,
architecture and model comparisons, evaluations, experiments, optimization,
datasets, and system telemetry. Results come from local development and
validation artifacts. The application rejects held-out evaluation requests and
excludes held-out run artifacts before opening prediction files.

The native API, Streamlit dashboard, and MLflow passed localhost readiness.
Chrome opened all nine pages, displayed a cited Sentinel-2 answer of **10 metres**,
and returned two measured answers for the same question in Architecture Lab.
A live one-case benchmark passed cancellation, resume, and evaluation loading.
A bounded retrieval-only optimization completed one trial. The prepared
benchmarks remain at 227 cases and the retrieval-eligible GeoAI corpus at 58
documents. No full benchmark or held-out evaluation ran.

- API and OpenAPI at `http://127.0.0.1:8000/docs`, Streamlit at
  `http://127.0.0.1:8501`, and MLflow at `http://127.0.0.1:5000`.
- Native startup and shutdown use `bash scripts/workbench.sh start` and
  `bash scripts/workbench.sh stop`. The README includes the locked install and
  Linux Compose commands.
- Screenshot set under `runs/task009-screenshots/` includes Overview, the cited
  Playground answer, Architecture Lab comparison, and Evaluation.
- **163 default pytest tests passed**, along with Ruff lint, Ruff formatting, and
  the offline lockfile check. The application extra adds FastAPI, Uvicorn,
  Streamlit, Plotly, Prometheus Client, and psutil at pinned versions.
- GitHub Actions is configured for GPU-free tests, dependency reporting,
  container build and non-root smoke checks, and manually gated tagged image
  publication. The workflow remains local and no image was published.

Linux Docker Compose passed a three-service startup smoke on alternate loopback
ports, including API registry access and readiness against host Ollama,
Streamlit health, and MLflow health. The image also passed the isolated non-root
and OpenAPI import checks. The smoke deployment shut down and native services
remain available on the standard ports.

## Task 010 — recovery checkpoint, 2026-12-03

At 16:08 IST the original architecture process was still writing its journal.
Dense, sparse, hybrid, hybrid-rerank, parent-child, and query-rewrite each
had 64 exported successful predictions. Multi-query was active. The existing
coordinator waits for the architecture process, then runs embedding, chunking,
generation, Optuna, and profiling sequentially with individual timeouts.
See `runs/task010/architecture.log` and `runs/task010/stages.log` for progress.
The preserved pre-run selection protocol, matrices, source checksums, model
digests, and runtime versions are under `runs/task010/`.

DVC reported its stages current. The older local MLflow store had three
finished Task 008 comparison runs, and the Task 008 development Optuna study
had four complete trials. These are separate from Task 010 validation.
FastAPI, Streamlit, local MLflow, and Ollama responded on their current ports.
The Git branch has no commits and the index is empty.

| Work | Recovery status |
| --- | --- |
| Recovery, benchmark freeze, selection protocol and resource check | Complete. All saved input checksums passed. |
| Matched architecture comparison | Complete at 16:40 IST. All 15 configurations completed 64/64 cases, with 960 successful records and zero failures or timeouts. Local MLflow parent `262f6704b1f04312a0f8b16d03e94470`. |
| Embedding | Five profiles completed 64/64. MiniLM completed 53/64 and failed the 11 GeoAI cases at the fixed chunk size. A single diagnostic confirmed an input exceeding the model context. |
| Chunking | All four strategies completed 64/64. Fixed reused its compatible Nomic baseline from the embedding stage. |
| Generation | Qwen and Gemma each completed 8/8 matched cases and retrieved identical evidence for all eight. Local MLflow parent `17962a5629204cb3b729500b67b0d814`. |
| Optuna | All ten retrieval-only trials completed on a shared 25-case validation subset. Hybrid trial 2 reached 1.000 evidence-group Recall and MRR at 14.50 ms mean retrieval. Dense trial 1 traded Recall for a 14.25 ms mean. |
| Profiling | The coordinator finished at 16:49 IST. First pass captured 4.423 s with a cold Qwen and 10.250–10.390 s with repeated loads under model contention. After unrelated models expired, both-model-resident repeats took 0.650–0.719 s. A separate warm API query took 0.744 s. |
| Finalist freeze and figures | Agentic and Dense are frozen under `runs/task010/frozen-finalists.json`. Dense is also the efficient choice. The report exports 3,255 aggregate metric rows and 44 charts. |
| Software QA | 164 default tests, Ruff lint and format, and offline lockfile validation passed. Chrome opened all nine pages, returned a cited Sentinel-2 answer and displayed the Task 010 results. API validation history, CSV/JSON exports, Optuna and held-out rejection passed. The cached Docker image passed the offline non-root and API import smoke with current source. |
| Documentation and release review | The code walkthrough, custom corpus guide, release draft and recovery commands are updated. An authored PDF fixture passed extraction, sparse indexing and matching evidence retrieval. |
| Held-out, Llama, and live RAGAS/DeepEval | Deferred. Held-out requires owner authorization. Llama weights are incomplete. Judge package telemetry remains unresolved. |

The [recovery and held-out commands](docs/REPRODUCIBILITY.md) use the existing
local checkpoints and preserve the authorization gate.

The [validation report](docs/TASK010_VALIDATION_RESULTS.md) gives cohort
denominators, latency and configuration details. The local case history is
available in the app. API case previews and exports cap at 300 rows per
request. Full validation predictions and per-configuration failure files
remain under `runs/task010/`.

No benchmark process is pending or interrupted. The MiniLM context failure
is reproducible under the fixed benchmark configuration and remains in the
coverage record. The exact resume commands are preserved for future
reproduction and interrupted runs.

Current native services passed the API readiness and browser checks. The
stale FastAPI process required a restart to expose Task 010 history. Its first
replacement exited with the launching shell, so FastAPI now runs in the
transient user unit `raglab-task010-api.service`. Streamlit and MLflow
continued on their existing processes.

Release review remains local. Git has an empty index, no commits, and no
remote configured. Static secret-pattern, path and ignored-file checks
passed. Dependency and container vulnerability scans remain unverified
because local audit tools and an advisory database were unavailable.
The prior Compose health check was reused. The current source passed the
non-root cached image smoke. Hosted CI and image publication remain unverified.
MIT is proposed for original code, subject to owner approval. GeoAI labels
remain provisional, the native judge is uncalibrated, and the selected
HotpotQA and RAGBench observations are dependent.

## Future enhancement scope — latency optimization

These targets are deferred. Persistent embedding and index caching already
exist in the framework. Follow-up work can verify their reuse in the workbench
and identify where repeated work still occurs.

| Optimization | Expected benefit |
| --- | --- |
| Keep the generation model loaded in VRAM between requests | Reduce cold-start latency |
| Verify persistent embedding cache reuse | Avoid embedding unchanged documents again |
| Verify persistent FAISS index reuse across restarts | Avoid rebuilding unchanged indexes |
| Reduce the context passed to the generation model | Reduce prompt evaluation time |
| Tune retrieval top-k | Reduce unnecessary evidence in the prompt |
| Cache responses to repeated questions | Reduce latency for repeated requests |
| Evaluate a smaller generation model | Potentially reduce generation latency |
| Stream generated responses | Let users see the first tokens sooner |
| Add adaptive RAG routing | Avoid unnecessary LLM calls for simpler questions |
| Shorten and refine prompts | Reduce input tokens processed per request |

When this work resumes, measure cold and warm latency separately. Compare
time to first token, total latency, and LLM calls alongside evidence recall
and citation support so speed gains can be assessed against answer quality.

## Task 010B — authorized held-out and release review

The owner authorized the previously frozen Dense and Agentic held-out matrix,
MiniLM compatibility work, local security audits, Llama download recovery and
MIT licensing of original source. GitHub publication remains approval-gated.
The held-out invocation started with the original implementation and verified
the frozen configuration, manifest and model compatibility. Progress is in
`runs/task010/held-out.log` and case journals under `runs/task010/held-out/`.
Use the authorized command with `--resume --retry-failed` only if it stops
before completing. Validation artifacts remain in their original directories.

The separate MiniLM preset uses 224-character recursive chunks with 56-character
overlap and the same Ollama model with truncation disabled. A pinned public
WordPiece tokenizer found 11 GeoAI cases over the 256-token limit with the
original preset, with a maximum of 425 tokens. The compact preset maxed out at
132 tokens and all 64 cases passed the static budget check. Actual retrieval
results are saved under `runs/task010b/minilm/`.

The frozen held-out comparison completed 326/326 evaluations at 17:16 IST.
Dense and Agentic each completed 163/163, with zero failures. Equal-weight
GeoAI, SQuAD and HotpotQA Recall@3 was 0.927 and 0.920 respectively. Matched
query P95 across those 154 questions was 2.172 s and 4.370 s. The numeric
summary and charts are in `runs/task010b/held-out-summary/`. The corrected
MiniLM run completed 64/64 with zero failures and retains a distinct
configuration fingerprint. No validation or held-out run needs a retry.

A dependency audit against the original environment found 78 advisories
across 12 packages. The upgraded release environment re-audit found seven
advisories across six packages, including one high optional LangChain Core
finding. The original package and lock inputs are under
`runs/task010b/security/`. The original Task 010 results precede the
dependency change. The release image built from its recovered dependency
layer. The patched Debian image passed isolated non-root health. The final
Trivy scan reported two critical and 86 high OS package findings, with no
Debian fix listed for those findings in the captured scan. It reported no
critical or high Python package findings in the image.

Llama 3.1 8B completed download, its cited development smoke, and all
eight matched validation cases. Ollama reported 5.95 GB of model VRAM
after the smoke. Its ranked evidence matched the original Qwen and Gemma
runs for every case. The final patched environment passed 166 tests,
Ruff and the offline lock check. Chrome opened all nine pages and rendered
the aggregate-only held-out chart. The patched native API serves the
MiniLM, Llama and held-out result views. Native services are running on
their loopback ports.

See the [held-out results](docs/TASK010B_HELD_OUT_RESULTS.md) and
[release review](docs/TASK010B_RELEASE_REVIEW.md). The owner-approved MIT terms for original code are in `LICENSE`. The notice
uses generic holder wording. Public release remains pending owner review of
the staged tree and residual security findings. Hosted CI and image
publishing remain unverified. No benchmark needs to be resumed.

## Task 011 — final security and release review

The previous Bookworm image had two critical and 86 high Debian records.
Debian 13 fixed the flagged SQLite issue. The locally rebuilt Trixie image
applied compatible Debian upgrades, passed isolated non-root API startup,
and scanned at **zero critical and 53 high Debian records** with no listed
fixes for the remaining high records. Its Python packages had zero critical
or high findings in Trivy. The standard workbench install omits optional
third-party judges. The prior environment audit still records seven Python
findings, including the optional LangChain Core high advisory.

The reviewed source file set is suitable for public source publication after
owner approval of the staged tree. The workbench container remains for
trusted local use. Production deployment needs residual-risk review and
access controls. The README's validation and held-out claims were verified
against saved runs. The review, file hashes and proposed publication commands
are recorded in the [security and release review](docs/TASK010B_RELEASE_REVIEW.md#task-011-final-review).
No benchmarks, model downloads or prior QA were repeated. No commit, push or
publication occurred.

## Task 012 — public source release

RAGLab v1.0.0 was published from commit
`17bad78d57d6341fa6b00c25f980a7ea37abb25d`, containing 206 reviewed files.
GitHub recognizes the MIT license and serves the README on `main`.
Hosted CI passed the build, non-root container smoke, lint, formatting,
lockfile and test jobs. The informational dependency audit reported seven
known advisories. The image publishing job was skipped. The release
contains GitHub's generated source archives. The workbench image remains
intended for trusted local use.

[Public repository](https://github.com/sahilsharan12/raglab-evaluation-framework)
· [Hosted CI](https://github.com/sahilsharan12/raglab-evaluation-framework/actions/runs/47114696902)
· [v1.0.0 source release](https://github.com/sahilsharan12/raglab-evaluation-framework/releases/tag/v1.0.0)
