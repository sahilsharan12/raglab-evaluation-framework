# RAGLab code walkthrough

## Start with these files

| Path | Role |
| --- | --- |
| `dashboard.py`, `raglab_app/ui.py` | Streamlit navigation and nine page implementations |
| `raglab_app/api.py`, `contracts.py`, `engine.py`, `catalog.py` | HTTP routes, Pydantic contracts, engine adapter and approved corpora |
| `raglab_app/jobs.py`, `worker.py`, `history.py`, `resources.py` | SQLite job management, experiment child entry point, result reads and system telemetry |
| `src/raglab/__main__.py` | Local CLI for querying TXT documents |
| `src/raglab/config.py`, `schemas.py` | Validated YAML and shared typed data |
| `src/raglab/ingestion/`, `chunking/`, `embeddings/`, `retrieval/`, `generation/` | Individually testable pipeline stages |
| `src/raglab/pipelines/` | Stage composition, architecture registry and arithmetic tool |
| `src/raglab/datasets/`, `evaluation/`, `experiments/` | Versioned case preparation, metrics, comparisons and optimization |
| `configs/default.yaml`, `configs/pipelines/`, `configs/experiments/` | Baseline, individual architecture presets and experiment matrices |
| `scripts/workbench.sh`, `Dockerfile`, `compose.yaml` | Local and container deployment |
| `pyproject.toml`, `uv.lock` | Python 3.12 application, test settings and locked dependency graph |

The app imports the installed `raglab` package. The experiment runner and CLI use the same registry as the app. The core packages do not need a running dashboard. See [the UI operator guide](RAGLAB_CURRENT_UI_EXPLAINED.txt) for what each control means.

## Follow a question all the way through

Bundled inputs in `data/raw/sample/` are plain TXT. GeoAI reads local files and
receipts under `data/raw/geoai/` and `data/manifests/geoai/`, then writes canonical
text, offsets and sidecars under `data/processed/geoai/`. Prepared case, evidence
and scope manifests live under `data/benchmarks/prepared/task005-v1/`.
Comparisons and Optuna use the output directory passed on the command line.
Workbench jobs write below the configured state directory. Native MLflow uses
`runs/task008-mlflow/tracking.db` and its adjacent `artifacts/` directory.
The DVC cache lives under `.dvc/cache/`.

1. `dashboard.py` registers `ui.playground()`. It gathers settings and uses `ui.request()` to POST `/v1/query`.
2. `raglab_app/api.py:create_app()` registers `query()`. FastAPI validates `QueryRequest` and its nested `PipelineRequest` in `contracts.py`. The request must name an allowed corpus and registry architecture. Sizes, overlap, candidate limits and timeout are bounded.
3. `Engine.query()` in `raglab_app/engine.py` takes the shared execution slot. `DataCatalog.retrieval_paths()` resolves local TXT files from fixed corpus entries. GeoAI checks each registered checksum. `Engine._answer()` uses `Engine.spec()` and the comparison runner's `_resolved()` to map configuration and installed model revisions.
4. `create_pipeline()` in `src/raglab/pipelines/registry.py` returns a `RegisteredPipeline`. `index_documents()` uses the dense implementation's processing path and calls the registered index builder.
5. `RegisteredPipeline.query_with_timings()` calls `_retrieve()`. The ordinary dense path runs `_search()`, calls the embedding provider's `encode(..., "query", 1)`, and searches the dense index. `_select_evidence()` filters by any configured threshold and trims results to top-k.
6. `RegisteredPipeline._answer()` calls `generate_grounded()` in `src/raglab/generation/grounded.py`. The generator serializes ranked passages, IDs and parent context as appropriate, checks the context budget and calls `OllamaClient.generate_with_details()` in `src/raglab/utilities/ollama.py`. If context is too large, the registered pipeline drops the lowest-ranked evidence and retries context construction.
7. `_normalize_response()` parses the response and maps returned citation labels to the retrieved chunk IDs. `Engine._answer()` assembles typed `Answer`, `Evidence` and `Provenance` objects. FastAPI serializes them. `ui.result_view()` renders text, citations, scores and timings. A valid citation ID confirms membership in retrieval. Assessing whether the passage supports a claim is a separate evaluation.

## Ingest, chunk, embed and cache

- `raglab.ingestion.pdf.extract_pdf()` runs pypdf layout extraction by page, uses `extracted.normalize()` for NFC and line endings, strips repeated edge lines, and records missing native text and glyph diagnostics. `ingestion.html.extract_html()` captures sections, headings and anchors and can skip generated summaries.
- `raglab.datasets.geoai_corpus.prepare_corpus()` checks rights eligibility and verified receipts, calls `_extract()`, writes canonical TXT, metadata and section JSONL, and hashes the snapshot. Existing text is reused only if its source and sidecar checks still match.
- `raglab.ingestion.text.load_text_documents()` handles UTF-8 files for the normal pipeline. `text_document_id()` hashes the filename and normalized line endings. Cleared input path membership is an app concern, applied before the pipeline.
- `raglab.chunking.fixed.make_chunk()` records original zero-based, end-exclusive character offsets. `strategies.chunk_corpus()` dispatches fixed, recursive, semantic or parent-child chunking. Semantic uses batches of sentence candidates. Parent-child metadata carries the larger context alongside the child offsets.
- `raglab.embeddings.providers.embedding_provider()` selects the model profile or baseline Nomic. `LocalEmbedding.encode()` applies purpose-dependent formatting and batches local Ollama or ONNX computation. ONNX assets are explicit paths in model configuration.
- `DensePipeline.index_documents()` builds content-addressed keys for document, chunk and embedding artifacts. `raglab.utilities.artifacts.ArtifactCache` validates payloads before reusing them and rebuilds corrupt or incompatible entries. Use an immutable embedding revision for persistent embedding/semantic reuse. `RegisteredPipeline._build_index()` holds up to 12 index entries in the supplied in-process pool. The durable vectors can be loaded by a new process to rebuild the in-memory index.

## All 15 architectures

All table entries dispatch through `src/raglab/pipelines/registry.py:RegisteredPipeline._retrieve()`. They take a question plus a previously indexed corpus and return ranked `RetrievalResult` rows and optional advice. The common paths apply top-k and threshold, then `query_with_timings()` calls the grounded generator. The call column lists extra work beyond ordinary final answer generation. Early stopping or missing evidence can reduce it.

| ID | Actual sequence and implementation | Relevant controls and extra calls | Useful starting scenario |
| --- | --- | --- | --- |
| `dense` | `_search("dense")` embeds the query and calls `retrieval/dense.py:DenseIndex.search()` or `local.py:FaissIndex.search()` | Backend, candidates, top-k. One query embedding | Paraphrased questions |
| `sparse` | `_search("sparse")` uses `retrieval/local.py:BM25.search()` | Candidates and top-k. No query embedding | Exact identifiers and terminology |
| `hybrid` | `_search("hybrid")` searches both and applies `local.fuse()` | Dense weight, fusion constant and candidates. One query embedding | Mixed exact and semantic cues |
| `hybrid-rerank` | Hybrid search then `retrieval/rerank.py:cross_encode()` | Candidate count, top-k, local ONNX paths. One reranking pass | Similar-looking candidates |
| `parent-child` | Constructor sets parent-child chunks. Dense search scores children and generation sees canonical parent text | Child size/overlap and parent size/overlap. One query embedding | Short matches that need surrounding text |
| `query-rewrite` | `_decide("rewrite")` then dense search, using the original if the rewrite is empty | One planning call and one query embedding | Ambiguous wording that can be clarified |
| `multi-query` | `_decide("expand")`, deduplicate queries, search dense and `_merge()` by best chunk score | `max_queries` caps searches. One planner | Questions with several useful phrasings |
| `hyde` | `_decide("hyde")` then `_search(..., hypothetical=True)` embeds the hypothetical passage as a document | One planner and one document-style query embedding | Question wording far from document prose |
| `rag-fusion` | Same expansion as multi-query, then `fuse()` rank lists | `max_queries` and candidate limit. One planner | Evidence that ranks consistently across paraphrases |
| `multi-hop` | `_hop()` searches dense, then decides if another subquestion is needed | `max_hops`. Up to one decision and search per additional hop | Compositional questions |
| `corrective` | Dense search, `_decide("assess_retrieval")`, then optional hybrid corrections and fusion | `max_hops` bounds assessments and correction searches | Weak first-pass results |
| `self-reflective` | Dense search and answer, then `_decide("assess_answer")` in `query_with_timings()`, with optional revision | One assessment and at most one additional answer call | Grounding-sensitive questions |
| `adaptive` | `_decide("route")` selects dense, sparse, hybrid, or `_hop()` | One route planner plus route-dependent work | Mixed workloads after measuring routing overhead |
| `agentic` | `_agent()` chooses approved retrieval tools or `calculator.py:calculate()`, fuses evidence, and falls back to hybrid search when needed | `max_hops`, `max_llm_calls`, timeout. Bounded planning and tool calls | Questions that need evidence plus basic arithmetic |
| `graph` | Sparse seeds then `retrieval/local.py:SectionGraph.search()` expands adjacent and shared-term nodes | `max_hops`, candidates. No dense query embedding | Evidence linked across nearby sections |

All planning uses `Decision` schema validation. Check `PipelineConfig` for default limits. Graph, corrective, and reflection are lightweight local implementations.

## Evaluation, optimization and experiment storage

- `datasets.prepared.load_prepared()` checks a split manifest and per-case scope. `write_split()` writes manifest and case files, while `isolated_splits()` groups related questions and passages. Labels stay outside prompts.
- `experiments.dense_benchmark.run_case()` calls the pipeline and records evidence and telemetry. `evaluation.retrieval.ranking_metrics()` measures precision, recall, hit rate, MRR and NDCG. `evaluation.geoai.grouped_span_metrics()` checks exact containment, equivalent spans inside each group and complete evidence across groups.
- `evaluation.comparison.evaluate()` calls `answer_scoring` for normalized exact match, token F1, numerical and abstention checks. It keeps optional embedding cosine similarity and `judges.local_judge()` scores in separate sections. `summarize()` skips N/A observations and reports denominators and latency percentiles.
- `experiments.comparison.run_matrix()` resolves a matrix, locks its output, validates split and compatibility, and journals completed cases through `experiments/checkpoints.py`. `--resume --retry-failed` preserves successful cases and reattempts the failures. Consult `manifest.json`, per-experiment JSONL, failure JSON, and `summary.csv`.
- `experiments.tracking.log_comparison()` writes MLflow parents, children and artifacts to an explicit local SQLite/file store with telemetry disabled. `dvc.yaml` and `scripts/task008_dvc.py` describe corpus, dataset, index, evaluation and local snapshot stages.
- `experiments.optimization.optimize()` uses `suggest()` and `_measure()` for retrieval-only trials. The default objectives maximize evidence-group Recall and MRR and minimize query latency. Optuna keeps the study in SQLite and exports `trials.json`. Tuning never opens held-out cases.
- `raglab_app/jobs.py:Dispatcher` runs one bounded background child with persistent state. `worker.execute()` calls the same comparison/optimizer. `History.evaluation()` in `raglab_app/history.py` exposes approved stored metrics and can export CSV or JSON.
- `scripts/task010b_report.py` derives the numeric held-out summary from the
  frozen run manifest. `History.evaluation()` uses the separate summary for
  the held-out dashboard selection and skips predictions and case failures.
  The published result tables therefore carry sample counts without
  exposing questions, reference answers or evidence text.

## Change and debug the project

| Change | Where to do it |
| --- | --- |
| Embedding model | Edit `dense.embedding`, experiment `embedding`, or the workbench selector. Add new profiles in `embeddings/providers.py` with backend, revision and query/document formatting. |
| Generator | Set `ollama.generation_model` for direct CLI, or use experiment/UI IDs mapped in `generation/models.py`. Keep Ollama tags pinned to an observed digest for reproducibility. |
| Chunk strategy/size/overlap | Edit `dense.chunking`. For a parent-child architecture the constructor overrides the strategy. |
| Top-k and candidates | Edit `dense.top_k` and `pipeline.candidates`. Candidates must cover the requested top-k. |
| Prompt text | Edit the grounded prompt in `generation/grounded.py`. Planner instructions live in `pipelines/registry.py`. Keep untrusted evidence quoted as data. |
| Retrieval threshold | Edit `pipeline.relevance_threshold`. Test it for the architecture's score scale and inspect `_select_evidence()`. |
| Generation parameters | Edit `dense.generation` for temperature, context window, output tokens and thinking. The registry also has wall-clock and call budgets. |
| Missing evidence | Confirm TXT text and offsets, compare Dense and Sparse, then inspect ranking, context truncation and selected chunks. Use a prepared case with known evidence. |
| Slow response | Compare indexing and query timings. Inspect `ExecutionTrace.calls/events` and `GeneratedAnswer.inference` for embedding, planning, reranking, model load and token generation. Run profiling with and without index rebuilds when measuring those costs. |

Run the locked Ruff and pytest checks after code changes. Test the smallest relevant fixture before running a benchmark.

For repeated questions in Python, build the index once and keep the pipeline
instance alive. Each returned evidence row exposes the chunk ID, source, rank
and score. Call `pipeline.retrieve(question)` when investigating retrieval alone.

```python
from pathlib import Path

from raglab.config import load_config
from raglab.pipelines.registry import create_pipeline
from raglab.utilities.ollama import OllamaClient

config = load_config("configs/default.yaml")
with OllamaClient(config.ollama) as client:
    pipeline = create_pipeline(client, config, "dense")
    pipeline.index_documents(sorted(Path("data/raw/sample").glob("*.txt")))
    question = "What is the spatial resolution of Sentinel-2 Band 8?"
    answer, evidence, timings = pipeline.query_with_timings(question)
```
