# Architecture

RAGLab uses a src-layout package with independently testable stages. The foundation provides validated YAML loading in `raglab.config`, Pydantic records in `raglab.schemas`, and the synchronous Ollama adapter in `raglab.utilities.ollama`.

| Module | Responsibility |
| --- | --- |
| ingestion | Load source content into documents |
| chunking | Split documents and retain source identifiers |
| embeddings | Convert text into vectors |
| retrieval | Rank chunks for a query |
| generation | Generate answers from retrieved context |
| pipelines | Compose stages into named RAG configurations |
| evaluation | Score benchmark cases and aggregate results |
| experiments | Run and compare named configurations |
| utilities | Shared infrastructure, including HTTP adapters |

The 15 registered configurations share documents, chunks, ranked retrieval results, grounded answers, and per-case benchmark records. Retrieval ranks are one-based and benchmark latency is recorded in milliseconds. The pipeline settings select an architecture and its execution limits.

## Dense baseline

`DensePipeline.index_documents()` loads UTF-8 text, deduplicates canonical paths, chunks by character offsets, and builds a normalized in-memory NumPy index using batched Nomic document embeddings. Document IDs hash the filename and UTF-8 text with normalized line endings, so copies in different checkout roots have the same ID. Duplicate IDs retain the first input source. Chunk IDs combine the document ID with zero-based, end-exclusive offsets into the original decoded text. Chunk IDs can change if source line endings change. Chunks retain source metadata.

Queries embed only the question, rank by cosine similarity, and break ties by insertion order. Nonempty indexes require finite vectors with matching dimensions and nonzero norms. The generator sends ranked evidence as JSON with source and chunk references, checks the context budget before generation, and returns citations and available Ollama timing and token counts. An empty index returns an abstention without model calls.

Generation accepts JSON, fenced JSON, and plain text and validates model citations against retrieved chunk IDs. The original response is retained alongside the extracted answer. The benchmark runner builds a single index, records query-stage wall times separately from indexing and Ollama-reported inference statistics, and atomically writes JSONL records.

## GeoAI corpus preparation

The offline ingestion path verifies acquisition receipts and applies the rights gate before opening source files for extraction. HTML sections and PDF pages map to canonical TXT offsets in a sidecar. The processed ID uses the same function as TXT ingestion, allowing dense retrieval results to join back to the source, section anchors, or PDF page numbers.

The [custom corpus guide](docs/CUSTOM_CORPUS_GUIDE.md) uses the same PDF
extractor to produce TXT and page maps for private collections. Those
collections can use the CLI directly. The workbench's fixed catalog governs
which sources and metadata are served over its API.

## Registered pipelines

The typed pipeline interface exposes indexing, retrieval, queries, and timed queries. The registry reuses the dense document and chunk cache, shares bounded in-memory indexes across sequential configurations, and uses the existing grounded generation component. Query and index traces record model usage, cache hits, candidate counts, and architecture-specific actions. The standalone DensePipeline API remains available.

Completed comparisons publish manifests and per-dataset aggregates beside
case journals. The workbench loads development and allowlisted validation
runs. It verifies split metadata before opening predictions. CSV exports
contain aggregate metrics for retrieval-only runs and case rows for runs
with saved predictions.

The Task 010B held-out dashboard entry reads a separate numeric summary
produced by `scripts/task010b_report.py`. It has a distinct held-out label
and aggregate exports. The history reader skips all case and failure files
for this entry. Regular workbench jobs still reject held-out datasets.

NumPy cosine is the reference dense backend. FAISS CPU uses a flat inner-product index over normalized vectors. BM25 builds an inverted index, and RRF combines ranked lists. Hybrid reranking passes joint query and passage inputs through a locally configured ONNX cross-encoder. Parent-child retrieval scores child chunks and exposes canonical parent context with offsets in generation. The lightweight graph connects adjacent source spans and chunks sharing rare terms, with typed provenance in its traversal trace.

Query rewriting, multi-query, HyDE, RAG Fusion, and multi-hop use bounded structured LLM decisions. HyDE's generated passage supplies an embedding only. Corrective and self-reflective modes use local evidence assessments. Adaptive routing chooses a search route and records why. Agentic execution accepts only dense, sparse, or hybrid search and a bounded AST arithmetic evaluator. The evaluator and benchmark labels stay outside all pipeline prompts.

## Local workbench

`raglab_app.api:create_app` exposes typed query, comparison, experiment, dataset,
and system interfaces. The Streamlit client reads those same interfaces.
`raglab_app.engine` translates allowlisted settings into registered pipeline
configurations. The comparison runner and Optuna optimizer continue to own
execution, evaluation, and checkpoints.

The API keeps job state in SQLite and claims one job at a time. A shared
execution slot limits concurrent inference across interactive requests and
background work. A fixed worker command receives a validated job ID.
Cancellation interrupts the child and preserves atomic checkpoints for resume.
Each job has a wall-clock budget and job-specific execution limits.

The catalog and history readers validate artifact containment and expose
approved development and validation artifacts. Frozen held-out runs are rejected
before predictions are opened. Model and corpus access uses registered IDs.
The same local-only endpoint boundaries apply to native execution and Linux
host-networked Compose. The API emits structured request and job metadata and
Prometheus counters and gauges. Streamlit displays missing device telemetry as
N/A. The native MLflow server opens the existing local tracking store with
telemetry disabled. New workbench jobs write to their own SQLite journal and
experiment directories.

## Operating and modifying the framework

See the [code walkthrough](docs/CODE_WALKTHROUGH.md) for the live request path,
registered architecture dispatch, evaluation functions and modification points.
The [custom PDF guide](docs/CUSTOM_CORPUS_GUIDE.md) shows existing extractor
reuse and documents the extension needed for a dedicated app corpus.
