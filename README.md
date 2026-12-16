# RAGLab Evaluation Framework

How much evidence does a retrieval pipeline find, and how long does it take to answer? RAGLab compares retrieval and generation choices on shared questions, then exposes the results through a local FastAPI and Streamlit workbench.

[Experiment runbook](RUNBOOK.md) · [Architecture](docs/architecture.md) · [Custom PDFs](docs/CUSTOM_CORPUS_GUIDE.md) · [Reproduction](docs/REPRODUCIBILITY.md)

## Held-out results

**326 completed runs** cover two frozen architectures × 163 questions each. Each architecture saw 29 GeoAI, 71 SQuAD 2.0, 54 HotpotQA and 9 RAGBench cases. RAGBench shares material with HotpotQA and is reported separately.

The comparison below excludes RAGBench. Recall is the equal-weight mean of three dataset scores on answerable questions. Query P95 pools all 154 questions per architecture, including abstention cases.

| Architecture | Evidence-group Recall@3 | Query P95 |
| --- | ---: | ---: |
| Dense | 0.927 | 2.172 s |
| Agentic | 0.920 | 4.370 s |

Recall measures the fraction of required evidence groups covered by the top three retrieved chunks. It cannot establish answer correctness. For example, Agentic recorded 20 exact matches on 54 HotpotQA questions versus 17 for Dense. The evaluator also checks token F1, citation IDs and abstention. A valid citation ID alone cannot establish support for a claim.

Both systems used Qwen 3.5 9B, Nomic embeddings, 1,000-character chunks with 200-character overlap and an 8,192-token context. GeoAI labels are provisional. See the [frozen comparison](docs/TASK010B_HELD_OUT_RESULTS.md) for denominators and [validation results](docs/TASK010_VALIDATION_RESULTS.md) for the separate 15-architecture run.

![Held-out retrieval quality and latency](docs/images/held-out-quality-latency.png)

## Implementation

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

- [15 registered pipelines](src/raglab/pipelines/registry.py) include dense, BM25, hybrid reciprocal rank fusion and bounded agentic retrieval.
- [Six embedding profiles](src/raglab/embeddings/providers.py) and [four chunking strategies](src/raglab/chunking/strategies.py) let experiments vary representation and context boundaries.
- [Local experiment operations](RUNBOOK.md#task-008-local-experiment-operations) cover MLflow tracking and DVC. Prometheus configuration is included. Check the release caveats before enabling integrations.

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

[Run a benchmark](RUNBOOK.md#run-a-benchmark) · [Start the workbench](RUNBOOK.md#local-research-workbench) · [API example](RUNBOOK.md#api-example) · [Code walkthrough](docs/CODE_WALKTHROUGH.md)

## Demo

**Live demo: Coming soon**

[Playground screenshot](docs/images/playground.png) · [Evaluation view](docs/images/validation-evaluation.png) · [Recording guide](docs/assets/README.md)

## Release security

Use the workbench on trusted local loopback. The standard install and
container omit the optional third-party judges. Their dependencies have
unresolved advisories and live telemetry remains unverified. See the
[security review](docs/TASK010B_RELEASE_REVIEW.md#task-011-final-review)
before distributing or deploying the image.

## License

Original RAGLab code uses the [MIT license](LICENSE). The
[third-party notices](docs/THIRD_PARTY_NOTICES.md) describe separate upstream terms.

[Sahil Sharan](https://github.com/sahilsharan12) · [LinkedIn](https://linkedin.com/in/sahil-sharan7101) · [Email](mailto:sahilsharan7101@gmail.com)
