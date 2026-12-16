# Tracing a RAGLab comparison

[Implementation details](../ARCHITECTURE.md) · [Runbook](../RUNBOOK.md)

```mermaid
flowchart LR
    Corpus[Prepared corpus] --> Split[Chunking]
    Split --> Sparse[BM25]
    Split --> Vector[Embeddings and dense index]
    Sparse --> P[Registered pipeline]
    Vector --> P
    P --> O[Ollama]
    O --> Score[Answer and evidence evaluation]
    Score --> Files[Local run artifacts]
    Files --> Tracking[Optional MLflow logging]
```

The selected pipeline determines which index is queried. FAISS offers inner-product search. Hybrid retrieval combines lexical and dense ranks without requiring comparable raw scores. Extra retrieval and model calls can increase latency.

## One benchmark case

```mermaid
sequenceDiagram
    participant R as Experiment runner
    participant P as Pipeline
    participant I as Index
    participant O as Ollama
    participant E as Evaluator
    R->>P: Question and frozen settings
    P->>I: Retrieve ranked candidates
    I-->>P: Chunks with provenance
    P->>O: Question and selected context
    O-->>P: Generated output
    P-->>R: Answer and retrieval trace
    R->>E: Trace and held-out references
    E-->>R: Retrieval and answer metrics
```

[Scoring](../src/raglab/evaluation/comparison.py) uses references after generation. Keep validation and held-out outputs separate. Report failures and timeouts alongside completed cases. Check [checkpoints](../src/raglab/experiments/checkpoints.py) before resuming interrupted work. A failed request and an intentional abstention have different meanings.

[FastAPI](../raglab_app/api.py) exposes query, comparison and job endpoints. Use loopback and verify model availability before live queries. Review the [release findings](TASK010B_RELEASE_REVIEW.md) before enabling optional judges or distributing containers.
