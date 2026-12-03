# Task 010 validation and release record

The architecture comparison uses Nomic, Qwen 3.5 9B, top-k 3, fixed chunks of
1,000 characters with 200 overlap, an 8,192-token context, temperature zero,
and up to 512 output tokens. Parent-child uses its required parent context.
Multi-step methods use the configured decision, search and call budgets.
Dataset scopes are independent per case. Four prepared validation manifests
were selected. GeoAI, SQuAD and HotpotQA enter the selection criterion as
equal-weight dataset means. RAGBench is reported separately due to its HotpotQA
dependency. Evidence-group Recall takes priority, with MRR as the tie-breaker.
Then compare P95 on the same independent cases for an alternative within
0.02 of the best on both primary metrics.

Corpus, dataset and model fingerprints go in the local run manifests.
`runs/task010/input-checksums.txt`, `model-digests.json`, `runtime.txt`, and
`selection-protocol.txt` preserve the pre-run record. Generation uses
temperature zero with no explicit seed parameter. Optuna uses seed 19.

Reference-based scores use the prepared validation split only. Deterministic
retrieval and answer measures are reported separately from embedding similarity,
heuristic abstention detection, and native judge outputs. The native judge is
uncalibrated and the GeoAI labels are provisional. RAGAS and DeepEval were kept
out of live execution because the telemetry concern remains unresolved.
Llama was deferred. Unknown values appear as N/A.

The architecture and generation runners keep per-case checkpoints and JSONL
predictions, as well as per-configuration failure records. Embedding and
chunking use retrieval-only measurements and keep no generated answers.
The report exports per-dataset CSV/JSON with denominators and 300 DPI PNG charts
under `runs/task010/report/`. Raw predictions and label files remain local.

## Dense baseline

The Dense baseline completed all 64 validation cases. Evidence-group Recall@3,
source MRR and normalized exact match use answerable cases. Query P95 uses all
successful cases in each dataset, including abstention questions.

| Dataset | Successful | Answerable | Evidence-group Recall@3 | Source MRR | Exact match | Query P95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GeoAI | 11 | 9 | 1.000 | 1.000 | 2/9 | 2.277 s |
| SQuAD 2.0 | 29 | 17 | 1.000 | 1.000 | 3/17 | 1.698 s |
| HotpotQA | 21 | 21 | 0.889 | 0.976 | 5/21 | 1.721 s |
| RAGBench | 3 | 3 | 1.000 | 1.000 | 0/3 | 1.754 s |

Across GeoAI, SQuAD and HotpotQA, the equal-weight dataset means were 0.963
for evidence-group Recall@3 and 0.992 for MRR. Query P95 across those 61
cases was 1.831 s. Each dataset retains its own quality and abstention scores.

## Matched architecture comparison

All 15 configurations completed the same 64 validation questions, yielding
960 successful records with zero failures, timeouts or unattempted cases.
The architecture run started around 15:57 IST and finished around 16:40 IST.
The comparison used 1,622 generation and planning calls in total.

Recall and MRR below give equal weight to GeoAI, SQuAD 2.0 and HotpotQA,
whose answerable denominators are 9, 17 and 21. Latency percentiles and
generation call means include all 61 cases from those three datasets.
The three dependent RAGBench questions are covered in every run and
reported separately in the per-dataset exports.

| Architecture | Evidence-group Recall@3 | Source MRR | P50 (s) | P95 (s) | Mean LLM calls | Mean output tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Agentic | 0.968 | 0.992 | 2.703 | 4.076 | 2.97 | 110.1 |
| Corrective | 0.963 | 0.992 | 3.694 | 6.178 | 2.00 | 158.5 |
| Dense | 0.963 | 0.992 | 1.252 | 1.831 | 1.00 | 42.6 |
| Multi-hop | 0.963 | 0.992 | 3.666 | 5.526 | 2.00 | 153.5 |
| Multi-query | 0.963 | 0.992 | 3.620 | 4.914 | 2.00 | 157.0 |
| Self-reflective | 0.963 | 0.992 | 3.758 | 5.822 | 2.38 | 161.8 |
| RAG Fusion | 0.955 | 0.976 | 3.595 | 4.820 | 2.00 | 157.6 |
| Query rewriting | 0.947 | 0.992 | 1.890 | 3.971 | 2.00 | 68.4 |
| Adaptive | 0.939 | 0.984 | 3.719 | 5.255 | 2.00 | 164.9 |
| Hybrid | 0.939 | 0.984 | 1.371 | 1.942 | 1.00 | 41.4 |
| Hybrid rerank | 0.939 | 0.984 | 1.647 | 2.754 | 1.00 | 43.0 |
| Parent-child | 0.926 | 0.992 | 1.526 | 2.532 | 1.00 | 46.4 |
| Sparse BM25 | 0.914 | 0.966 | 1.287 | 1.919 | 1.00 | 41.6 |
| HyDE | 0.910 | 0.960 | 3.225 | 4.700 | 2.00 | 140.0 |
| Lightweight GraphRAG | 0.887 | 0.960 | 1.138 | 1.982 | 1.00 | 42.0 |

![Evidence-group recall by architecture and dataset, with answerable denominators](images/validation-architecture-recall.png)

The architecture manifest records resolved models and parameters, per-dataset
answer and retrieval scores, process CPU seconds, cumulative process peak RSS,
and a point-in-time GPU sample where available. RSS is a process high-water mark
over sequential configurations. The GPU sample reflects the system at the end
of a configuration. Architecture-level faithfulness and citation support are
N/A because live judgment was reserved for the separate generation comparison.

## Frozen finalists

Agentic RAG had the highest observed evidence-group Recall under the
prespecified rule. Dense RAG is the original baseline and the efficient
alternative. Its Recall and MRR are within 0.02 of Agentic and its matched query
P95 is 2.245 s lower. Both use Nomic, Qwen 3.5 9B, top-k 3, fixed 1,000-character
chunks with 200 overlap, and the shared context and generation settings above.
Agentic uses the two-hop tool planner with 12 retrieval candidates and the shared
execution limits. The freeze binds both resolved configuration fingerprints to
the validation manifest and implementation fingerprint.

The exact execution command is in [Held-out gate](REPRODUCIBILITY.md#held-out-gate).
It requires owner authorization and uses two unique configurations against the
163 held-out cases. No held-out evaluation has run.

## Embeddings and chunking

Both stages used Dense retrieval without generation and the same prepared
scopes as the architecture benchmark. Recall denominators are 9 GeoAI,
17 SQuAD, 21 HotpotQA and 3 RAGBench answerable cases wherever the configuration
completed the dataset. Retrieval P95 excludes indexing and uses all completed
cases across GeoAI, SQuAD and HotpotQA. MiniLM's P95 covers SQuAD and HotpotQA
only because its 11 GeoAI cases failed. The vector counts measure in-memory
vector bytes and exclude metadata and filesystem overhead.

| Embedding profile | Successes / 64 | GeoAI Recall@3 | SQuAD Recall@3 | HotpotQA Recall@3 | Retrieval P95 (ms) | Index P50 (ms) | Embedding P50 (ms) | Vector KiB P50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Nomic | 64 | 1.000 | 1.000 | 0.889 | 16.1 | 5.5 | 0.0 | 18 |
| all-MiniLM-L6-v2 | 53 | N/A | 1.000 | 0.825 | 35.7 | 26.0 | 19.8 | 6 |
| BGE-small-en-v1.5 | 64 | 1.000 | 1.000 | 0.865 | 20.8 | 461.3 | 451.0 | 9 |
| BGE-base-en-v1.5 | 64 | 1.000 | 1.000 | 0.865 | 61.9 | 1,344.2 | 1,334.2 | 18 |
| E5-base-v2 | 64 | 0.889 | 1.000 | 0.865 | 54.9 | 1,303.2 | 1,297.8 | 18 |
| BGE-M3 | 64 | 1.000 | 1.000 | 0.865 | 36.7 | 87.3 | 70.7 | 24 |

The five complete profiles observed 59 index operations each on those three
datasets. MiniLM observed 49. Ollama returned 11 HTTP 400 responses during
the failed batch. A one-case diagnostic against the unchanged MiniLM
configuration confirmed an input exceeding its context length. The fixed
chunking protocol was preserved and the failed cases remain in the coverage
record.

Task 010B measured the publisher's WordPiece tokenizer with truncation
disabled. The original character chunks reached 425 tokens in GeoAI, and
all 11 GeoAI cases included an input over 256 tokens. Ollama advertised
512 as the model architecture's context length and logged 256 as the
active embedding slot. The corrected MiniLM-only preset uses 224-character
recursive chunks with 56-character overlap. Its largest measured input
was 132 tokens across all four validation datasets. The original records
remain the matched fixed-chunk comparison. The compact preset changes the
retrieval units and is a separately versioned validation experiment.
[Pinned MiniLM tokenizer](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/ca2c6b84644f6c2f4b7c879851ad9d364ae375f6/tokenizer.json)
All six returned Recall@3 of 1.000 on the separate three-case RAGBench slice.
Nomic reused persisted vectors. Its zero measured embedding time reflects
actual cache reuse during these index operations. Cache state and CPU/Ollama
backends vary across profiles. Index timings describe the observed run and
cannot establish cold embedding throughput.

| Chunking | Successes / 64 | GeoAI Recall@3 | SQuAD Recall@3 | HotpotQA Recall@3 | Retrieval P95 (ms) | Index P50 (ms) | Chunks P50 | Mean chunk chars |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed | 64 | 1.000 | 1.000 | 0.889 | 16.1 | 5.5 | 3 | 663 |
| Recursive | 64 | 0.889 | 1.000 | 0.889 | 17.5 | 57.3 | 3 | 652 |
| Semantic | 64 | 0.889 | 1.000 | 0.889 | 17.7 | 205.5 | 3 | 630 |
| Parent-child | 64 | 0.889 | 1.000 | 0.889 | 15.3 | 4.9 | 3 | 652 |

All four completed every question, reached Recall@3 of 1.000 on the separate
RAGBench slice, and had median selected context of 1,075 characters across
the other datasets. Median vector storage was 18 KiB per observed index.
Fixed used the existing Nomic retrieval results after its configuration
fingerprint, dataset identities and case IDs matched. Precision, source MRR,
NDCG, hit rate, exact spans, complete evidence coverage, and process RSS are
in the per-dataset exports.

## Matched generation comparison

Qwen 3.5 9B and Gemma 3 4B each completed 8/8 cases with identical ordered
retrieved chunk IDs for all eight. The two stable cases per dataset were
selected before execution. The table describes the same six cases from
GeoAI, SQuAD and HotpotQA. The two RAGBench cases are available separately.
Each generator received the same prompt instructions. Qwen judged both
models locally. Every case returned a judge response, and denominators differ
because some dimensions were inapplicable or omitted by the judge.

| Measure | Qwen 3.5 9B | Gemma 3 4B |
| --- | ---: | ---: |
| Normalized exact match | 1/5 | 0/5 |
| Token F1 | 0.416 (n=5) | 0.209 (n=5) |
| Embedding similarity | 0.808 (n=5) | 0.731 (n=5) |
| Native judge correctness | 3/3 | 2/2 |
| Native judge relevance | 4/4 | 3/4 |
| Native judge faithfulness | 1.000 (n=4) | 0.750 (n=4) |
| Native judge citation support | 3/3 | 2/2 |
| Citation ID validity | 1.000 (n=6) | 1.000 (n=6) |
| Numerical correctness | N/A (n=0) | N/A (n=0) |
| Abstention on the single unanswerable case | 1/1 | 0/1 |
| Mean input / output tokens | 1,024.5 / 41.2 | 1,065.8 / 52.0 |
| Mean final-answer tokens/s | 54.0 | 111.9 |
| Mean generation wall time | 1.811 s | 2.292 s |
| Query P50 / P95 | 1.420 s / 3.577 s | 0.982 s / 6.788 s |

Gemma decoded tokens faster and had a lower median on this subset. Its
measured tail includes model loading. The query and token figures describe
answer generation, and the judge traces are stored separately. This small
comparison uses provisional GeoAI labels and an uncalibrated judge. The
semantic correctness denominators cover different cases, so the judge
fractions do not establish a model ranking.

## Optuna retrieval tuning

The local `task008-validation` study in `runs/task010/optuna/study.db`
completed ten trials in about 52 seconds including setup. Each evaluated the
same 25 answerable validation cases, with 9 GeoAI and 16 SQuAD cases. The
objectives weight the two datasets equally and exclude indexing from mean query
latency. The study made zero generation calls. Durations below come from the
SQLite trial timestamps.

| Trial | Configuration | Evidence-group Recall | MRR | Mean retrieval (ms) | Trial wall (s) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | Hybrid | 0.542 | 1.000 | 18.24 | 4.56 |
| 1 | Dense | 0.778 | 1.000 | 14.25 | 3.63 |
| 2 | Hybrid | 1.000 | 1.000 | 14.50 | 3.71 |
| 3 | Hybrid rerank | 0.913 | 0.969 | 350.87 | 8.86 |
| 4 | Hybrid | 1.000 | 1.000 | 15.73 | 2.62 |
| 5 | Dense | 1.000 | 1.000 | 14.85 | 3.36 |
| 6 | Hybrid rerank | 0.566 | 0.566 | 200.99 | 6.45 |
| 7 | Hybrid rerank | 0.826 | 0.826 | 341.73 | 8.54 |
| 8 | Dense | 0.944 | 1.000 | 15.58 | 4.49 |
| 9 | Dense | 1.000 | 1.000 | 14.99 | 3.70 |

Trials 1 and 2 were the observed Pareto front. Trial 2 had the highest
observed quality and the lowest observed mean retrieval latency among the
four trials with Recall and MRR both 1.000. It used hybrid retrieval with
top-k 4, 533-character chunks and 142 overlap, fusion constant 75, dense
weight 0.5540, and relevance threshold 0.01538. Trial 1 was 0.25 ms faster
on this run, with substantially lower Recall. The small latency difference
has no repeat-measurement uncertainty estimate. These trials use a different
cohort from the architecture matrix. They did not enter finalist selection.
Exact parameters, dataset identities and objective histories are in
`runs/task010/optuna/trials.json` and the Pareto YAML exports.

## Sentinel-2 query profiling

The earlier dashboard observation reported **6.553 s**, one LLM call and
29 output tokens. The phase breakdown for that request was unavailable.
A bounded reproduction used the three bundled TXT sources, Dense retrieval
and the existing Qwen/Nomic models. Every repetition returned one valid
citation with 785 input tokens, 29 output tokens and 1,254 context characters.

The initial index built in 44.3 ms with one embedding batch. Rebuilding
in the same process took 2.8 ms and hit the in-memory index pool. The
first query ran with Qwen absent from the resident model list. The following
queries began with Qwen listed and Nomic absent. The query embedding and
answer phases had to load runners again. Ollama logged three loaded runners
and repeated loads while Gemma and BGE-M3 were resident.

| Sample | Pipeline wall (ms) | Query embedding (ms) | Qwen load (ms) | Prompt evaluation (ms) | Token decoding (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cold Qwen, resident Nomic | 4,423 | 13.3 | 3,481 | 354 | 552 |
| Frequent model switching, repeat 1 | 10,250 | 1,151 | 8,232 | 336 | 508 |
| Frequent model switching, repeat 2 | 10,390 | 5,887 | 3,591 | 350 | 540 |
| Cold Nomic, resident Qwen | 1,570 | 878.0 | 1.1 | 110 | 559 |
| Qwen and Nomic resident, repeat 1 | 719 | 18.5 | 1.3 | 98 | 571 |
| Qwen and Nomic resident, repeat 2 | 650 | 9.5 | 0.9 | 90 | 535 |

Model loading was the largest measured cost in the contended observations.
After Gemma and BGE-M3 expired naturally, Qwen stayed resident. The first
query loaded Nomic. Both models stayed resident for the last two repeats,
where token decoding was the largest measured cost. The second profiling
process built its index in 3.6 ms from cached vectors with zero embedding
calls. A same-process rebuild took 3.1 ms and hit the in-memory index pool.
Context construction and response parsing share the generation wall timer
with Ollama transport. They have no separate timers.

A separate warm localhost FastAPI request measured 744 ms from the client
and 674 ms inside the pipeline. Their 70 ms difference covers the workbench
wrapper and HTTP transport, including model inventory, index access and
serialization. The browser smoke checked the rendered answer and citation.
Dashboard rendering overhead was not separately measured.

The measured priorities are stable residency for commonly paired models and
retaining the existing vector and index caches. Persistent indexes could
help larger corpora after measuring actual rebuild cost there. A response
cache would help repeated questions. Context and prompt reductions, top-k,
and routing trade coverage for compute and should be compared on validation
before deployment. Streaming can improve perceived wait time. No model
weight changes were made.

### Task 010B corrected MiniLM cohort

The separately versioned compact MiniLM preset completed 64/64 cases with
zero failures. The original fixed-chunk MiniLM result remains 53/64.
The table compares evidence-group Recall@3 on the applicable answerable
cases. The compact preset traded evidence coverage for model compatibility.

| Dataset | Answerable | Original fixed MiniLM | Compact MiniLM |
| --- | ---: | ---: | ---: |
| GeoAI | 9 | N/A (11 case failures) | 0.667 |
| SQuAD 2.0 | 17 | 1.000 | 1.000 |
| HotpotQA | 21 | 0.825 | 0.450 |
| RAGBench | 3 | 1.000 | 0.583 |

The corrected result is descriptive. It changes retrieval units and is
separate from the six-way fixed-chunk comparison and held-out finalist run.

### Task 010B Llama integration

Ollama resumed the existing layers and verified the completed
`llama3.1:8b` Q4_K_M model. The installed digest is
`46e0c10c039e019119339687c3c1757cc81b9da49709a3b3924863ba87ca666e`.
The one-case development smoke returned the structured `08:30` answer
with a valid citation to the operating-hours passage. Ollama reported
5,951,214,059 bytes of resident VRAM for Llama immediately after the smoke.

Llama completed the same eight validation cases, and ordered retrieved
chunk IDs exactly matched Qwen and Gemma in all eight. Across the six GeoAI,
SQuAD and HotpotQA questions, exact match was 3/5 answerable cases and mean
token F1 was 0.714 (n=5). Citation ID validity was 1.000 (n=6). The native
judge returned 1.000 faithfulness on the two applicable cases and 1/1
semantic citation support. Llama missed the single unanswerable case and
falsely abstained once among five answerable cases. Query P50/P95 were
0.723/1.014 s on the six cases. RAGBench token F1 was 0.607 (n=2) and is
reported separately. These small-sample measurements use the uncalibrated
Qwen judge and do not change the original held-out finalists.
