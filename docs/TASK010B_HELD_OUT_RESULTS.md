# Task 010B frozen held-out comparison

The owner-authorized comparison ran on 2026-12-03 with the original frozen
configuration and implementation fingerprints. Dense and Agentic each
completed all 163 cases, for 326 successful evaluations with zero failed,
unattempted, or timed-out cases. Both used the frozen Qwen 3.5 9B and Nomic
models, top-k 3, 1,000-character chunks, 200 overlap and the original
8,192-token context. Nothing was tuned on this split.

## Retrieval, answer matching and latency

Retrieval and normalized exact match apply to answerable cases. Query P95
applies to all cases, including abstentions. RAGBench shares upstream
material with HotpotQA and is shown separately. GeoAI labels are provisional.

| Dataset | Cases per config | Answerable | Architecture | Evidence-group Recall@3 | MRR | NDCG@3 | Exact match | Token F1 | Query P95 |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GeoAI | 29 | 27 | Dense | 0.963 | 1.000 | 1.000 | 5/27 | 0.510 | 2.589 s |
| GeoAI | 29 | 27 | Agentic | 0.963 | 1.000 | 1.000 | 5/27 | 0.524 | 4.385 s |
| SQuAD 2.0 | 71 | 28 | Dense | 1.000 | 1.000 | 1.000 | 8/28 | 0.550 | 1.749 s |
| SQuAD 2.0 | 71 | 28 | Agentic | 1.000 | 1.000 | 1.000 | 8/28 | 0.550 | 3.735 s |
| HotpotQA | 54 | 54 | Dense | 0.818 | 0.932 | 0.825 | 17/54 | 0.485 | 2.403 s |
| HotpotQA | 54 | 54 | Agentic | 0.796 | 0.889 | 0.783 | 20/54 | 0.513 | 4.391 s |
| RAGBench | 9 | 9 | Dense | 0.944 | 1.000 | 0.957 | 5/9 | 0.581 | 3.036 s |
| RAGBench | 9 | 9 | Agentic | 0.889 | 0.889 | 0.880 | 5/9 | 0.581 | 4.779 s |

Across GeoAI, SQuAD and HotpotQA, equal-weight dataset mean Recall@3
was **0.927 for Dense** and **0.920 for Agentic**. Source MRR was **0.977**
and **0.963**, respectively. P50/P95 across the same 154 questions were
**1.287/2.172 s** for Dense and **2.931/4.370 s** for Agentic. Agentic
produced three more exact matches on HotpotQA. The split behavior differs
from validation, where Agentic had a small retrieval recall lead.

![Dataset-specific evidence-group recall versus query P95](images/held-out-quality-latency.png)

| Architecture | Total model calls across 163 | Mean input/output tokens across 154 | Runner CPU | Runner peak RSS | System GPU VRAM end sample |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense | 163 | 827.0 / 45.0 | 4.55 CPU-s | 65.4 MiB | 8,469 MiB |
| Agentic | 487 | 1,203.5 / 111.8 | 4.78 CPU-s | 69.0 MiB | 8,581 MiB |

Runner CPU and RSS exclude the Ollama server. GPU VRAM was sampled
system-wide at each configuration's end.

## Citations, abstention and numeric matching

Citation IDs were valid on every answer where the deterministic citation
validity metric applied, with denominators of 142 for Dense and 143 for
Agentic across all four datasets. Citation validity records that the
citation points to a retrieved ID. The frozen configuration did not
enable a judge. Semantic correctness, faithfulness and semantic citation
support are N/A. Exact match and F1 are lexical measures.

Both systems correctly abstained on 2/2 GeoAI and 13/43 SQuAD
unanswerable cases. Each falsely abstained on 1/28 SQuAD answerable cases
and 0/27 GeoAI answerable cases. HotpotQA false abstentions were 8/54
for Dense and 7/54 for Agentic. RAGBench had 2/9 for each. On the narrow
numeric matcher, both got 1/1 on GeoAI and 2/2 on HotpotQA. Agentic got
1/1 on RAGBench and Dense had no applicable comparison on that slice.

## Artifacts and access

The local dashboard entry is `task010b-held-out-summary`. Its manifest,
numeric CSV/JSON and charts are in `runs/task010b/held-out-summary/`.
The dashboard exposes aggregates and skips case predictions and failure files.
Original case journals and references stay under the ignored local
held-out run directory. See [reproduction and authorization](REPRODUCIBILITY.md#held-out-gate).

![Local dashboard showing the aggregate-only held-out comparison](images/held-out-evaluation.png)
