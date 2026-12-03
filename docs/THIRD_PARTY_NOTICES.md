# Third-party materials

The dependency lockfile records package versions. Each dependency remains under
its upstream terms. This project does not grant redistribution rights for
third-party corpora, model weights, source documents, or evaluation labels.
The owner's MIT approval applies to original RAGLab code. It leaves
third-party documentation, licensed datasets, papers, models and libraries
under their respective terms.

- SQuAD 2.0 is sourced from the Stanford Question Answering Dataset. See
  [dataset preparation and attribution](../README.md#task-005-benchmark-data).
- HotpotQA and RAGBench derive from separate upstream artifacts. The selected
  RAGBench slice is dependent on HotpotQA. See the local dataset manifests and
  original sources described in the same README section.
- GeoAI sources use per-document terms. See the committed source allowlists and
  the README's [GeoAI acquisition section](../README.md#acquire-the-geoai-documentation-pilot).
  A document accepted for local evaluation may still have redistribution limits.
- Qwen, Gemma, Nomic, MiniLM, BGE, E5 and the MS MARCO reranker are obtained
  separately. Refer to the existing model profiles and acquisition metadata for
  the exact model and upstream revision. No model weights are included.
- Use repository-authored sample content and owner-reviewed, sanitized results
  in release assets. Keep local datasets and evaluation outputs outside Git.
