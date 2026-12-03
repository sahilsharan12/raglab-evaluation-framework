# Proposed RAGLab v1.0.0

RAGLab is a local research framework for comparing retrieval and generation
choices on shared corpora. The proposed release includes the full registry,
typed API, dashboard, reproducible local experiments and self-service guides.

See [Task 010 results](TASK010_VALIDATION_RESULTS.md) for the actual validation
coverage and [reproduction](REPRODUCIBILITY.md) for commands. The release
candidate is local. Publication requires owner review of the staged tree,
residual security findings, and release assets. Hosted CI and image publication
remain separately gated.

Validation completed all 15 architectures and four chunking strategies on
64 questions each. Five embeddings completed all cases. MiniLM could not
embed the fixed GeoAI chunks on 11 cases. Qwen and Gemma each completed the
same eight generation cases. Ten retrieval-only Optuna trials completed.
Dense and Agentic are the frozen validation finalists. See the
[results and limitations](TASK010_VALIDATION_RESULTS.md).

Task 010B completed 326/326 frozen held-out evaluations. The compact MiniLM
preset separately completed 64/64 cases. See the [held-out report](TASK010B_HELD_OUT_RESULTS.md)
and [release review](TASK010B_RELEASE_REVIEW.md) for results, security findings,
and proposed publication commands.

Original project code uses the owner-approved [MIT license](../LICENSE).
Third-party terms still govern upstream material. This is a source release candidate. The standard install excludes the
optional third-party judges. Container production deployment remains
pending separate security review and hardening.
