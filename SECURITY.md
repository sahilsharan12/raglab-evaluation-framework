# Security

RAGLab's workbench is designed for a trusted single user on loopback. A public
service would require authentication, authorization, isolation and network
controls. Keep FastAPI, Streamlit, MLflow and Ollama bound to local interfaces.
Treat corpus text and model output as untrusted data.

Report suspected vulnerabilities privately to the repository owner using an
existing private channel. Include the affected version, the relevant component
and enough detail for the maintainer to verify the report. Keep credentials,
documents and benchmark labels out of reports.

Before sharing a release, review the Git index, history and artifact list for
credentials, private sources and licensed content. The Docker image excludes raw
corpora, model weights, runs and local secrets. Keep RAGAS and DeepEval live
integrations disabled while third-party telemetry concerns remain unresolved.

Task 010 reviewed the untracked release candidate, Git exclusions, Docker
context and CI configuration. The local pattern scan found no credential or
private checkout-path matches among Git-visible text files. The cached image
passed the network-isolated, non-root application import check. The hosted
dependency audit and container workflow have yet to run.

Task 010B completed the local Python dependency audit, updated the release
lock and repeated the audit. Seven advisories remain, including a high
finding in the optional LangChain Core 0.3 line. The patched versions and
remaining findings are in the [release review](docs/TASK010B_RELEASE_REVIEW.md).

The Task 010B Bookworm scan reported two critical Debian OS findings.
Task 011 replaced that base with patched Debian 13 and the scan recorded
zero critical and 53 high Debian records. Review the high findings before
approving a public image. Keep the optional
judge extra out of deployment while its advisory and telemetry concerns
remain unresolved.

Task 011 reviewed the final source candidate separately from the runtime
image. The ordinary install omits the optional judges. Keep DVC caches and
SQLite databases under the local operator's control, and review residual
image findings before any deployment. See the
[Task 011 review](docs/TASK010B_RELEASE_REVIEW.md#task-011-final-review).
