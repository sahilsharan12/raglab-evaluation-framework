# Task 010B release review

The release candidate remains local. The repository has no commits, staged
files, or configured remote. Prepared datasets, held-out labels, predictions,
model weights, caches, local databases and logs stay outside the release tree.

## Dependency audit

The first scan used pip-audit 2.9.0 against the installed Python 3.12
environment from the Task 010 lock. The scanner found 78 advisories across
12 packages. A public GitHub Advisory Database lookup for the affected
versions classified 36 of those records.

| Severity | Records |
| --- | ---: |
| Critical | 7 |
| High | 13 |
| Medium | 11 |
| Low | 5 |
| Unclassified by the lookup | 42 |

Critical advisories affected MLflow and Pillow. High advisories also affected
Cryptography, LangChain Core and PyArrow. The MLflow scan included findings
without a published fixed version. The installed LangChain Core 0.3 branch is
part of the optional judge stack. The cited fixes move to LangChain Core 1.x
and need an adapter compatibility review. RAGAS and DiskCache also had
advisories without a listed fix. Original scanner records and patched-version
lists are local under `runs/task010b/security/`. Published severity describes
the advisory, and exploitability depends on which features a deployment exposes.

The release lock updates MLflow to 3.18.0, Streamlit to 1.68.0, Cryptography
to 50.0.2, Pillow to 13.0.0, PyArrow to 26.0.1 and AsyncSSH to 2.24.2.
The installed release environment was re-audited by explicit Python 3.12
site-packages path. It returned seven findings across six packages, down
from 78. None of the seven matched a critical advisory in the severity lookup.

| Package | Installed | Severity | Advisory | Published fix |
| --- | --- | --- | --- | --- |
| DiskCache | 5.6.3 | Medium | PYSEC-2026-2447 | None listed |
| LangChain | 0.3.30 | Medium | PYSEC-2026-2192 | 1.3.9 |
| LangChain Core | 0.3.86 | High | PYSEC-2026-2193 | 1.2.22 |
| LangChain Core | 0.3.86 | Low | PYSEC-2026-2562 | 1.2.11 |
| LangChain OpenAI | 0.3.35 | Low | PYSEC-2026-76 | 1.1.14 |
| LangChain Text Splitters | 0.3.11 | Medium | PYSEC-2026-77 | 1.1.2 |
| RAGAS | 0.3.7 | Low | PYSEC-2026-3046 | None listed |

The LangChain fixes require a major-version migration of the optional
judge stack. The standard Docker build excludes the judges extra.
The original and release locks are kept separately from benchmark outputs.

## Container audit

Trivy scanned the original image and the rebuilt release image after compatible
Debian upgrades. Counts below are scanner records. The final image ID matches
the saved build and scan metadata.

| Scope | Original critical / high | Release critical / high |
| --- | ---: | ---: |
| Debian OS packages | 9 / 126 | 2 / 86 |
| Python packages in the image | 22 / 74 | 0 / 0 |

The two critical OS findings are `CVE-2025-7458` in `libsqlite3-0` and
`CVE-2023-45853` in `zlib1g`. The captured scan listed no fixed Debian version
for either or for the 86 high OS records. This is a scanner finding count.
The patched image passed a network-isolated, non-root health check. Scanner
JSON, tool version, and build and health logs are under
`runs/task010b/security/`. The image remains a local release candidate
pending owner review of these findings.

## Optional judges

The existing adapter sets opt-outs before importing each framework and sends
its prompts through the local Ollama client. The installed RAGAS version
supports `RAGAS_DO_NOT_TRACK=true`. DeepEval documents
`DEEPEVAL_TELEMETRY_OPT_OUT=1`. Mocked transport tests cover both adapters.
Live evaluation remains deferred while end-to-end network containment and
the optional judge dependency findings are unresolved.
[DeepEval privacy documentation](https://deepeval.com/docs/data-privacy)

## Runtime latency

The host Ollama configuration logged a five-minute keep-alive, automatic
loaded-model limits and one parallel request per model. Task 010 measured
4.423 s with cold Qwen, 0.650–0.719 s with Qwen and Nomic resident, and
over 10 s when models reloaded under contention. The retrieval pipeline
already reuses persisted embedding vectors and in-process indexes. Keep
GPU-heavy stages sequential on this host. A longer keep-alive can retain
models when capacity permits and can also increase contention. The Task
010B frozen comparison used the original operational settings.

## Task 011 final review

### Applicability and fixes

- **SQLite CVE-2025-7458.** The Bookworm image includes `libsqlite3-0`
  `3.40.1-2+deb12u2`. The issue requires arbitrary SQL execution. RAGLab
  uses SQLite for jobs, tracking and optimization with application-generated
  statements and no public SQL endpoint. Debian lists Bookworm as vulnerable
  with no Debian security advisory planned for this issue. Trixie is fixed.
  [Debian SQLite advisory](https://security-tracker.debian.org/tracker/CVE-2025-7458)
- **MiniZip CVE-2023-45853.** Trivy attributed this to Bookworm `zlib1g`
  `1:1.2.13.dfsg-1+deb12u1`. Debian explains that the vulnerable contrib
  MiniZip code is outside the Bookworm zlib build. The finding remains in the
  saved scan. Trixie lists the zlib issue fixed. Keep archive handling scoped
  to trusted local inputs.
  [Debian MiniZip advisory](https://security-tracker.debian.org/tracker/CVE-2023-45853)
- **Debian high findings.** The 86 Bookworm records cover 22 binary package
  names, including 56 repeated records across four Kerberos binaries and six
  SQLite records. Kerberos functionality is not explicitly exposed by RAGLab.
  SQLite is used locally. Treat the rest as image package exposure, with
  per-CVE exploitability unverified. The original scanner lists no Bookworm
  fix for these 86 records. The complete package/CVE/version inventory is
  `runs/task011/bookworm-findings.csv`.
- **LangChain Core CVE-2026-34070.** The vulnerable API loads file paths from
  untrusted prompt configuration. The workbench does not expose this loader.
  The optional RAGAS adapter imports output types and constructs its own
  evaluation inputs. The fix is LangChain Core 1.2.22, outside the supported
  judge lock's 0.x constraint. A judge migration needs adapter and version
  validation. Standard workbench setup and Docker exclude this extra.
  [Maintainer advisory](https://github.com/langchain-ai/langchain/security/advisories/GHSA-qh6h-p6c9-ff54)
- **Other Python findings.** The earlier table records available versions.
  CVE aliases, in table order, are CVE-2025-69872, CVE-2026-55443,
  CVE-2026-34070, CVE-2026-26013, CVE-2026-41488, CVE-2026-41481,
  and CVE-2026-6587. The four LangChain packages and RAGAS are scoped to the
  optional judges. DiskCache is also needed transitively by DVC, so removing
  judges alone does not remove it. Keep DVC and cache directories private and
  writeable only by the trusted operator. Legacy DiskCache data from
  untrusted sources should stay out of those directories.
  [DiskCache advisory](https://github.com/advisories/GHSA-w8v5-vhqr-4h9v)

### Container fix and targeted verification

The raw Debian 13 Python base showed six critical records with available
fixes. The rebuilt candidate applies Debian package upgrades and ships the
repository license. The pinned Debian 13 base replaces Bookworm in
`Dockerfile`. Trivy used the same local advisory database with no finding
filters or suppression. The full rebuilt image reported **zero critical
and 53 high Debian records**. Python packages in that image had zero
critical or high records. The OS scanner listed no fixes for the residual
high findings.

The original SQLite and MiniZip flags disappeared. The rebuilt image's
Python runtime reports SQLite 3.46.1. The isolated non-root API returned
HTTP 200, and the image check confirmed that the optional LangChain Core,
corpus data and model assets are absent. Scan and startup evidence are in
`runs/task011/trixie-image.json`, `trixie-findings.csv` and
`trixie-health.log`. Residual high Debian reports are concentrated in
util-linux libraries and tools, SQLite and OpenSSL. Keep the image on
loopback and use trusted local input. Re-scan a fresh build before
distribution. Production deployment also requires authentication and
network and tenant isolation.

### Publication file review

The Git candidate was checked for common secret formats, absolute private
paths, risky artifact names, symlinks, and all known held-out case IDs. The
dataset candidates consist of bundled samples, source manifests, public-source
receipts, and empty placeholders. Dashboard screenshots show the public
sample or aggregate metrics. The README benchmark counts, recall, MRR and
latency were recomputed from stored runs. Raw scan output and candidate file
hashes stay under `runs/task011/`. The review is a point-in-time check.

The reviewed source candidate can be made public after owner approval of the
staged tree. The container is for trusted local use and is not ready for
production deployment. Keep image publishing disabled during this review.

### Final publication commands

Proposed commit message: `Prepare RAGLab v1.0.0 source release`.

After the owner approves staging, run from the repository root:

```sh
sha256sum --check runs/task011/publication-sha256.txt
git add --pathspec-from-file=runs/task011/publication-files.txt
git diff --cached --check
git diff --cached --name-only
```

After the owner approves the staged tree and public repository URL:

```sh
git commit -m "Prepare RAGLab v1.0.0 source release"
git branch -M main
git remote add origin APPROVED_GITHUB_REPOSITORY_URL
git push -u origin main
gh release create v1.0.0 --draft --target main --title "RAGLab v1.0.0" --notes-file docs/RELEASE_NOTES_v1.0.0.md
```
