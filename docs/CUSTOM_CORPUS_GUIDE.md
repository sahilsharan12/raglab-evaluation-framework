# Reuse RAGLab with 100 local research PDFs

Run the commands from the RAGLab repository root in Bash. The CLI route works with the current checkout. The stock application knows Sample and GeoAI. A custom API/dashboard selector requires the small registration change described below.

## 1. Stage the papers

Keep the original PDFs outside the repo or under the ignored `runs/` directory. Check the scope of your access and use rights before indexing locally or redistributing any result. Use a new work directory for each corpus version.

```sh
uv sync --locked --extra retrieval
export PAPERS="/absolute/path/to/papers"
export WORK="$PWD/runs/papers-v1"
mkdir -p "$WORK"
find "$PAPERS" -type f -iname '*.pdf' | wc -l
ollama list
```

The query examples use the local Qwen and Nomic tags in `configs/default.yaml`. If needed, start the existing Ollama installation separately with `ollama serve`.

## 2. Extract and capture provenance

`scripts/prepare_geoai_corpus.py` is for receipt-verified, rights-reviewed GeoAI sources. For your own PDF directory, call `extract_pdf()` from `src/raglab/ingestion/pdf.py` in a local batch. It returns `Extraction` with `sections`, extractor version, warnings and page count. Every section preserves its PDF page number. It uses native pypdf layout text, strips repeated page-edge lines, and records missing text. OCR requires a separate local workflow.

```bash
uv run --locked --no-sync python - <<'PY'
import hashlib
import json
import os
from pathlib import Path

from raglab.ingestion.pdf import extract_pdf
from raglab.ingestion.text import text_document_id

root = Path(os.environ["PAPERS"]).resolve(strict=True)
work = Path(os.environ["WORK"])
pdfs = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() == ".pdf")
if not pdfs:
    raise SystemExit("No PDFs found")
docs = work / "documents"
docs.mkdir(exist_ok=False)
rows, seen = [], set()
for pdf in pdfs:
    row = {"pdf": pdf.relative_to(root).as_posix()}
    rows.append(row)
    try:
        digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
        row["pdf_sha256"] = digest
        if digest in seen:
            row["status"] = "duplicate"
            continue
        extracted = extract_pdf(pdf)
        row.update(warnings=extracted.warnings, page_count=extracted.page_count,
                   tool=extracted.tool)
        if not extracted.sections:
            row["status"] = "no_text"
            continue
        parts, pages, offset = [], [], 0
        for section in extracted.sections:
            pages.append({"page": section.page, "start": offset,
                          "end": offset + len(section.text)})
            parts.append(section.text + "\n\n")
            offset += len(parts[-1])
        text = "".join(parts)
        name = f"pdf-{digest}.txt"
        data = text.encode("utf-8")
        (docs / name).write_bytes(data)
        row.update(status="extracted", file=name, pages=pages,
                   id=text_document_id(name, text),
                   text_sha256=hashlib.sha256(data).hexdigest())
        seen.add(digest)
    except Exception as exc:
        row.update(status="error", error=type(exc).__name__)
(work / "extraction.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
print({s: sum(r["status"] == s for r in rows) for s in sorted({r["status"] for r in rows})})
PY
```

The inputs are your PDFs. The outputs are `$WORK/documents/*.txt` and `$WORK/extraction.json`. A text range uses zero-based, end-exclusive character offsets. Page numbers count from 1 in the PDF. Review warnings and compare original pages with extracted text, especially tables, rotated text, multi-column layouts and equations. Exclude unreliable documents or passages before retrieval and record what was excluded. If a text edit changes offsets, regenerate the associated page map and checksums. For an image-only scan, use approved local OCR first and validate it against the PDF.

## 3. Configure chunking, embeddings and indexing

Copy a config for your collection and inspect the local embedding revision.

```sh
cp configs/default.yaml "$WORK/query.yaml"
curl -fsS http://127.0.0.1:11434/api/tags
```

Set `dense.cache_dir` to `.cache/papers`. Set `ollama.embedding_revision` to the full digest of the selected Ollama embedding model from the inventory. `raglab.config.load_config()` validates the YAML. Set `dense.chunking.strategy` to `fixed`, `recursive`, `semantic`, or `parent_child`. Start with the existing size of 1000, overlap of 200 characters and top-k of 3. For FAISS CPU, install the retrieval extra and set `pipeline.dense_backend: faiss` within the YAML. Start with NumPy if you want a baseline.

`load_text_documents()` reads the TXT files. `DensePipeline.index_documents()` chunks them via `chunk_corpus()`, embeds in batches, and builds the requested index. `ArtifactCache` persists documents, chunk metadata, parent metadata and revision-keyed embeddings. `RegisteredPipeline._build_index()` shares a bounded in-memory index pool. FAISS in this checkout is in-memory. A new process can rebuild its index from persisted vectors.

To switch to an already installed BGE-M3, add the model profile and its full
digest under `dense.embedding`. Preserve the other keys in your copied YAML.

```yaml
dense:
  embedding:
    model: bge-m3
    revision: "FULL_DIGEST_FROM_OLLAMA_TAGS"
```

The profile chooses the Ollama tag. CPU ONNX profiles instead take
`onnx_model` and `tokenizer` paths. See the entries in
`configs/experiments/task008-B-embedding.yaml` for the local examples.

For Ollama MiniLM, a 1,000-character chunk can exceed the active 256-token
context. The validated-corpus preset uses recursive chunks of 224 characters
with 56 characters of overlap. Apply those values under `dense.chunking`
and use `all-minilm-l6-v2` under `dense.embedding.model`. Check token lengths
on your own corpus and questions. The Ollama adapter rejects over-budget
inputs with truncation disabled, so multilingual or unusually token-dense
inputs may need a different chunk size or embedding model.

## 4. Query and compare

```sh
uv run --locked --no-sync python -m raglab --list-pipelines
uv run --locked --no-sync python -m raglab --config "$WORK/query.yaml" \
  --pipeline dense --pipeline sparse --pipeline hybrid \
  --question "Replace with a question from your papers" \
  "$WORK"/documents/*.txt > "$WORK/comparison.json"
```

`src/raglab/__main__.py:main()` loads the files, runs matching configurations, and prints JSON. Read `retrieved` and `answer.cited_chunk_ids`. Join each retrieved chunk's filename or document ID to `extraction.json`, and find the PDF pages intersecting its character range. A result can overlap two pages. For repeated queries in a script, call `index_documents()` once and call `query()` repeatedly on that instance. See the README's dense baseline example.

## 5. Add, update, or remove PDFs

The existing runner builds a snapshot from the paths supplied on each index operation. There is no generic incremental index update command. For a new corpus version, export a new WORK directory, run extraction, review the manifest and query the new `documents/` set. To remove a source, leave it out of the next version. To update a source, replace its PDF and regenerate the text and page mapping. Unchanged documents can retain their TXT identifiers, while chunk and embedding artifacts keyed to the full corpus may be rebuilt. Keep old manifests and results separately to reproduce prior measurements.

## 6. Register a dedicated UI/API corpus when needed

The existing `raglab_app/contracts.py:CorpusName` is an allowlist. `DataCatalog.retrieval_paths()`, `sources()`, and `describe()` in `raglab_app/catalog.py` implement the fixed Sample and GeoAI entries. The current checkout has no arbitrary directory upload or registration endpoint. To integrate these papers, add a dedicated typed corpus ID, operator-configured local root, checksum verification and safe source metadata. Have the catalog expose the entry and join canonical offsets to PDF page ranges. Keep path selection in server configuration. Test containment, source removals, altered checksums and isolation.

Once registered, `POST /v1/query` accepts the new ID in `corpus` plus `question` and typed `settings`. Playground and Architecture Lab will find the new entry through `GET /v1/catalog`. To use the UI today, start it with `bash scripts/workbench.sh start` and query Sample or GeoAI. Use the CLI above for your papers. A custom prepared benchmark also needs an explicit dataset catalog entry for queued jobs.

## 7. Optionally evaluate

Find the expected source ID in `extraction.json`. Create `$WORK/validation.jsonl` with reviewed questions and one JSON object per line:

```json
{"case_id":"papers-001","question":"Verified question","reference_answer":"Verified answer","expected_source_ids":["actual-id-from-extraction.json"]}
```

```sh
uv run --locked --no-sync python -m raglab.experiments.dense_benchmark \
  --config "$WORK/query.yaml" --cases "$WORK/validation.jsonl" \
  --output "$WORK/validation-results.jsonl" "$WORK"/documents/*.txt
```

The runner builds an index per configuration and writes per-case predictions. The basic schema measures source/chunk retrieval. For evidence-group evaluation use the prepared schema in `raglab.datasets.prepared` with checked spans, source scopes and separate split manifests. Visually confirm citations and include questions absent from the chosen corpus in the formal dataset. Keep labels outside `documents/` and held-out labels out of tuning and prompts.

## When to reprocess the corpus

| Change | Required work |
| --- | --- |
| First ingestion or revised PDFs | Extract, validate and create a new TXT snapshot with page provenance. Index the snapshot when first used. |
| Change the embedding model | Keep the validated TXT, select the matching tag and revision, then rebuild with the new vectors. Semantic chunking can also recompute its boundaries. |
| Change chunking | Keep the validated TXT and page maps. Rebuild chunks and the matching vectors from that snapshot. |
| Ask another question | Keep the indexed pipeline instance where possible. Run query encoding, retrieval and answer generation for the new question. |
| Switch corpus | Point the CLI to the other snapshot and its YAML, or choose an already registered corpus in the dashboard. Previously saved evaluations remain usable for their original corpus version. |

The batch extraction example was checked against an original one-page PDF
fixture. The sparse pipeline indexed its TXT output and returned evidence
with the expected document ID, text and page provenance.

## Troubleshooting

- Empty TXT or page warnings: check OCR need, password protection, broken fonts and reading order.
- No relevant passage: search the extracted text first. Compare sparse and dense results, then tune chunking or top-k on validation.
- Good passage and bad answer: inspect citation support, context selection and the actual prompt budget.
- Slow first query: separate indexing time, search time and Ollama model-load time. Verify the immutable embedding revision and check cache reuse.
- Missing UI option: register the corpus with the explicit catalog changes above. The CLI already accepts a local TXT collection.
