"""Execute explicit local development or validation comparison matrices."""

import argparse
import csv
import io
import json
import resource
import subprocess
import sys
from collections import OrderedDict
from contextlib import ExitStack
from pathlib import Path
from time import monotonic

import yaml
from pydantic import Field

from raglab.config import (
    ChunkingConfig,
    EmbeddingConfig,
    OllamaConfig,
    RagLabConfig,
    load_config,
)
from raglab.datasets.acquisition import atomic_write, checksum, json_bytes
from raglab.datasets.prepared import load_prepared, make_candidate, passage_document
from raglab.embeddings.providers import PROFILES, embedding_provider
from raglab.evaluation.comparison import evaluate, scoring_context, summarize
from raglab.evaluation.judges import local_judge
from raglab.experiments.checkpoints import (
    CaseJournal,
    implementation_fingerprint,
    output_lock,
)
from raglab.experiments.dense_benchmark import run_case
from raglab.generation.models import GENERATION_MODELS, model_revision
from raglab.pipelines.registry import create_pipeline
from raglab.schemas import ExecutionTrace, Record
from raglab.utilities.artifacts import fingerprint
from raglab.utilities.ollama import (
    OllamaClient,
    OllamaError,
    RunBudgetExceeded,
    check_deadline,
    execution_budget,
    run_budget,
)


class Experiment(Record):
    id: str = Field(pattern=r"^[a-zA-Z0-9_-]+$")
    architecture: str
    cases: list[str] | None = None
    embedding: EmbeddingConfig | None = None
    generation: str = "qwen"
    chunking: ChunkingConfig | None = None
    top_k: int | None = Field(default=None, ge=1, le=20)
    candidates: int | None = Field(default=None, ge=1, le=64)
    judge: bool = False
    similarity: bool = False


class Matrix(Record):
    base_config: Path = Path("configs/default.yaml")
    challenge: Path | None = Path("tests/fixtures/task007_challenge.json")
    prepared_validation: list[Path] = Field(default_factory=list)
    prepared_held_out: list[Path] = Field(default_factory=list)
    frozen_configurations: Path | None = None
    max_run_seconds: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    max_run_llm_calls: int | None = Field(default=None, ge=0)
    experiments: list[Experiment] = Field(min_length=1, max_length=100)
    max_cases_per_dataset: int = Field(default=7, ge=1, le=1000)


def _challenge(path: Path, inputs: Path):
    for row in json.loads(path.read_bytes()):
        docs = {
            name: passage_document("challenge", text, name)
            for name, text in row["documents"].items()
        }
        groups = []
        for group in row["groups"]:
            spans = []
            for name, quote in group:
                doc = docs[name]
                if doc.text.count(quote) != 1:
                    raise ValueError(f"Expected a unique challenge passage in {name}")
                start = doc.text.index(quote)
                spans.append(doc.span(start, start + len(quote)))
            groups.append(spans)
        candidate = make_candidate(
            "challenge",
            row["id"],
            row["question"],
            row["answer"],
            docs.values(),
            groups,
            absence_scope="challenge_fixture" if row["answer"] == "ABSTAIN" else None,
            review_status="development_fixture",
        )
        paths = tuple(inputs / doc.filename for doc in candidate.documents)
        for doc, target in zip(candidate.documents, paths, strict=True):
            if not target.is_file() or target.read_text(encoding="utf-8") != doc.text:
                atomic_write(target, doc.text.encode())
        yield candidate.case, paths, candidate.support


def _resources():
    usage = resource.getrusage(resource.RUSAGE_SELF)
    result = {
        "process_cpu_seconds": usage.ru_utime + usage.ru_stime,
        "process_peak_rss_bytes": usage.ru_maxrss * 1024
        if sys.platform.startswith("linux")
        else None,
        "system_gpu_end_sample": None,
    }
    try:
        response = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2,
            check=True,
        )
        rows = [line.split(",") for line in response.stdout.splitlines()]
        result["system_gpu_end_sample"] = [
            {
                "device": int(index),
                "utilization_percent": float(utilization),
                "vram_used_mib": float(memory),
            }
            for index, utilization, memory in rows
        ] or None
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return result


def _configuration(
    base: RagLabConfig, spec: Experiment, installed: dict, client: OllamaClient
):
    ollama = base.ollama.model_dump()
    tag = GENERATION_MODELS.get(spec.generation, spec.generation)
    generation = model_revision(client, tag, installed)
    requested_context = base.dense.generation.context_window
    if (
        generation["context_length"]
        and requested_context > generation["context_length"]
    ):
        raise ValueError("Configured generation context exceeds model context")
    ollama["generation_model"] = generation["tag"]
    embed = spec.embedding or base.dense.embedding
    provider = embedding_provider(client, embed)
    if embed is None or provider.backend == "ollama":
        model_tag = (
            base.ollama.embedding_model
            if embed is None
            else provider.profile.ollama_tag
        )
        metadata = model_revision(client, model_tag, installed)
        expected = base.ollama.embedding_revision if embed is None else embed.revision
        if expected and expected != metadata["digest"]:
            raise ValueError(
                "Installed embedding digest differs from the configured revision"
            )
        if embed is None:
            ollama["embedding_revision"] = metadata["digest"]
        else:
            embed = embed.model_copy(update={"revision": metadata["digest"]})
    else:
        if not embed.revision:
            manifest_path = (
                embed.onnx_model.parent / "manifest.json" if embed.onnx_model else None
            )
            if manifest_path and manifest_path.is_file():
                manifest = json.loads(manifest_path.read_bytes())
                if (
                    manifest["sha256"].get(embed.onnx_model.name),
                    manifest["sha256"].get(embed.tokenizer.name),
                ) != provider.artifacts:
                    raise ValueError(
                        "Embedding files do not match the local acquisition manifest"
                    )
                embed = embed.model_copy(update={"revision": manifest["revision"]})
        metadata = embedding_provider(client, embed).identity
    chunking = spec.chunking or base.dense.chunking
    if spec.architecture == "parent-child":
        chunking = ChunkingConfig.model_validate(
            chunking.model_dump() | {"strategy": "parent_child"}
        )
    dense = base.dense.model_copy(
        update={
            "embedding": embed,
            "chunking": chunking,
            "top_k": spec.top_k or base.dense.top_k,
        }
    )
    options = base.pipeline.model_copy(
        update={
            "name": spec.architecture,
            "candidates": spec.candidates or base.pipeline.candidates,
        }
    )
    reranker = None
    if spec.architecture == "hybrid-rerank":
        model, tokenizer = options.cross_encoder_model, options.cross_encoder_tokenizer
        if not model or not tokenizer or not model.is_file() or not tokenizer.is_file():
            raise ValueError("Local cross-encoder weights or tokenizer unavailable")
        reranker = {
            "model_sha256": checksum(model),
            "tokenizer_sha256": checksum(tokenizer),
        }
        pin_path = model.parent / "manifest.json"
        if pin_path.is_file():
            pin = json.loads(pin_path.read_bytes())
            if (pin["sha256"].get(model.name), pin["sha256"].get(tokenizer.name)) != (
                reranker["model_sha256"],
                reranker["tokenizer_sha256"],
            ):
                raise ValueError(
                    "Cross-encoder files differ from the local acquisition manifest"
                )
            reranker["revision"] = pin["revision"]
    return (
        RagLabConfig(
            ollama=OllamaConfig.model_validate(ollama), dense=dense, pipeline=options
        ),
        {"generation": generation, "embedding": metadata, "reranker": reranker},
    )


def _select(rows, spec: Experiment, limit: int):
    return [
        item for item in rows if spec.cases is None or item[0].case_id in spec.cases
    ][:limit]


def _resolved(base, experiment, installed, client):
    config, models = _configuration(base, experiment, installed, client)
    if experiment.judge:
        models["judge"] = model_revision(
            client, base.ollama.generation_model, installed
        )
    if experiment.similarity:
        models["semantic_similarity"] = model_revision(
            client, PROFILES["nomic"].ollama_tag, installed
        )
    identity = fingerprint(
        [
            config.model_dump(mode="json"),
            models,
            experiment.judge,
            experiment.similarity,
        ]
    )
    return config, models, identity


def _datasets(matrix, output, *, held_out=False):
    datasets, manifests = {}, {}
    if matrix.challenge:
        if "held-out" in matrix.challenge.resolve().parts:
            raise ValueError("Held-out labels cannot be used as development fixtures")
        datasets["challenge"] = list(_challenge(matrix.challenge, output / "inputs"))
        manifests["challenge"] = {
            "split": "development",
            "cases": len(datasets["challenge"]),
            "dataset_fingerprint": checksum(matrix.challenge),
            "corpus_fingerprint": fingerprint(
                sorted(
                    {
                        (path.name, checksum(path))
                        for _, paths, _ in datasets["challenge"]
                        for path in paths
                    }
                )
            ),
        }
    directories = matrix.prepared_held_out if held_out else matrix.prepared_validation
    split = "held-out" if held_out else "validation"
    for path in directories:
        manifest = json.loads((path / "manifest.json").read_bytes())
        if manifest["split"] != split or path.name != split:
            raise ValueError(f"Only prepared {split} splits are allowed in this runner")
        name = manifest["dataset"]
        if name in datasets:
            raise ValueError(f"Repeated dataset: {name}")
        datasets[name] = list(load_prepared(path))
        manifests[name] = {
            field: manifest[field]
            for field in ("split", "cases", "dataset_fingerprint", "corpus_fingerprint")
        }
    if not datasets:
        raise ValueError("No development or validation inputs")
    return datasets, manifests


def _score_case(
    pipeline,
    case,
    support,
    dataset,
    experiment,
    indexing_ms,
    config,
    base,
    judge_client,
    similarity,
):
    record = run_case(pipeline, case, run_id=experiment.id, indexing_ms=indexing_ms)
    judgment = judge_issue = judge_trace = None
    if judge_client:
        evidence, cited = scoring_context(record)
        judge_trace = ExecutionTrace(configuration="local-judge")
        try:
            with execution_budget(config.pipeline.timeout_seconds, 2, judge_trace):
                judgment = local_judge(
                    judge_client,
                    base.dense.generation,
                    question=record.question,
                    reference=None
                    if record.reference_answer == "ABSTAIN"
                    else record.reference_answer,
                    answer=record.answer.text,
                    evidence=evidence,
                    cited=cited,
                )
        except (OllamaError, ValueError) as exc:
            judge_issue = str(exc)
    similarity_issue = None
    try:
        scores = evaluate(
            record,
            support,
            config.dense.top_k,
            similarity=similarity,
            judgment=judgment,
        )
    except (OllamaError, ValueError) as exc:
        if similarity is None:
            raise
        similarity_issue = str(exc)
        scores = evaluate(record, support, config.dense.top_k, judgment=judgment)
    return {
        "dataset": dataset,
        "review_status": support.review_status,
        "record": record.model_dump(mode="json"),
        "scores": scores,
        "judge_rationale": judgment.rationale if judgment else None,
        "judge_error": judge_issue,
        "similarity_error": similarity_issue,
        "judge_trace": judge_trace.model_dump(mode="json") if judge_trace else None,
    }


def _run_cases(
    base, config, models, experiment, selected, journal, pool, *, retry_failed, progress
):
    with ExitStack() as stack:
        runtime = stack.enter_context(OllamaClient(config.ollama))
        judge_client = (
            stack.enter_context(OllamaClient(base.ollama)) if experiment.judge else None
        )
        pipeline = create_pipeline(runtime, config, index_pool=pool)
        similarity = (
            embedding_provider(
                runtime,
                EmbeddingConfig(
                    model="nomic", revision=models["semantic_similarity"]["digest"]
                ),
            )
            if experiment.similarity
            else None
        )
        indexed = None
        indexing_ms = 0.0
        for dataset, rows in selected.items():
            for case, paths, support in rows:
                existing = journal.load(dataset, case.case_id)
                if existing and (existing["status"] == "complete" or not retry_failed):
                    continue
                try:
                    check_deadline()
                    if paths != indexed:
                        start = monotonic()
                        indexed = None
                        if not pipeline.index_documents(paths):
                            raise ValueError("Benchmark index is empty")
                        indexing_ms = (monotonic() - start) * 1000
                        indexed = paths
                    observation = _score_case(
                        pipeline,
                        case,
                        support,
                        dataset,
                        experiment,
                        indexing_ms,
                        config,
                        base,
                        judge_client,
                        similarity,
                    )
                    journal.save(dataset, case.case_id, "complete", observation)
                    if progress:
                        print(
                            f"{experiment.id} {dataset}/{case.case_id} complete",
                            file=sys.stderr,
                            flush=True,
                        )
                except RunBudgetExceeded:
                    raise
                except (OSError, OllamaError, ValueError, RuntimeError) as exc:
                    journal.save(
                        dataset,
                        case.case_id,
                        "failed",
                        {
                            "type": type(exc).__name__,
                            "message": str(exc),
                            "attempt": 1
                            if existing is None
                            else existing["payload"]["attempt"] + 1,
                        },
                    )
                    if progress:
                        print(
                            f"{experiment.id} {dataset}/{case.case_id} failed: {exc}",
                            file=sys.stderr,
                            flush=True,
                        )


def _collect(journal, selected):
    rows, failures = [], []
    if journal is not None:
        for dataset, cases in selected.items():
            for case, _, _ in cases:
                state = journal.load(dataset, case.case_id)
                if state and state["status"] == "complete":
                    rows.append(state["payload"])
                elif state:
                    failures.append(
                        {
                            "dataset": dataset,
                            "case_id": case.case_id,
                            **state["payload"],
                        }
                    )
    return rows, failures


def _write_summary_csv(output, report):
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(
        ["experiment", "dataset", "section", "metric", "mean", "n", "p50", "p95"]
    )
    for experiment, info in report["experiments"].items():
        for dataset, summary in info["datasets"].items():
            for section, metrics in summary.items():
                if not isinstance(metrics, dict):
                    continue
                for metric, value in metrics.items():
                    values = value if isinstance(value, dict) else {"mean": value}
                    writer.writerow(
                        [
                            experiment,
                            dataset,
                            section,
                            metric,
                            *(values.get(key) for key in ("mean", "n", "p50", "p95")),
                        ]
                    )
    atomic_write(output / "summary.csv", buffer.getvalue().encode())


def freeze_manifest(source: Path, target: Path, experiment_ids: list[str]) -> None:
    if target.exists():
        raise ValueError("Use a new file for each frozen selection")
    validated = json.loads(source.read_bytes())
    if validated.get("implementation_fingerprint") != implementation_fingerprint():
        raise ValueError(
            "Freeze configurations from a run using the current implementation"
        )
    names = validated.get("datasets", {})
    validation = {name for name, item in names.items() if item["split"] == "validation"}
    if not validation or validated.get("held_out"):
        raise ValueError("A prepared validation run is required before freezing")
    frozen = {}
    for name in dict.fromkeys(experiment_ids):
        run = validated["experiments"].get(name)
        if (
            not run
            or run["status"] != "completed"
            or not validation
            <= {
                dataset
                for dataset, counts in run["datasets"].items()
                if counts["count"] == names[dataset]["cases"] and counts["count"] > 0
            }
        ):
            raise ValueError(
                f"{name} has no complete validation results for every selected dataset"
            )
        frozen[name] = run["configuration_fingerprint"]
    atomic_write(
        target,
        json_bytes(
            {
                "implementation_fingerprint": validated["implementation_fingerprint"],
                "validation_manifest_sha256": checksum(source),
                "configurations": frozen,
            }
        ),
    )


def run_matrix(
    matrix: Matrix,
    output: Path,
    *,
    resume=False,
    retry_failed=False,
    progress=False,
    allow_held_out=False,
) -> dict:
    base = load_config(matrix.base_config)
    if len({spec.id for spec in matrix.experiments}) != len(matrix.experiments):
        raise ValueError("Experiment IDs must be unique")
    if retry_failed and not resume:
        raise ValueError("--retry-failed requires --resume")
    held_out = bool(matrix.prepared_held_out)
    if held_out and (
        not allow_held_out
        or matrix.frozen_configurations is None
        or matrix.challenge
        or matrix.prepared_validation
    ):
        raise ValueError(
            "Held-out execution requires explicit authorization and a frozen validation selection"
        )
    destination = output.resolve()
    if destination.is_relative_to(Path("data/benchmarks").resolve()) or any(
        destination.is_relative_to(path.resolve().parent)
        for path in [*matrix.prepared_validation, *matrix.prepared_held_out]
    ):
        raise ValueError(
            "Comparison outputs must be outside the frozen benchmark artifacts"
        )
    implementation = implementation_fingerprint()
    with (
        output_lock(output),
        OllamaClient(base.ollama) as client,
        run_budget(matrix.max_run_seconds, matrix.max_run_llm_calls) as budget,
    ):
        if (output / "manifest.json").exists() and not (
            output / "checkpoints"
        ).exists():
            raise ValueError(
                "Existing output has no compatible case journal; choose a new directory"
            )
        # Check selection and model identity before opening any held-out data.
        resolved = {}
        if held_out:
            frozen = json.loads(matrix.frozen_configurations.read_bytes())
            if (
                frozen["implementation_fingerprint"] != implementation
                or {item.id for item in matrix.experiments}
                != frozen["configurations"].keys()
                or any(item.cases is not None for item in matrix.experiments)
            ):
                raise ValueError(
                    "Held-out selection differs from the frozen validation run"
                )
            installed = client.installed_models()
            for item in matrix.experiments:
                resolved[item.id] = _resolved(base, item, installed, client)
                if resolved[item.id][2] != frozen["configurations"][item.id]:
                    raise ValueError(f"Held-out configuration changed: {item.id}")
        datasets, manifests = _datasets(matrix, output, held_out=held_out)
        if held_out and any(
            len(rows) > matrix.max_cases_per_dataset for rows in datasets.values()
        ):
            raise ValueError(
                "Frozen held-out execution requires the full selected splits"
            )
        ids = {case.case_id for rows in datasets.values() for case, _, _ in rows}
        for spec in matrix.experiments:
            if spec.cases is not None and (not spec.cases or set(spec.cases) - ids):
                raise ValueError(f"Unknown or empty case selection for {spec.id}")
        installed = client.installed_models() if not held_out else installed
        results, pool = {}, OrderedDict()
        for experiment in matrix.experiments:
            selected = {
                name: _select(rows, experiment, matrix.max_cases_per_dataset)
                for name, rows in datasets.items()
            }
            requested = experiment.model_dump(mode="json")
            info = {
                "requested_configuration": requested,
                "model_revisions": None,
                "requested_configuration_fingerprint": fingerprint(
                    [base.model_dump(mode="json"), requested]
                ),
            }
            journal = None
            cpu_started = resource.getrusage(resource.RUSAGE_SELF)
            try:
                config, models, identity = resolved.get(experiment.id) or _resolved(
                    base, experiment, installed, client
                )
            except (OSError, OllamaError, ValueError, RuntimeError) as exc:
                if (
                    output / "checkpoints" / experiment.id / "compatibility.json"
                ).exists():
                    raise ValueError(
                        f"Cannot verify existing checkpoint compatibility for {experiment.id}"
                    ) from exc
                info |= {"status": "partial_or_unavailable", "error": str(exc)}
            else:
                info |= {
                    "model_revisions": models,
                    "configuration": config.model_dump(mode="json"),
                    "configuration_fingerprint": identity,
                    "status": "completed",
                }
                journal = CaseJournal(
                    output / "checkpoints" / experiment.id,
                    {
                        "implementation": implementation,
                        "configuration": identity,
                        "datasets": manifests,
                        "cases": {
                            name: [case.case_id for case, _, _ in rows]
                            for name, rows in selected.items()
                        },
                    },
                    resume=resume,
                )
                try:
                    _run_cases(
                        base,
                        config,
                        models,
                        experiment,
                        selected,
                        journal,
                        pool,
                        retry_failed=retry_failed,
                        progress=progress,
                    )
                except RunBudgetExceeded as exc:
                    info |= {"status": "budget_exhausted", "error": str(exc)}
            rows, failures = _collect(journal, selected)
            info["selected_cases"] = sum(map(len, selected.values()))
            info["failed_cases"] = len(failures)
            if failures and info["status"] == "completed":
                info["status"] = "completed_with_failures"
            info["datasets"] = {
                name: summarize(
                    [row["scores"] for row in rows if row["dataset"] == name]
                )
                for name in datasets
            }
            measurements = _resources()
            measurements["process_cpu_seconds"] -= (
                cpu_started.ru_utime + cpu_started.ru_stime
            )
            info["resources"] = measurements
            atomic_write(
                output / f"{experiment.id}.jsonl", b"".join(map(json_bytes, rows))
            )
            atomic_write(
                output / f"{experiment.id}.failures.json", json_bytes(failures)
            )
            results[experiment.id] = info
        report = {
            "experiments": results,
            "implementation_fingerprint": implementation,
            "held_out": held_out,
            "aggregation": "Separate datasets. RAGBench derives from HotpotQA; no pooled independent aggregate.",
            "dataset_fingerprints": {
                name: item["dataset_fingerprint"] for name, item in manifests.items()
            },
            "datasets": manifests,
            "invocation_llm_calls": budget.calls,
        }
        atomic_write(output / "manifest.json", json_bytes(report))
        _write_summary_csv(output, report)
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path)
    parser.add_argument("--freeze-from", type=Path)
    parser.add_argument("--select", action="append", default=[])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--allow-held-out", action="store_true")
    parser.add_argument("--mlflow-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.freeze_from:
            if args.matrix or not args.select:
                raise ValueError(
                    "--freeze-from requires one or more --select IDs and no --matrix"
                )
            freeze_manifest(args.freeze_from, args.output, args.select)
            return
        if not args.matrix:
            raise ValueError("--matrix is required")
        matrix = Matrix.model_validate(yaml.safe_load(args.matrix.read_bytes()))
        report = run_matrix(
            matrix,
            args.output,
            resume=args.resume,
            retry_failed=args.retry_failed,
            progress=True,
            allow_held_out=args.allow_held_out,
        )
        if args.mlflow_dir:
            from raglab.experiments.tracking import log_comparison

            report["mlflow"] = log_comparison(args.output, args.mlflow_dir)
            print(json.dumps({"mlflow": report["mlflow"]}), file=sys.stderr)
    except (OSError, ValueError, OllamaError, yaml.YAMLError) as exc:
        parser.exit(1, f"Comparison: {exc}\n")
    print(
        json.dumps(
            {key: value["status"] for key, value in report["experiments"].items()}
        )
    )


if __name__ == "__main__":
    main()
