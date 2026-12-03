"""Run labeled JSONL cases against one reusable dense index."""

import argparse
import json
from collections import OrderedDict, defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from statistics import fmean
from tempfile import NamedTemporaryFile
from time import perf_counter_ns
from uuid import uuid4

import yaml
from pydantic import ValidationError

from raglab.config import load_config
from raglab.datasets.prepared import load_prepared
from raglab.evaluation.geoai import grouped_span_metrics
from raglab.evaluation.retrieval import retrieval_metrics
from raglab.pipelines.registry import PIPELINES, Pipeline, create_pipeline
from raglab.schemas import BenchmarkCase, BenchmarkRecord, EvidencePassage
from raglab.utilities.ollama import OllamaClient, OllamaError


def load_cases(path: str | Path) -> list[BenchmarkCase]:
    cases: list[BenchmarkCase] = []
    seen: set[str] = set()
    with Path(path).open(encoding="utf-8") as source:
        for number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                case = BenchmarkCase.model_validate_json(line)
            except ValidationError as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
            if case.case_id in seen:
                raise ValueError(f"{path}:{number}: duplicate case_id {case.case_id!r}")
            seen.add(case.case_id)
            cases.append(case)
    if not cases:
        raise ValueError(f"{path}: no benchmark cases")
    return cases


def run_benchmark(
    pipeline: Pipeline,
    documents: Iterable[str | Path],
    cases: Sequence[BenchmarkCase],
    *,
    run_id: str,
) -> list[BenchmarkRecord]:
    if not cases:
        raise ValueError("Provide at least one benchmark case")
    if len({case.case_id for case in cases}) != len(cases):
        raise ValueError("Benchmark case IDs must be unique")
    started = perf_counter_ns()
    if not pipeline.index_documents(documents):
        raise ValueError("Benchmark index is empty")
    indexing_ms = (perf_counter_ns() - started) / 1_000_000

    return [
        run_case(pipeline, case, run_id=run_id, indexing_ms=indexing_ms)
        for case in cases
    ]


def run_case(
    pipeline: Pipeline, case: BenchmarkCase, *, run_id: str, indexing_ms: float
) -> BenchmarkRecord:
    try:
        answer, retrieved, timings = pipeline.query_with_timings(case.question)
    except (OllamaError, ValueError) as exc:
        exc.add_note(f"Benchmark case: {case.case_id}")
        raise
    return BenchmarkRecord(
        run_id=run_id,
        configuration_id=getattr(pipeline, "configuration_id", "dense"),
        execution=getattr(pipeline, "execution", None),
        index_execution=getattr(pipeline, "index_execution", None),
        **case.model_dump(),
        answer=answer,
        retrieved=retrieved,
        latency_ms=timings.total_ms,
        indexing_ms=indexing_ms,
        query_timings=timings,
        metrics=retrieval_metrics(
            retrieved, case.expected_source_ids, case.expected_chunk_ids
        )
        if case.reference_answer != "ABSTAIN"
        else {},
    )


def write_records(path: str | Path, records: Iterable[BenchmarkRecord]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=target.parent, delete=False
    ) as output:
        temporary = Path(output.name)
        try:
            with output:
                for record in records:
                    output.write(record.model_dump_json() + "\n")
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)


def run_prepared_benchmark(
    pipeline: Pipeline, directory: Path, *, run_id: str
) -> list[BenchmarkRecord]:
    scoped = defaultdict(list)
    support = {}
    for case, paths, labels in load_prepared(directory):
        scoped[paths].append(case)
        support[case.case_id] = labels
    if not scoped:
        raise ValueError("Prepared split has no cases")
    rows = []
    for paths, cases in scoped.items():
        for row in run_benchmark(pipeline, paths, cases, run_id=run_id):
            spans: list[EvidencePassage] = []
            groups = []
            for group in support[row.case_id].evidence_groups:
                groups.append(list(range(len(spans), len(spans) + len(group))))
                spans.extend(group)
            row.metrics.update(
                {
                    key: float(value)
                    for key, value in grouped_span_metrics(
                        spans, groups, [result.chunk for result in row.retrieved]
                    ).items()
                }
            )
            rows.append(row)
    return sorted(rows, key=lambda row: row.case_id)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--cases")
    inputs.add_argument("--prepared", type=Path, help="One prepared dataset split")
    parser.add_argument("--output")
    parser.add_argument("--pipeline", action="append", choices=PIPELINES)
    parser.add_argument("--list-pipelines", action="store_true")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("documents", nargs="*", help="UTF-8 .txt files for --cases")
    args = parser.parse_args()
    if args.list_pipelines:
        print(json.dumps(PIPELINES, indent=2))
        return
    if not args.output or not (args.cases or args.prepared):
        parser.error("--output and one of --cases or --prepared are required")

    try:
        if bool(args.prepared) == bool(args.documents):
            raise ValueError(
                "Supply documents with --cases or use --prepared by itself"
            )
        target = Path(args.output).resolve()
        input_paths = [args.config, *args.documents]
        if args.cases:
            input_paths.append(args.cases)
        if target in {Path(path).resolve() for path in input_paths} or (
            args.prepared and target.is_relative_to(args.prepared.resolve().parent)
        ):
            raise ValueError("Benchmark output must be separate from its input files")
        cases = load_cases(args.cases) if args.cases else None
        config = load_config(args.config)
        run_id = args.run_id or uuid4().hex
        records = []
        index_pool = OrderedDict()
        with OllamaClient(config.ollama) as client:
            for name in dict.fromkeys(args.pipeline or [config.pipeline.name]):
                pipeline = create_pipeline(client, config, name, index_pool=index_pool)
                records.extend(
                    run_prepared_benchmark(pipeline, args.prepared, run_id=run_id)
                    if args.prepared
                    else run_benchmark(pipeline, args.documents, cases, run_id=run_id)
                )
        write_records(args.output, records)
    except (OllamaError, OSError, ValueError, yaml.YAMLError) as exc:
        details = "\n".join([str(exc), *getattr(exc, "__notes__", [])])
        parser.exit(1, f"raglab benchmark: {details}\n")
    summaries = []
    for name in dict.fromkeys(row.configuration_id for row in records):
        selected = [row for row in records if row.configuration_id == name]
        indexing_ms = None if args.prepared else selected[0].indexing_ms
        scored = [row for row in selected if "recall_at_k" in row.metrics]
        summaries.append(
            {
                "run_id": run_id,
                "configuration_id": name,
                "cases": len(selected),
                "indexing_ms": indexing_ms,
                "pipeline_total_ms": indexing_ms
                + sum(row.latency_ms for row in selected)
                if indexing_ms is not None
                else None,
                "mean_recall_at_k": fmean(row.metrics["recall_at_k"] for row in scored)
                if scored
                else None,
                "mrr": fmean(row.metrics["reciprocal_rank"] for row in scored)
                if scored
                else None,
                "output": args.output,
            }
        )
    print(json.dumps(summaries[0] if len(summaries) == 1 else summaries))


if __name__ == "__main__":
    main()
