"""Run the dense baseline on local text files."""

import argparse
import json
from collections import OrderedDict
from time import perf_counter_ns

import yaml

from raglab.config import load_config
from raglab.pipelines.registry import PIPELINES, create_pipeline
from raglab.utilities.ollama import OllamaClient, OllamaError


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--question")
    parser.add_argument("--pipeline", action="append", choices=PIPELINES)
    parser.add_argument("--list-pipelines", action="store_true")
    parser.add_argument("documents", nargs="*", help="UTF-8 .txt files")
    args = parser.parse_args()
    if args.list_pipelines:
        print(json.dumps(PIPELINES, indent=2))
        return
    if not args.question or not args.documents:
        parser.error("--question and documents are required")

    try:
        config = load_config(args.config)
        output = []
        index_pool = OrderedDict()
        with OllamaClient(config.ollama) as client:
            for name in dict.fromkeys(args.pipeline or [config.pipeline.name]):
                pipeline = create_pipeline(client, config, name, index_pool=index_pool)
                started = perf_counter_ns()
                pipeline.index_documents(args.documents)
                indexing_ms = (perf_counter_ns() - started) / 1_000_000
                answer, retrieved, timings = pipeline.query_with_timings(args.question)
                output.append(
                    {
                        "configuration_id": name,
                        "indexing_ms": indexing_ms,
                        "pipeline_total_ms": indexing_ms + timings.total_ms,
                        "query_timings": timings.model_dump(mode="json"),
                        "execution": pipeline.execution.model_dump(mode="json"),
                        "index_execution": pipeline.index_execution.model_dump(
                            mode="json"
                        ),
                        "answer": answer.model_dump(mode="json"),
                        "retrieved": [
                            result.model_dump(mode="json") for result in retrieved
                        ],
                    }
                )
    except (OllamaError, OSError, ValueError, yaml.YAMLError) as exc:
        parser.exit(1, f"raglab: {exc}\n")
    print(
        json.dumps(
            output[0] if len(output) == 1 else output, ensure_ascii=False, indent=2
        )
    )


if __name__ == "__main__":
    main()
