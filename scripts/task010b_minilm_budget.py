"""Measure WordPiece input budgets without truncating prepared validation text."""

import argparse
import json
from pathlib import Path

import yaml
from tokenizers import Tokenizer

from raglab.chunking.strategies import chunk_corpus
from raglab.config import load_config
from raglab.embeddings.providers import PROFILES
from raglab.experiments.comparison import Matrix, _datasets, _select
from raglab.ingestion.text import load_text_documents

MATRIX = Path("configs/experiments/task010b-minilm-compact.yaml")


def measure(tokenizer, datasets, matrix):
    spec = matrix.experiments[0]
    original = load_config(matrix.base_config).dense.chunking
    limit = PROFILES[spec.embedding.model].max_tokens
    outcome = {}
    for dataset, rows in datasets.items():
        by_policy = {}
        for label, config in (("original", original), ("compact", spec.chunking)):
            maxima = []
            for case, paths, _ in _select(rows, spec, matrix.max_cases_per_dataset):
                chunks = chunk_corpus(load_text_documents(paths), config)
                inputs = [case.question, *(chunk.text for chunk in chunks)]
                maxima.append(
                    max(len(row.ids) for row in tokenizer.encode_batch(inputs))
                )
            by_policy[label] = {
                "cases": len(maxima),
                "max_tokens": max(maxima),
                "cases_over_limit": sum(n > limit for n in maxima),
            }
        outcome[dataset] = by_policy
    return {"wordpiece_budget": limit, "datasets": outcome}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    args = parser.parse_args()
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    matrix = Matrix.model_validate(yaml.safe_load(MATRIX.read_bytes()))
    datasets, _ = _datasets(matrix, Path("runs/task010b/minilm"))
    result = measure(tokenizer, datasets, matrix)
    print(json.dumps(result, indent=2))
    if any(v["compact"]["cases_over_limit"] for v in result["datasets"].values()):
        raise SystemExit("Compact preset exceeds the WordPiece budget")


if __name__ == "__main__":
    main()
