"""Prepare Task 005 benchmark splits from local, checksum-verified snapshots."""

import argparse
import json
from collections import Counter
from pathlib import Path

from raglab.datasets.acquisition import (
    atomic_write,
    checksum,
    json_bytes,
    verified_download,
)
from raglab.datasets.prepared import (
    Candidate,
    PassageDocument,
    isolated_splits,
    load_prepared,
    make_candidate,
    write_split,
)
from raglab.datasets.public import (
    hotpot_candidates,
    ragbench_candidates,
    squad_candidates,
)
from raglab.evaluation.geoai import normalized_words, read_jsonl
from raglab.utilities.artifacts import fingerprint

TARGETS = {
    "ragbench": (21, 54),
    "geoai": (29, 71),
    "squad": (29, 71),
    "hotpotqa": (21, 54),
}
EXPANSION = "geoai-expanded-task005-v1"


def geoai_candidates(
    data: Path, labels_path: Path, exclusions: Counter
) -> tuple[list[Candidate], list[str], dict]:
    """Use only newly acquired, warning-free HTML from the separate snapshot."""
    development = data / "benchmarks/geoai-pilot-v1/revisions/geoai-dev-v2/cases.jsonl"
    prior = read_jsonl(development) if development.is_file() else []
    corpus = data / "processed/geoai" / EXPANSION
    manifest_path = corpus / "manifest.json"
    if not manifest_path.is_file() or not labels_path.is_file():
        exclusions["no_local_expansion_or_provisional_labels"] += 1
        return [], [row["question"] for row in prior], {}
    manifest = json.loads(manifest_path.read_bytes())
    for name, digest in manifest["sidecars"].items():
        if checksum(corpus / name) != digest:
            raise ValueError(f"GeoAI expansion sidecar mismatch: {name}")
    rows = read_jsonl(corpus / "metadata.jsonl")
    sections = read_jsonl(corpus / "sections.jsonl")
    actual = fingerprint(
        [
            manifest["recipe"],
            [
                {key: value for key, value in row.items() if key != "processing_ms"}
                for row in rows
            ],
            sections,
        ]
    )
    if actual != manifest["fingerprint"]:
        raise ValueError("GeoAI expansion fingerprint mismatch")
    original = data / "processed/geoai/geoai-pilot-v1/metadata.jsonl"
    if not original.is_file() or not prior:
        raise ValueError(
            "Existing GeoAI Dev and corpus boundaries are required to add held-out labels"
        )
    old = {row["source_document_id"] for row in read_jsonl(original)}
    rights_cleared = {}
    docs = {}
    for row in rows:
        if row["eligibility"] != "eligible" or row["warnings"]:
            continue
        path = (corpus / row["path"]).resolve()
        if (
            path.parent != corpus.resolve() / "documents"
            or checksum(path) != row["processed_sha256"]
        ):
            raise ValueError("GeoAI source checksum or path mismatch")
        document_id = row["processed_document_id"]
        rights_cleared[document_id] = {
            "path": row["path"],
            "sha256": row["processed_sha256"],
        }
        if row["source_document_id"] in old or row["page_count"] is not None:
            continue
        text = path.read_bytes().decode("utf-8")
        doc = PassageDocument(
            path.name,
            text,
            row["url"],
            frozenset({f"passage:{fingerprint(normalized_words(text))}"}),
        )
        if doc.id != document_id:
            raise ValueError("GeoAI source ID mismatch")
        docs[row["slug"]] = doc

    candidates = []
    for row in read_jsonl(labels_path):
        try:
            doc = docs[row["slug"]]
            groups = []
            for quote in row["quotes"]:
                start = doc.text.index(quote)
                if doc.text.find(quote, start + 1) >= 0:
                    raise ValueError("Ambiguous GeoAI quote")
                span = doc.span(start, start + len(quote))
                if not any(
                    sec["processed_document_id"] == doc.id
                    and sec["start_char"]
                    <= span.start_char
                    < span.end_char
                    <= sec["end_char"]
                    for sec in sections
                ):
                    raise ValueError("GeoAI quote crosses canonical sections")
                groups.append([span])
            candidates.append(
                make_candidate(
                    "geoai",
                    row["id"],
                    row["question"],
                    row["answer"],
                    [doc],
                    groups,
                    absence_scope="specified_rasterio_guide"
                    if row["answer"] == "ABSTAIN"
                    else None,
                    review_status="provisional_ai_assisted",
                )
            )
        except (KeyError, ValueError):
            exclusions["invalid_geoai_label_or_evidence"] += 1
    clean = {
        "recipe": "geoai-warning-free-document-view-v1",
        "canonical_corpus_fingerprint": manifest["fingerprint"],
        "canonical_documents": manifest["documents"],
        "excluded_by_rights_gate": manifest["excluded"],
        "documents": rights_cleared,
    }
    clean["corpus_fingerprint"] = fingerprint(clean)
    return candidates, [row["question"] for row in prior], clean


def prepare(data: Path, ragbench_limit: int, geoai_labels: Path) -> dict:
    output = data / "benchmarks/prepared/task005-v1"
    exclusions = {dataset: Counter() for dataset in TARGETS}
    inputs, payloads = {}, {}
    expected_licenses = {
        "squad": "CC-BY-SA-4.0",
        "hotpotqa": "CC-BY-SA-4.0",
        "ragbench": "CC-BY-4.0",
    }
    for name, license_name in expected_licenses.items():
        path, receipt = verified_download(data, name, ragbench_limit)
        if receipt["license"] != license_name or (
            name == "ragbench"
            and receipt["upstream_license"] != "CC-BY-SA-4.0 (HotpotQA)"
        ):
            raise ValueError(f"Unexpected license for {name}")
        inputs[name] = {
            key: receipt[key]
            for key in (
                "path",
                "sha256",
                "version",
                "url",
                "license",
                "upstream_license",
            )
        }
        payloads[name] = json.loads(path.read_bytes())
    hotpot = payloads["hotpotqa"]
    ragbench = list(
        ragbench_candidates(payloads["ragbench"], hotpot, exclusions["ragbench"])
    )
    reserved = frozenset(
        case.case.case_id.removeprefix("ragbench-") for case in ragbench
    )
    geoai, development_questions, clean = geoai_candidates(
        data, geoai_labels, exclusions["geoai"]
    )
    pools = {
        "ragbench": ragbench,
        "geoai": geoai,
        "squad": list(squad_candidates(payloads["squad"], exclusions["squad"])),
        "hotpotqa": list(
            hotpot_candidates(hotpot, exclusions["hotpotqa"], reserved=reserved)
        ),
    }
    quotas = dict(TARGETS)
    for name in ("ragbench", "geoai"):
        if (available := len(pools[name])) < sum(quotas[name]):
            validation = round(available * 2 / 7)
            quotas[name] = (validation, available - validation)
    selected, leakage = isolated_splits(
        pools, quotas, development_questions=development_questions
    )
    if clean:
        atomic_write(output / "geoai-retrieval-corpus.json", json_bytes(clean))
        inputs["geoai"] = {
            "corpus_fingerprint": clean["corpus_fingerprint"],
            "provisional_labels_sha256": checksum(geoai_labels),
        }
    summaries = {}
    source_groups = {"validation": set(), "held-out": set()}
    for dataset in TARGETS:
        exclusions[dataset].update(leakage.get(dataset, {}))
        summaries[dataset] = {}
        for split in ("validation", "held-out"):
            cases = selected.get((dataset, split), [])
            location = output / dataset / split
            manifest = write_split(location, cases, dataset=dataset, split=split)
            verified = list(load_prepared(location))
            if len(verified) != len(cases):
                raise ValueError("Split failed the verification round trip")
            source_groups[split].update(
                group
                for source in manifest["documents"].values()
                for group in source["split_groups"]
            )
            summaries[dataset][split] = {
                key: manifest[key]
                for key in (
                    "cases",
                    "unanswerable",
                    "corpus_fingerprint",
                    "dataset_fingerprint",
                )
            } | {"documents": len(manifest["documents"])}
    if source_groups["validation"] & source_groups["held-out"]:
        raise ValueError("Prepared manifests share source groups across splits")
    report = {
        "inputs": inputs,
        "counts": summaries,
        "exclusions": exclusions,
        "geoai_dev_cases_kept_separate": len(development_questions),
        "geoai_canonical_documents": clean.get("canonical_documents"),
        "geoai_retrieval_documents": len(clean["documents"]) if clean else None,
    }
    atomic_write(output / "manifest.json", json_bytes(report))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--ragbench-limit", type=int, default=12)
    parser.add_argument("--geoai-labels", type=Path)
    args = parser.parse_args()
    labels = (
        args.geoai_labels
        or args.data_dir / "benchmarks/prepared/geoai-task005-labels.jsonl"
    )
    try:
        print(
            json_bytes(prepare(args.data_dir, args.ragbench_limit, labels)).decode(),
            end="",
        )
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.exit(1, f"Dataset preparation: {exc}\n")


if __name__ == "__main__":
    main()
