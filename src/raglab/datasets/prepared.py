"""Build scoped benchmark inputs with passage evidence and isolated splits."""

import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from hashlib import sha256
from pathlib import Path

from pydantic import Field

from raglab.datasets.acquisition import atomic_write, checksum, json_bytes
from raglab.evaluation.geoai import normalized_words, read_jsonl
from raglab.ingestion.text import text_document_id
from raglab.schemas import BenchmarkCase, EvidencePassage, Record
from raglab.utilities.artifacts import fingerprint


@dataclass(frozen=True)
class PassageDocument:
    filename: str
    text: str
    source: str
    groups: frozenset[str]

    @property
    def id(self) -> str:
        return text_document_id(self.filename, self.text)

    def span(self, start: int, end: int) -> EvidencePassage:
        if not 0 <= start < end <= len(self.text):
            raise ValueError("Evidence is outside its source document")
        return EvidencePassage(
            document_id=self.id,
            start_char=start,
            end_char=end,
            text=self.text[start:end],
        )


def passage_document(
    dataset: str, text: str, source: str, *, related: Iterable[str] = ()
) -> PassageDocument:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Blank or invalid document")
    digest = fingerprint(text)
    return PassageDocument(
        f"{dataset}-{digest}.txt",
        text,
        source,
        frozenset({f"passage:{fingerprint(normalized_words(text))}", *related}),
    )


class Support(Record):
    case_id: str
    evidence_groups: list[list[EvidencePassage]]
    answer_aliases: list[str] = Field(default_factory=list)
    absence_scope: str | None = None
    review_status: str = "upstream_annotated"


@dataclass(frozen=True)
class Candidate:
    dataset: str
    case: BenchmarkCase
    documents: tuple[PassageDocument, ...]
    support: Support


def make_candidate(
    dataset: str,
    upstream_id: str,
    question: str,
    answer: str,
    documents: Iterable[PassageDocument],
    groups: list[list[EvidencePassage]],
    *,
    aliases: Iterable[str] = (),
    absence_scope: str | None = None,
    review_status: str = "upstream_annotated",
) -> Candidate:
    by_id: dict[str, PassageDocument] = {}
    for doc in documents:
        doc_id = doc.id
        if existing := by_id.get(doc_id):
            by_id[doc_id] = replace(existing, groups=existing.groups | doc.groups)
        else:
            by_id[doc_id] = doc
    docs = tuple(by_id.values())
    corpus = {doc.id: doc.text for doc in docs}
    if (
        not docs
        or any(not group for group in groups)
        or bool(absence_scope) != (answer == "ABSTAIN")
        or bool(groups) != (answer != "ABSTAIN")
    ):
        raise ValueError("Inconsistent evidence or corpus-relative absence")
    for group in groups:
        for span in group:
            if (
                corpus.get(span.document_id, "")[span.start_char : span.end_char]
                != span.text
            ):
                raise ValueError("Evidence does not match scoped canonical text")
    case_id = f"{dataset}-{upstream_id}"
    return Candidate(
        dataset,
        BenchmarkCase(
            case_id=case_id,
            question=question,
            reference_answer=answer,
            expected_source_ids=sorted(
                {span.document_id for group in groups for span in group}
            ),
        ),
        docs,
        Support(
            case_id=case_id,
            evidence_groups=groups,
            answer_aliases=sorted(set(aliases) - {answer}),
            absence_scope=absence_scope,
            review_status=review_status,
        ),
    )


def _similar(a: str, b: str, aa: set[str], bb: set[str]) -> bool:
    if a == b or len(aa & bb) / max(1, len(aa | bb)) >= 0.82:
        return True
    return (
        min(len(a), len(b)) >= 0.81 * max(len(a), len(b))
        and SequenceMatcher(None, a, b, autojunk=False).ratio() >= 0.90
    )


def isolated_splits(
    pools: dict[str, list[Candidate]],
    quotas: dict[str, tuple[int, int]],
    *,
    development: Iterable[Candidate] = (),
    development_questions: Iterable[str] = (),
) -> tuple[dict[tuple[str, str], list[Candidate]], dict[str, Counter]]:
    """Assign connected source groups together, rejecting conflicts with prior splits."""
    assignments: dict[str, str] = {}
    selected = defaultdict(list)
    exclusions = defaultdict(Counter)
    seen_ids = set()
    seen_questions = [
        (norm, set(norm.split()))
        for question in development_questions
        if (norm := normalized_words(question))
    ]

    def source_groups(candidate: Candidate) -> set[str]:
        return {key for doc in candidate.documents for key in doc.groups}

    for candidate in development:
        for group in source_groups(candidate):
            assignments[group] = "development"
        norm = normalized_words(candidate.case.question)
        seen_questions.append((norm, set(norm.split())))

    # Reserve the small, less replaceable pools before selecting from large upstream sets.
    for dataset, candidates in pools.items():
        validation, held_out = quotas[dataset]
        limits = {"validation": validation, "held-out": held_out}
        ordered = sorted(
            candidates, key=lambda case: fingerprint(["task005", case.case.case_id])
        )
        for candidate in ordered:
            case = candidate.case
            available = [
                split
                for split, limit in limits.items()
                if len(selected[dataset, split]) < limit
            ]
            if not available:
                exclusions[dataset]["outside_quota"] += 1
                continue
            groups = source_groups(candidate)
            occupied = {assignments[key] for key in groups if key in assignments}
            splits = [split for split in available if not (occupied - {split})]
            if not splits:
                exclusions[dataset]["source_split_conflict"] += 1
                continue
            norm = normalized_words(case.question)
            words = set(norm.split())
            if (
                case.case_id in seen_ids
                or not norm
                or any(
                    _similar(norm, other, words, other_words)
                    for other, other_words in seen_questions
                )
            ):
                exclusions[dataset]["duplicate_question"] += 1
                continue
            split = max(
                splits,
                key=lambda item: (
                    (limits[item] - len(selected[dataset, item])) / limits[item]
                ),
            )
            for group in groups:
                assignments[group] = split
            selected[dataset, split].append(candidate)
            seen_questions.append((norm, words))
            seen_ids.add(case.case_id)
    return dict(selected), dict(exclusions)


def _publish(path: Path, data: bytes) -> str:
    digest = sha256(data).hexdigest()
    if not path.is_file() or checksum(path) != digest:
        atomic_write(path, data)
    return digest


def _jsonl(rows: Iterable[dict]) -> bytes:
    return b"".join(map(json_bytes, rows))


def write_split(
    output: Path, candidates: list[Candidate], *, dataset: str, split: str
) -> dict:
    """Persist one split's labels, query scopes, and text-only retrieval documents."""
    candidates = sorted(candidates, key=lambda row: row.case.case_id)
    docs = {doc.id: doc for candidate in candidates for doc in candidate.documents}
    related: dict[str, set[str]] = defaultdict(set)
    for candidate in candidates:
        for doc in candidate.documents:
            related[doc.id].update(doc.groups)
    sources = {}
    for doc_id, doc in sorted(docs.items()):
        relative = f"documents/{doc.filename}"
        sources[doc_id] = {
            "path": relative,
            "sha256": _publish(output / relative, doc.text.encode("utf-8")),
            "source": doc.source,
            "split_groups": sorted(related[doc_id]),
        }
    files = {
        "cases.jsonl": _jsonl(row.case.model_dump(mode="json") for row in candidates),
        "support.jsonl": _jsonl(
            row.support.model_dump(mode="json") for row in candidates
        ),
        "scopes.jsonl": _jsonl(
            {
                "case_id": row.case.case_id,
                "document_ids": [doc.id for doc in row.documents],
            }
            for row in candidates
        ),
    }
    manifest = {
        "recipe": "raglab-prepared-v1",
        "dataset": dataset,
        "split": split,
        "cases": len(candidates),
        "unanswerable": sum(
            row.support.absence_scope is not None for row in candidates
        ),
        "documents": sources,
        "files": {name: _publish(output / name, data) for name, data in files.items()},
    }
    manifest["corpus_fingerprint"] = fingerprint(sources)
    manifest["dataset_fingerprint"] = fingerprint(manifest)
    _publish(output / "manifest.json", json_bytes(manifest))
    return manifest


def load_prepared(
    directory: Path,
) -> Iterator[tuple[BenchmarkCase, tuple[Path, ...], Support]]:
    """Validate only the explicitly chosen split and recover each case's index inputs."""
    manifest = json.loads((directory / "manifest.json").read_bytes())
    if manifest.pop("dataset_fingerprint") != fingerprint(manifest):
        raise ValueError("Prepared dataset fingerprint mismatch")
    if manifest["recipe"] != "raglab-prepared-v1":
        raise ValueError("Unsupported prepared dataset recipe")
    if manifest["corpus_fingerprint"] != fingerprint(manifest["documents"]):
        raise ValueError("Prepared corpus fingerprint mismatch")
    for name in ("cases.jsonl", "support.jsonl", "scopes.jsonl"):
        if checksum(directory / name) != manifest["files"][name]:
            raise ValueError(f"Prepared dataset checksum mismatch: {name}")
    by_id = {}
    for doc_id, item in manifest["documents"].items():
        path = (directory / item["path"]).resolve()
        if (
            path.parent != (directory.resolve() / "documents")
            or checksum(path) != item["sha256"]
        ):
            raise ValueError("Prepared corpus document path or checksum mismatch")
        text = path.read_bytes().decode("utf-8")
        if text_document_id(path.name, text) != doc_id:
            raise ValueError("Prepared document ID mismatch")
        by_id[doc_id] = (path, text)

    cases = [
        BenchmarkCase.model_validate(row)
        for row in read_jsonl(directory / "cases.jsonl")
    ]
    ids = {case.case_id for case in cases}
    supports = [
        Support.model_validate(row) for row in read_jsonl(directory / "support.jsonl")
    ]
    scopes = read_jsonl(directory / "scopes.jsonl")
    if not (
        len(ids) == manifest["cases"] == len(cases) == len(supports) == len(scopes)
        and {row.case_id for row in supports}
        == {row["case_id"] for row in scopes}
        == ids
    ):
        raise ValueError("Prepared case IDs do not align")
    support_by_id = {row.case_id: row for row in supports}
    scope_by_id = {row["case_id"]: row["document_ids"] for row in scopes}

    for case in cases:
        support = support_by_id[case.case_id]
        doc_ids = scope_by_id[case.case_id]
        passages = [span for group in support.evidence_groups for span in group]
        if (
            not doc_ids
            or len(set(doc_ids)) != len(doc_ids)
            or not set(doc_ids) <= by_id.keys()
            or {span.document_id for span in passages} != set(case.expected_source_ids)
            or any(not group for group in support.evidence_groups)
            or bool(support.absence_scope) != (case.reference_answer == "ABSTAIN")
        ):
            raise ValueError(f"Invalid scope or evidence groups for {case.case_id}")
        for span in passages:
            if (
                span.document_id not in doc_ids
                or by_id[span.document_id][1][span.start_char : span.end_char]
                != span.text
            ):
                raise ValueError(f"Invalid canonical evidence for {case.case_id}")
        yield case, tuple(by_id[doc_id][0] for doc_id in doc_ids), support
