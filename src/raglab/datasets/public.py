"""Adapters for checksum-verified public QA snapshots."""

from collections import Counter
from collections.abc import Iterator
from dataclasses import replace

from raglab.datasets.prepared import Candidate, make_candidate, passage_document
from raglab.evaluation.geoai import normalized_words


def squad_candidates(payload: dict, exclusions: Counter) -> Iterator[Candidate]:
    if not isinstance(payload, dict) or payload.get("version") != "v2.0":
        raise ValueError("Expected the SQuAD 2.0 schema")
    for article in payload["data"]:
        title = article["title"]
        for paragraph in article["paragraphs"]:
            doc = passage_document(
                "squad",
                paragraph["context"],
                title,
                related=[f"article:{normalized_words(title.replace('_', ' '))}"],
            )
            for row in paragraph["qas"]:
                try:
                    if type(row["is_impossible"]) is not bool or not isinstance(
                        row["answers"], list
                    ):
                        raise ValueError("Invalid SQuAD answer schema")
                    answers = row["answers"]
                    if row["is_impossible"]:
                        if answers:
                            raise ValueError(
                                "Impossible SQuAD row contains gold answers"
                            )
                        yield make_candidate(
                            "squad",
                            row["id"],
                            row["question"],
                            "ABSTAIN",
                            [doc],
                            [],
                            absence_scope="original_squad_paragraph",
                        )
                        continue
                    spans = {}
                    for answer in answers:
                        offset, text = answer["answer_start"], answer["text"]
                        if (
                            type(offset) is not int
                            or not isinstance(text, str)
                            or not text.strip()
                        ):
                            raise ValueError("Invalid SQuAD offset or answer")
                        span = doc.span(offset, offset + len(text))
                        if span.text != text:
                            raise ValueError("SQuAD answer does not match its offset")
                        spans[offset, text] = span
                    # Prefer the most frequent upstream annotation, retaining alternatives.
                    ordered = Counter(
                        answer["text"] for answer in answers
                    ).most_common()
                    if not ordered:
                        raise ValueError("Missing SQuAD answers")
                    yield make_candidate(
                        "squad",
                        row["id"],
                        row["question"],
                        ordered[0][0],
                        [doc],
                        [list(spans.values())],
                        aliases=(text for text, _ in ordered),
                    )
                except (KeyError, TypeError, ValueError):
                    exclusions["invalid_schema_or_evidence"] += 1


def _hotpot_context(row: dict) -> dict[str, list[str]]:
    context = dict(row["context"])
    if len(context) != len(row["context"]) or not context:
        raise ValueError("HotpotQA context titles must be unique")
    for title, sentences in context.items():
        if (
            not isinstance(title, str)
            or not isinstance(sentences, list)
            or any(not isinstance(sentence, str) for sentence in sentences)
        ):
            raise ValueError("Invalid HotpotQA context schema")
    return context


def _hotpot_facts(row: dict, context: dict[str, list[str]]) -> list[tuple[str, int]]:
    facts = []
    for title, index in row["supporting_facts"]:
        if type(index) is not int or not 0 <= index < len(context[title]):
            raise ValueError("HotpotQA supporting fact index is invalid")
        if not context[title][index].strip():
            raise ValueError("HotpotQA supporting fact is blank")
        facts.append((title, index))
    if not facts:
        raise ValueError("Missing HotpotQA supporting facts")
    return list(dict.fromkeys(facts))


def _article(title: str) -> str:
    return f"article:{normalized_words(title.replace('_', ' '))}"


def hotpot_candidates(
    payload: list, exclusions: Counter, *, reserved: frozenset[str] = frozenset()
) -> Iterator[Candidate]:
    if not isinstance(payload, list):
        raise ValueError("Expected the HotpotQA distractor schema")
    for row in payload:
        try:
            if row["_id"] in reserved:
                exclusions["represented_in_ragbench"] += 1
                continue
            context = _hotpot_context(row)
            documents = {
                title: passage_document(
                    "hotpotqa", "".join(sentences), title, related=[_article(title)]
                )
                for title, sentences in context.items()
                if "".join(sentences).strip()
            }
            groups = []
            for title, index in _hotpot_facts(row, context):
                sentences = context[title]
                start = sum(len(sentence) for sentence in sentences[:index])
                groups.append(
                    [documents[title].span(start, start + len(sentences[index]))]
                )
            yield make_candidate(
                "hotpotqa",
                row["_id"],
                row["question"],
                row["answer"],
                documents.values(),
                groups,
            )
        except (KeyError, TypeError, ValueError):
            exclusions["invalid_schema_or_evidence"] += 1


def ragbench_candidates(
    payload: dict, hotpot: list, exclusions: Counter
) -> Iterator[Candidate]:
    """Transfer references only when the upstream ID, question and all facts validate."""
    rows = payload["rows"]
    if payload.get("partial") or [record["row_idx"] for record in rows] != list(
        range(len(rows))
    ):
        raise ValueError("Incomplete RAGBench snapshot")
    upstream = {row["_id"]: row for row in hotpot}
    if len(upstream) != len(hotpot):
        raise ValueError("Ambiguous HotpotQA upstream IDs")
    for record in rows:
        try:
            row = record["row"]
            docs = row["documents"]
            if (
                record.get("truncated_cells")
                or row["dataset_name"].casefold() not in {"hotpotqa", "hotpotqa_test"}
                or not isinstance(row["response"], str)
                or not isinstance(docs, list)
                or not docs
            ):
                raise ValueError("Invalid RAGBench row schema")
            source = upstream.get(row["id"])
            if not source or source["question"] != row["question"]:
                exclusions["no_exact_upstream_question"] += 1
                continue
            context = _hotpot_context(source)
            normalized_docs = {
                normalized_words("".join(sentences)): title
                for title, sentences in context.items()
            }
            documents = []
            for index, text in enumerate(docs):
                title = normalized_docs.get(normalized_words(text))
                documents.append(
                    passage_document(
                        "ragbench",
                        text,
                        title or f"RAGBench HotpotQA passage {index}",
                        related=[_article(title)] if title else [],
                    )
                )
            facts = _hotpot_facts(source, context)
            groups = []
            for title, index in facts:
                quote = context[title][index].strip()
                matches = []
                for doc in documents:
                    start = doc.text.find(quote)
                    if start >= 0:
                        matches.append(doc.span(start, start + len(quote)))
                groups.append(matches)
            if any(not group for group in groups):
                exclusions["missing_upstream_fact_in_ragbench_context"] += 1
                continue
            # Carry the gold Wikipedia title even when the RAGBench passage is shortened.
            titles_by_doc: dict[str, set[str]] = {}
            for (title, _), group in zip(facts, groups, strict=True):
                for span in group:
                    titles_by_doc.setdefault(span.document_id, set()).add(
                        _article(title)
                    )
            documents = [
                replace(doc, groups=doc.groups | titles_by_doc.get(doc.id, set()))
                for doc in documents
            ]
            yield make_candidate(
                "ragbench",
                row["id"],
                row["question"],
                source["answer"],
                documents,
                groups,
                review_status="upstream_answer_and_facts_validated_in_ragbench_context",
            )
        except (AttributeError, KeyError, TypeError, ValueError):
            exclusions["invalid_schema_or_evidence"] += 1
