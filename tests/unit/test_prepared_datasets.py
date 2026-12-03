import json
from collections import Counter

import httpx
import pytest

from raglab.config import RagLabConfig
from raglab.datasets.prepared import (
    isolated_splits,
    load_prepared,
    make_candidate,
    passage_document,
    write_split,
)
from raglab.datasets.public import (
    hotpot_candidates,
    ragbench_candidates,
    squad_candidates,
)
from raglab.experiments.dense_benchmark import run_prepared_benchmark
from raglab.pipelines.dense import DensePipeline
from raglab.utilities.ollama import OllamaClient


def squad():
    return {
        "version": "v2.0",
        "data": [
            {
                "title": "Glacier",
                "paragraphs": [
                    {
                        "context": "The ice is blue.",
                        "qas": [
                            {
                                "id": "s1",
                                "question": "What color is the glacial ice?",
                                "is_impossible": False,
                                "answers": [{"text": "blue", "answer_start": 11}],
                            },
                            {
                                "id": "s2",
                                "question": "What is the price of a glacier visit?",
                                "is_impossible": True,
                                "answers": [],
                                "plausible_answers": [
                                    {"text": "blue", "answer_start": 11}
                                ],
                            },
                            {
                                "id": "s3",
                                "question": "What is the mislabeled color?",
                                "is_impossible": False,
                                "answers": [{"text": "red", "answer_start": 11}],
                            },
                        ],
                    }
                ],
            }
        ],
    }


def hotpot():
    return {
        "_id": "h1",
        "question": "Which state contains the peak called Snowcap?",
        "answer": "Utah",
        "context": [
            ["Snowcap", ["Snowcap overlooks Pine City."]],
            ["Pine City", [" Pine City is in Utah."]],
        ],
        "supporting_facts": [["Snowcap", 0], ["Pine City", 0]],
    }


def test_public_adapters_validate_evidence_and_transfer_upstream_answer():
    exclusions = Counter()
    answerable, absent = squad_candidates(squad(), exclusions)
    assert exclusions == {"invalid_schema_or_evidence": 1}
    assert answerable.support.evidence_groups[0][0].text == "blue"
    assert absent.support.evidence_groups == []
    assert absent.support.absence_scope == "original_squad_paragraph"
    hot = hotpot()
    (case,) = hotpot_candidates([hot], Counter())
    assert len(case.support.evidence_groups) == 2
    ex = Counter()
    rag = {
        "rows": [
            {
                "row_idx": 0,
                "row": {
                    "id": "h1",
                    "question": hot["question"],
                    "response": "Generated: Florida.",
                    "dataset_name": "hotpotqa_test",
                    "documents": [
                        "Snowcap overlooks Pine City.",
                        "Pine City is in Utah.",
                    ],
                },
            }
        ]
    }
    (verified,) = ragbench_candidates(rag, [hot], ex)
    assert verified.case.reference_answer == "Utah"
    assert all("Florida" not in doc.text for doc in verified.documents)
    rag["rows"][0]["row"]["documents"].pop()
    assert list(ragbench_candidates(rag, [hot], ex)) == []
    assert ex["missing_upstream_fact_in_ragbench_context"] == 1


def test_split_grouping_and_near_duplicates_are_deterministic():
    def candidate(token, question, source, text):
        doc = passage_document("fixture", text, source, related=[source])
        return make_candidate(
            "fixture", token, question, text, [doc], [[doc.span(0, len(text))]]
        )

    cases = [
        candidate("1", "Where does the first colony reside?", "same", "A town."),
        candidate(
            "2", "Who founded the separate Hill Observatory?", "same", "A person."
        ),
        candidate("3", "When was the railway completed?", "other", "An exact date."),
        candidate(
            "4", "When was the railway project completed?", "third", "Clock time."
        ),
    ]
    quotas = {"fixture": (2, 2)}
    selected, excluded = isolated_splits({"fixture": cases}, quotas)
    assert selected == isolated_splits({"fixture": list(reversed(cases))}, quotas)[0]
    assert excluded["fixture"]["duplicate_question"] == 1
    validation, test = [
        selected.get(("fixture", split), []) for split in ("validation", "held-out")
    ]
    assert {d.source for row in validation for d in row.documents}.isdisjoint(
        {d.source for row in test for d in row.documents}
    )


def test_scoped_runner_prompts_exclude_labels_and_other_splits(tmp_path):
    answerable, abstention = squad_candidates(squad(), Counter())
    validation = tmp_path / "validation"
    held_out = tmp_path / "held-out"
    doc = passage_document("squad", "Private held-out corpus.", "Other")
    hidden = make_candidate(
        "squad",
        "hidden",
        "Which corpus is private?",
        "Private held-out corpus.",
        [doc],
        [[doc.span(0, len(doc.text))]],
    )
    write_split(held_out, [hidden], dataset="squad", split="held-out")
    first = write_split(
        validation, [abstention, answerable], dataset="squad", split="validation"
    )
    second = write_split(
        validation, [answerable, abstention], dataset="squad", split="validation"
    )
    assert first == second
    (held_out / "cases.jsonl").unlink()
    queries = []

    def handler(request):
        payload = json.loads(request.content)
        if request.url.path == "/api/embed":
            return httpx.Response(
                200, json={"embeddings": [[1, 0] for _ in payload["input"]]}
            )
        prompt = json.loads(payload["prompt"])
        queries.append(prompt["question"])
        assert set(prompt) == {"question", "evidence"}
        assert [item["text"] for item in prompt["evidence"]] == ["The ice is blue."]
        return httpx.Response(200, json={"response": '{"answer":"blue"}', "done": True})

    config = RagLabConfig()
    with OllamaClient(config.ollama, transport=httpx.MockTransport(handler)) as client:
        cases = run_prepared_benchmark(
            DensePipeline(client, config.dense), validation, run_id="test"
        )
    assert len(queries) == 2
    assert cases[0].metrics["complete_evidence_at_k"] == 1
    assert cases[1].metrics == {}
    (validation / "support.jsonl").write_text("corrupt", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        list(load_prepared(validation))
