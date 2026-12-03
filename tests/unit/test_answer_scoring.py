import pytest

from raglab.evaluation.answer_scoring import (
    abstention_scores,
    normalized_exact_match,
    numerical_match,
    token_f1,
)


def test_lexical_metrics_keep_meaningful_tokens():
    assert normalized_exact_match("Source, and DESTINATION.", "source and destination")
    assert normalized_exact_match("−0.5", "-0.5")
    assert not normalized_exact_match("-crop_to_cutline", "crop_to_cutline")
    assert not normalized_exact_match("1 MHz", "1 mHz")
    assert not normalized_exact_match("5 + 2", "5 - 2")
    assert not normalized_exact_match("", "")
    assert token_f1("red red blue", "red blue blue") == pytest.approx(2 / 3)
    assert token_f1("", "") == 0.0


@pytest.mark.parametrize(
    ("prediction", "reference", "expected"),
    [
        ("4–8 GHz", "4000 to 8000 MHz", True),
        ("0.50", "0.5", True),
        ("-0.5", "0.5", False),
        ("1 mHz", "1 MHz", False),
        ("4–8", "4–8 GHz", False),
        ("10 m", "10 s", False),
        ("1.25 km", "1250 metres", True),
        ("10%", "0.10", False),
        ("200 × 300", "200 x 300", True),
        ("300 × 200", "200 x 300", False),
        ("The result is 0.5", "0.5", None),
        ("10 packets", "10 packets", None),
        ("8–4 GHz", "4–8 GHz", None),
        (
            "10000000000000000000000000000.1 m",
            "10000000000000000000000000000.2 m",
            False,
        ),
    ],
)
def test_conservative_numerical_matching(prediction, reference, expected):
    assert numerical_match(prediction, reference) is expected


def test_abstention_confusion_and_undefined_metrics():
    metrics = abstention_scores([True, True, False, False], [True, False, True, False])
    assert metrics == {
        "true_positive": 1,
        "false_positive": 1,
        "false_negative": 1,
        "true_negative": 1,
        "precision": 0.5,
        "recall": 0.5,
        "f1": 0.5,
    }
    empty = abstention_scores([False], [False])
    assert empty["precision"] is empty["recall"] is empty["f1"] is None
    with pytest.raises(ValueError):
        abstention_scores([True], [])
