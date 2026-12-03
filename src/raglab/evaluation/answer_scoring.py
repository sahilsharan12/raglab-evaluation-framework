"""Deterministic lexical, quantity, and abstention scores for saved answers."""

import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from decimal import Decimal
from fractions import Fraction

_DASHES = str.maketrans({"−": "-", "–": "-", "—": "-", "’": "'"})
_TOKEN = re.compile(
    r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)|[^\W\d]+(?:'[^\W\d]+)*|[+*/=×%<>-]", re.UNICODE
)
_NUM = r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:e[+-]?\d{1,3})?"
_UNIT = r"(?:[a-zA-Z]+|%)"
_QUANTITY = re.compile(rf"^({_NUM})(?:\s*(?:-|to)\s*({_NUM}))?\s*({_UNIT})?$", re.ASCII)
_SHAPE = re.compile(r"^(\d+)\s*[×x]\s*(\d+)$")
_UNITS = {
    "m": ("length", "1"),
    "meter": ("length", "1"),
    "meters": ("length", "1"),
    "metre": ("length", "1"),
    "metres": ("length", "1"),
    "km": ("length", "1000"),
    "cm": ("length", "0.01"),
    "mm": ("length", "0.001"),
    "mHz": ("frequency", "0.001"),
    "Hz": ("frequency", "1"),
    "kHz": ("frequency", "1000"),
    "MHz": ("frequency", "1000000"),
    "GHz": ("frequency", "1000000000"),
    "s": ("time", "1"),
    "seconds": ("time", "1"),
    "ms": ("time", "0.001"),
    "%": ("percentage", "1"),
}


def _text(text: str) -> str:
    return unicodedata.normalize("NFKC", text).translate(_DASHES).strip()


def tokens(text: str) -> list[str]:
    return [
        token if token in {"mHz", "Hz", "kHz", "MHz", "GHz"} else token.casefold()
        for token in _TOKEN.findall(_text(text))
    ]


def normalized_exact_match(prediction: str, reference: str) -> bool:
    """Ignore cosmetic prose variation while retaining numbers and operators."""
    a = tokens(prediction)
    return bool(a) and a == tokens(reference)


def token_f1(prediction: str, reference: str) -> float:
    a, b = Counter(tokens(prediction)), Counter(tokens(reference))
    count = a.total() + b.total()
    return 2 * (a & b).total() / count if count else 0.0


def _quantity(text: str) -> tuple[str, tuple[Fraction, ...]] | None:
    value = _text(text).removesuffix(".").rstrip()
    if len(value) > 128:
        return None
    if shape := _SHAPE.fullmatch(value):
        return "ordered_shape", tuple(Fraction(item) for item in shape.groups())
    match = _QUANTITY.fullmatch(value)
    if match is None:
        return None
    first, second, unit = match.groups()
    if unit is None:
        dimension, factor = "unitless", "1"
    elif unit in _UNITS:
        dimension, factor = _UNITS[unit]
    else:
        return None
    values = tuple(
        Fraction(Decimal(item)) * Fraction(factor)
        for item in (first, second)
        if item is not None
    )
    if len(values) == 2 and values[0] > values[1]:
        return None
    return dimension, values


def numerical_match(prediction: str, reference: str) -> bool | None:
    """Compare standalone supported quantities exactly, or return None if unsafe."""
    a, b = _quantity(prediction), _quantity(reference)
    return None if a is None or b is None else a == b


def abstention_scores(
    predicted: Sequence[bool], expected: Sequence[bool]
) -> dict[str, int | float | None]:
    tp = fp = fn = tn = 0
    for guess, gold in zip(predicted, expected, strict=True):
        tp += guess and gold
        fp += guess and not gold
        fn += not guess and gold
        tn += not guess and not gold
    return {
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "true_negative": tn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
    }


_ABSTENTION = re.compile(
    r"^(?:abstain\b|insufficient\b|(?:there is |i have )?insufficient\b|"
    r".{0,110}\b(?:evidence|documents?|context|information)\b.{0,90}"
    r"\b(?:insufficient|does not|do not|doesn't|don't|not provided|not specify|not contain|not state)\b|"
    r"i (?:cannot|can't|am unable to) (?:answer|determine))",
    re.IGNORECASE | re.DOTALL,
)


def detects_abstention(text: str) -> bool:
    return bool(_ABSTENTION.match(text.strip()))
