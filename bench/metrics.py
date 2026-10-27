"""Option-set recall (R@K): pure functions, stdlib only.

Definition (CANDID design of record): for a corpus of items, R@K is the
fraction of items whose gold answer is present in the first K candidate
options the system considered. For a closed-set decision model R@K is fixed
by whoever wrote the prompt; for CANDID it is a learned, measurable quantity
hypothesised to predict accuracy across the evaluation/simulation boundary.

Matching is done on normalised strings: surrounding whitespace stripped,
internal whitespace collapsed, lowercased, with numeric answers compared by
value (``"18"`` matches ``"18.0"``) so that formatting variants of the same
computed answer count as a hit.
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation, localcontext
from typing import List, Sequence


def normalize_answer(text: str) -> str:
    """Normalise an answer string for comparison.

    Collapse whitespace and lowercase text. Float parsing gates the legacy
    numeric grammar, but finite values are compared as exact decimals, not
    rounded binary floats. Signed zero becomes "0"; explicit inf/nan aliases
    retain their legacy forms. Decimal exponents outside the parser's range
    fall back to the collapsed text.

    Tuple-based formatting neither rounds nor changes the caller's decimal
    context. Adjusted exponents from -6 through 20 use fixed notation (e.g.
    "18", "2.5"); others use scientific notation. Output size is linear in
    the input coefficient length, never in the exponent's magnitude.
    """
    collapsed = " ".join(str(text).split()).lower()
    try:
        legacy_value = float(collapsed)
    except ValueError:
        return collapsed
    try:
        # A local trap makes out-of-range parsing predictable even when the
        # caller disables InvalidOperation, without leaking flags to it.
        with localcontext() as context:
            context.traps[InvalidOperation] = True
            value = Decimal(collapsed)
    except InvalidOperation:
        return collapsed
    if not value.is_finite():
        return repr(legacy_value)
    sign, digits, exponent = value.as_tuple()
    if not any(digits):
        return "0"
    end = len(digits)
    while digits[end - 1] == 0:
        end -= 1
    exponent += len(digits) - end
    coefficient = "".join(str(digit) for digit in digits[:end])
    adjusted = exponent + end - 1
    prefix = "-" if sign else ""
    if -6 <= adjusted <= 20:
        point = end + exponent
        if point <= 0:
            body = "0." + "0" * (-point) + coefficient
        elif point >= end:
            body = coefficient + "0" * (point - end)
        else:
            body = coefficient[:point] + "." + coefficient[point:]
    else:
        body = coefficient[0]
        if end > 1:
            body += "." + coefficient[1:]
        body += f"e{adjusted:+d}"
    return prefix + body


def option_hit(gold_answer: str, predicted_options: Sequence[str]) -> bool:
    """True iff the normalised gold answer equals any normalised option."""
    gold = normalize_answer(gold_answer)
    return any(normalize_answer(option) == gold for option in predicted_options)


def hits_at_k(
    gold_answers: Sequence[str],
    predicted_option_sets: Sequence[Sequence[str]],
    k: int,
) -> List[bool]:
    """Per-item hit flags considering only the first ``k`` options.

    - ``k == 0``: no options are considered, so every item is a miss.
    - ``k`` larger than a predicted set (``k > K``) uses the whole set.
    - negative ``k`` raises ``ValueError``; mismatched input lengths raise
      ``ValueError``.
    """
    if not isinstance(k, int) or isinstance(k, bool):
        raise ValueError(f"k must be an int, got {k!r}")
    if k < 0:
        raise ValueError(f"k must be >= 0, got {k}")
    golds = list(gold_answers)
    option_sets = list(predicted_option_sets)
    if len(golds) != len(option_sets):
        raise ValueError(
            f"length mismatch: {len(golds)} golds vs {len(option_sets)} option sets"
        )
    if k == 0:
        return [False] * len(golds)
    return [option_hit(gold, list(options)[:k]) for gold, options in zip(golds, option_sets)]


def option_set_recall_at_k(
    gold_answers: Sequence[str],
    predicted_option_sets: Sequence[Sequence[str]],
    k: int,
) -> float:
    """Corpus-level option-set recall R@K: mean of :func:`hits_at_k`.

    Empty input returns ``0.0`` (recall over no items is defined as zero here
    so smoke runs never crash; the per-item list is empty either way).
    """
    hits = hits_at_k(gold_answers, predicted_option_sets, k)
    if not hits:
        return 0.0
    return sum(hits) / len(hits)
