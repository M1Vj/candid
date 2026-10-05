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

from typing import List, Sequence


def normalize_answer(text: str) -> str:
    """Normalise an answer string for comparison.

    - strip + collapse internal whitespace + lowercase;
    - if the result parses as a float, return a canonical numeric form
      (integers as ``"18"``, non-integers via ``repr``), so ``"18"``,
      ``" 18 "`` and ``"18.0"`` all match.
    """
    collapsed = " ".join(str(text).split()).lower()
    try:
        value = float(collapsed)
    except ValueError:
        return collapsed
    if value.is_integer():
        return str(int(value))
    return repr(value)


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
