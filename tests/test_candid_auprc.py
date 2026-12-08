"""Threshold-based AP regressions; no sklearn or model execution required."""

import itertools

import numpy as np
import pytest

from candid import metrics as M


def _threshold_ap(scores, labels):
    # Independent oracle: rescan each threshold, no sorting rows/cumulative sum.
    positives = sum(label == 1 for label in labels)
    if not positives:
        return 0.0
    result, previous_tp = 0.0, 0
    for threshold in sorted(set(scores), reverse=True):
        selected = [label for score, label in zip(scores, labels) if score >= threshold]
        tp = sum(label == 1 for label in selected)
        result += (tp - previous_tp) / positives * (tp / len(selected))
        previous_tp = tp
    return result


@pytest.mark.parametrize("labels", [[1, 0], [0, 1]])
def test_all_tied_scores_equal_prevalence(labels):
    assert M.auprc([0.5, 0.5], labels) == 0.5


def test_mixed_ties_all_permutations():
    scores, labels = [0.9, 0.9, 0.5, 0.5, 0.1], [1, 0, 1, 0, 1]
    # Two equal-size mixed groups then a positive: AP = 1/6 + 1/6 + 1/5.
    for order in itertools.permutations(range(5)):
        assert M.auprc([scores[i] for i in order], [labels[i] for i in order]) == pytest.approx(8 / 15)


def test_exhaustive_small_binary_inputs():
    for n in range(1, 5):
        for scores in itertools.product([-1.0, 0.0, 1.0], repeat=n):
            for labels in itertools.product([0, 1], repeat=n):
                assert M.auprc(scores, labels) == pytest.approx(_threshold_ap(scores, labels))


@pytest.mark.parametrize("scores, labels, expected", [
    ([], [], 0.0), ([0.5], [0], 0.0), ([0.5], [1], 1.0),
    ([1, 1, 0], [1, 1, 1], 1.0), ([1, 1, 0], [0, 0, 0], 0.0),
    ([0.9, 0.8, 0.3, 0.1], [1, 0, 1, 0], 5 / 6),
    ([0.0, -0.0], [1, 0], 0.5),
])
def test_degenerate_and_untied_cases(scores, labels, expected):
    assert M.auprc(scores, labels) == pytest.approx(expected)


def test_numpy_dtypes_and_noncontiguous_inputs():
    for dtype in [np.float16, np.float32, np.float64]:
        scores = np.array([0.75, 9, 0.75, 9, 0.25, 9], dtype=dtype)[::2]
        labels = np.array([True, False, True])
        assert M.auprc(scores, labels) == pytest.approx(7 / 12)
