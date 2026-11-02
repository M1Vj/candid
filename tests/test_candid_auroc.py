"""Synthetic AUROC compatibility and allocation regressions; no models/data."""
import tracemalloc

import numpy as np
import pytest

from candid.metrics import auroc


def pairwise_reference(scores, labels):
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    pos, neg = scores[labels == 1], scores[labels == 0]
    if not len(pos) or not len(neg):
        return 0.5
    return float((pos[:, None] > neg[None, :]).mean()
                 + 0.5 * (pos[:, None] == neg[None, :]).mean())


@pytest.mark.parametrize('scores,labels', [
    ([], []), ([1], [1]), ([1, 2], [0, 0]),
    ([1, 2], [2, -1]), ([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]),
    ([0.5] * 6, [0, 1, 0, 1, 0, 1]),
    ([0., -0., -0., 0.], [0, 1, 0, 1]),
    ([-np.inf, np.inf, np.inf, -np.inf], [0, 0, 1, 1]),
    ([np.nan, 0.5, 0.5, np.nan], [0, 0, 1, 1]),
    ([np.nan, np.nan], [0, 1]),
    ([np.nan, np.inf, -np.inf, 0], [0, 1, 1, 2]),
])
def test_pairwise_semantics(scores, labels):
    assert auroc(scores, labels) == pairwise_reference(scores, labels)


def test_seeded_ties_permutations_and_ignored_labels():
    rng = np.random.default_rng(108)
    for size in range(1, 81):
        scores = rng.choice([-np.inf, -1., -0., 0.1, 0.5, 1., np.inf, np.nan], size)
        labels = rng.choice([-1, 0, 1, 2], size)
        before_scores, before_labels = scores.copy(), labels.copy()
        expected = pairwise_reference(scores, labels)
        assert auroc(scores, labels) == expected
        perm = rng.permutation(size)
        assert auroc(scores[perm], labels[perm]) == expected
        np.testing.assert_array_equal(scores, before_scores)
        np.testing.assert_array_equal(labels, before_labels)


def test_linear_memory_for_balanced_scores():
    # Baseline needs a 25 MB boolean matrix for each comparison. NumPy's
    # data allocations are traced; leave ample room for linear work arrays.
    scores = np.tile(np.arange(5000, dtype=float), 2)
    labels = np.repeat([0, 1], 5000)
    tracemalloc.start()
    try:
        assert auroc(scores, labels) == 0.5
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 2_000_000, f'Unexpected pairwise-size allocation: {peak}'
