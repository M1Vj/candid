"""Synthetic finite-sample boundary regressions; no model execution."""

import json
import math

import numpy as np
import pytest

from candid.conformal import SplitConformalAbstainer


@pytest.mark.parametrize("n,alpha", [(1, 0.1), (2, 0.1), (8, 0.1), (1, 0.2), (3, 0.2), (8, 0.01)])
def test_corrected_rank_overflow_returns_score_ceiling(n, alpha):
    c = SplitConformalAbstainer(alpha)
    qhat = c.fit(np.tile([0.75, 0.25], (n, 1)), np.zeros(n, dtype=int))
    assert qhat == 1.0
    assert c.is_fitted and c.qhat_ == qhat
    probs = np.array([[1.0, 0.0], [0.0, 1.0], [0.25, 0.75]])
    assert c.prediction_sets(probs) == [{0, 1}] * 3
    assert c.should_abstain(probs).tolist() == [True] * 3


@pytest.mark.parametrize("n,alpha", [(1, 0.1), (3, 0.1), (8, 0.1), (3, 0.2)])
def test_exchangeable_leave_one_out_overflow_covers_every_gold(n, alpha):
    denominator = 2 ** math.ceil(math.log2(n + 2))
    p0 = np.arange(1, n + 2, dtype=float) / denominator
    probs = np.column_stack([p0, 1.0 - p0])
    covered = 0
    for held_out in range(n + 1):
        c = SplitConformalAbstainer(alpha)
        c.fit(np.delete(probs, held_out, axis=0), np.zeros(n, dtype=int))
        covered += 0 in c.prediction_sets(probs[[held_out]])[0]
    # Each held-out member is equiprobable under a uniform random permutation.
    assert covered == n + 1
    assert covered / (n + 1) >= 1.0 - alpha


@pytest.mark.parametrize("n,alpha,expected", [(8, 0.1, 1.0), (9, 0.1, 0.25), (3, 0.24, 1.0), (3, 0.25, 0.25), (3, 0.26, 0.25)])
def test_threshold_rank_boundary(n, alpha, expected):
    c = SplitConformalAbstainer(alpha)
    assert c.fit(np.tile([0.75, 0.25], (n, 1)), np.zeros(n, dtype=int)) == expected


@pytest.mark.parametrize("n,alpha", [(4, 0.2), (5, 0.2), (9, 0.1), (20, 0.1), (20, 0.5), (101, 0.9)])
def test_finite_rank_matches_unchanged_estimator_exactly(n, alpha):
    rng = np.random.RandomState(n)
    probs = rng.uniform(0.01, 1.0, size=(n, 4))
    probs /= probs.sum(axis=1, keepdims=True)
    labels = np.arange(n) % 4
    scores = 1.0 - probs[np.arange(n), labels]
    level = float(np.ceil((n + 1) * (1.0 - alpha)) / n)
    assert level <= 1.0
    expected = float(np.quantile(scores, min(max(level, 0.0), 1.0), method="higher"))
    c = SplitConformalAbstainer(alpha)
    assert c.fit(probs, labels) == expected
    probe = probs[[0, -1]]
    expected_sets = [set(np.flatnonzero(row >= 1.0 - expected).tolist()) for row in probe]
    assert c.prediction_sets(probe) == expected_sets


@pytest.mark.parametrize("classes", [1, 2, 3, 5])
def test_complete_set_respects_singleton_rule(classes):
    c = SplitConformalAbstainer(0.1)
    calibration = np.zeros((1, classes))
    calibration[0, 0] = 1.0
    assert c.fit(calibration, np.array([0])) == 1.0
    probs = np.eye(classes)
    assert c.prediction_sets(probs) == [set(range(classes))] * classes
    assert c.should_abstain(probs).tolist() == [classes != 1] * classes


def test_overflow_metadata_remains_strict_json_serializable():
    c = SplitConformalAbstainer(0.1)
    qhat = c.fit(np.array([[0.75, 0.25]]), np.array([0]))
    assert np.isfinite(qhat) and qhat == 1.0
    assert json.loads(json.dumps({"qhat": qhat}, allow_nan=False)) == {"qhat": 1.0}


def test_refit_can_enter_and_leave_overflow_mode():
    c = SplitConformalAbstainer(0.1)
    for n, expected in [(1, 1.0), (10, 0.25), (1, 1.0)]:
        qhat = c.fit(np.tile([0.75, 0.25], (n, 1)), np.zeros(n, dtype=int))
        assert qhat == expected and c.qhat_ == expected and c.is_fitted


@pytest.mark.parametrize("previously_fitted", [False, True])
def test_empty_calibration_still_rejected(previously_fitted):
    c = SplitConformalAbstainer(0.1)
    if previously_fitted:
        c.fit(np.tile([0.75, 0.25], (10, 1)), np.zeros(10, dtype=int))
    previous = c.qhat_
    with np.errstate(divide="ignore", invalid="ignore"):
        with pytest.raises((IndexError, ValueError)):
            c.fit(np.empty((0, 2)), np.array([], dtype=int))
    assert c.qhat_ == previous


def test_prediction_before_fit_still_rejected():
    c = SplitConformalAbstainer(0.1)
    with pytest.raises(RuntimeError, match="not fitted"):
        c.prediction_sets(np.array([[0.75, 0.25]]))
