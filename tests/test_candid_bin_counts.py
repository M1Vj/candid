"""Positive-bin contract regressions, using synthetic arrays only."""
import numpy as np
import pytest
from candid import metrics as M

ESTIMATORS = [M.ece, M.debiased_ece, M.murphy_decomposition]
PROBS = np.array([[0.9, 0.1], [0.8, 0.2], [0.6, 0.4], [0.3, 0.7]])
LABELS = np.array([0, 0, 1, 0])


@pytest.mark.parametrize("estimator", ESTIMATORS)
@pytest.mark.parametrize("count", [0, -1, -2, -10, np.int32(0), np.int64(-1)])
def test_nonpositive_bins_are_rejected(estimator, count):
    with pytest.raises(ValueError):
        estimator(PROBS, LABELS, n_bins=count)


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_default_remains_ten_bins(estimator):
    assert estimator(PROBS, LABELS) == estimator(PROBS, LABELS, n_bins=10)


@pytest.mark.parametrize("estimator", ESTIMATORS)
@pytest.mark.parametrize("count", [1, 2, 3, 10])
@pytest.mark.parametrize("integer_type", [int, np.int32, np.int64, np.uint64])
def test_positive_integer_counts_preserve_outputs(estimator, count, integer_type):
    assert estimator(PROBS, LABELS, n_bins=integer_type(count)) == estimator(PROBS, LABELS, n_bins=count)


@pytest.mark.parametrize("count", [1, 2])
def test_one_bin_group_hand_calculation(count):
    assert M.ece(PROBS, LABELS, n_bins=count) == pytest.approx(0.25)
    noise = np.sqrt(2 * 0.75 * 0.25 / (np.pi * 4))
    assert M.debiased_ece(PROBS, LABELS, n_bins=count) == pytest.approx(0.25 - noise)


def test_murphy_one_bin_hand_calculation():
    # Class means: p=.65/.35, empirical=.75/.25. Each reliability=.01.
    value = M.murphy_decomposition(PROBS, LABELS, n_bins=1)
    assert value == pytest.approx({"reliability": 0.01, "resolution": 0.0, "uncertainty": 0.1875, "brier": 0.45})


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_legacy_true_one_bin_behavior_is_unchanged(estimator):
    assert estimator(PROBS, LABELS, n_bins=True) == estimator(PROBS, LABELS, n_bins=1)


@pytest.mark.parametrize("estimator", ESTIMATORS)
@pytest.mark.parametrize("count", [1.0, 2.5])
def test_positive_noninteger_type_rejection_remains_numpy_type_error(estimator, count):
    with pytest.raises(TypeError):
        estimator(PROBS, LABELS, n_bins=count)


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_inputs_and_numpy_error_policy_are_not_mutated(estimator):
    probs, labels = PROBS.copy(), LABELS.copy()
    probs.flags.writeable = labels.flags.writeable = False
    before = np.geterr()
    with np.errstate(all="raise"):
        estimator(probs, labels, n_bins=2)
        with pytest.raises(ValueError):
            estimator(probs, labels, n_bins=0)
        assert np.geterr() == dict(divide="raise", over="raise", under="raise", invalid="raise")
    assert np.geterr() == before
    np.testing.assert_array_equal(probs, PROBS)
    np.testing.assert_array_equal(labels, LABELS)


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_empty_inputs_still_reject_nonpositive_bins(estimator):
    with pytest.raises(ValueError):
        estimator(np.empty((0, 2)), np.array([], dtype=int), n_bins=0)


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_shape_validation_still_precedes_bin_validation(estimator):
    with pytest.raises(AssertionError):
        estimator(np.array([0.5, 0.5]), np.array([0]), n_bins=0)


def test_positive_bin_empty_input_behavior_is_unchanged():
    probs, labels = np.empty((0, 2)), np.array([], dtype=int)
    assert M.ece(probs, labels, n_bins=2) == 0.0
    assert M.debiased_ece(probs, labels, n_bins=2) == 0.0
    with pytest.warns(RuntimeWarning):
        result = M.murphy_decomposition(probs, labels, n_bins=2)
    assert result["reliability"] == result["resolution"] == 0.0
    assert np.isnan(result["uncertainty"]) and np.isnan(result["brier"])
