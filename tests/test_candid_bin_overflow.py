"""Fixed-width integer bin-count regressions, using synthetic arrays only."""
import operator
import warnings

import numpy as np
import pytest
from candid import metrics as M

ESTIMATORS = [M.ece, M.debiased_ece, M.murphy_decomposition]
PROBS = np.array([[0.9, 0.1], [0.8, 0.2], [0.6, 0.4], [0.3, 0.7]])
LABELS = np.array([0, 0, 1, 0])
BOUNDED_TYPES = [np.int8, np.uint8, np.int16, np.uint16]


@pytest.mark.parametrize("estimator", ESTIMATORS)
@pytest.mark.parametrize("dtype", BOUNDED_TYPES)
@pytest.mark.parametrize("as_array", [False, True], ids=["scalar", "zero_dimensional"])
def test_maximum_bounded_integer_matches_python_int(estimator, dtype, as_array):
    count = dtype(np.iinfo(dtype).max)
    if as_array:
        count = np.asarray(count)
    # The Python-int control never performs fixed-width addition.
    expected = estimator(PROBS, LABELS, n_bins=int(count))
    probs, labels = PROBS.copy(), LABELS.copy()
    probs.flags.writeable = labels.flags.writeable = False
    original_policy = np.geterr()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with np.errstate(all="raise"):
            actual = estimator(probs, labels, n_bins=count)
            assert np.geterr() == dict(divide="raise", over="raise", under="raise", invalid="raise")
    assert actual == expected
    assert np.geterr() == original_policy
    np.testing.assert_array_equal(probs, PROBS)
    np.testing.assert_array_equal(labels, LABELS)


@pytest.mark.parametrize("dtype", [np.int32, np.uint32, np.int64, np.uint64])
@pytest.mark.parametrize("as_array", [False, True], ids=["scalar", "zero_dimensional"])
def test_large_integer_normalization_without_allocation(monkeypatch, dtype, as_array):
    count = dtype(np.iinfo(dtype).max)
    if as_array:
        count = np.asarray(count)
    marker = object()
    calls = []

    def bounded_spy(start, stop, num):
        calls.append((start, stop, num))
        assert type(num) is int
        assert num == int(count) + 1
        return marker

    monkeypatch.setattr(M.np, "linspace", bounded_spy)
    assert M._bin_edges(count) is marker
    assert len(calls) == 1
    assert calls[0][:2] == (0.0, 1.0)


@pytest.mark.parametrize("estimator", [M.ece, M.debiased_ece])
@pytest.mark.parametrize("dtype", [np.int8, np.uint8])
@pytest.mark.parametrize("as_array", [False, True], ids=["scalar", "zero_dimensional"])
def test_empty_inputs_keep_existing_result(estimator, dtype, as_array):
    count = dtype(np.iinfo(dtype).max)
    if as_array:
        count = np.asarray(count)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with np.errstate(all="raise"):
            assert estimator(np.empty((0, 2)), np.array([], dtype=int), n_bins=count) == 0.0


@pytest.mark.parametrize("dtype", [np.int8, np.uint8])
@pytest.mark.parametrize("as_array", [False, True], ids=["scalar", "zero_dimensional"])
def test_empty_murphy_keeps_existing_nan_fields(dtype, as_array):
    count = dtype(np.iinfo(dtype).max)
    if as_array:
        count = np.asarray(count)
    with warnings.catch_warnings(record=True) as found:
        warnings.simplefilter("always")
        actual = M.murphy_decomposition(np.empty((0, 2)), np.array([], dtype=int), n_bins=count)
    assert found and all("overflow" not in str(w.message).lower() for w in found)
    assert actual["reliability"] == actual["resolution"] == 0.0
    assert np.isnan(actual["uncertainty"]) and np.isnan(actual["brier"])


@pytest.mark.parametrize("estimator", ESTIMATORS)
@pytest.mark.parametrize("count", [False, np.bool_(False), 0.0, -0.5, np.float64(-1.0)])
def test_nonpositive_validation_still_precedes_type_normalization(estimator, count):
    with pytest.raises(ValueError):
        estimator(PROBS, LABELS, n_bins=count)


@pytest.mark.parametrize("estimator", ESTIMATORS)
@pytest.mark.parametrize("count", [1.0, 2.5, np.float32(1.0), np.float64(2.5), np.array(1.0)])
def test_positive_float_counts_are_not_truncated(estimator, count):
    with pytest.raises(TypeError):
        estimator(PROBS, LABELS, n_bins=count)


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_numpy_true_follows_installed_numpy_index_contract(estimator):
    # NumPy 2.3 deprecates bool indexing; 2.5 rejects it. Preserve that policy.
    count = np.bool_(True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        try:
            expected = operator.index(count)
        except TypeError:
            with pytest.raises(TypeError):
                estimator(PROBS, LABELS, n_bins=count)
        else:
            assert estimator(PROBS, LABELS, n_bins=count) == estimator(PROBS, LABELS, n_bins=expected)
