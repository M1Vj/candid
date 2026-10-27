"""Hand-checkable unit tests for every preregistered estimator."""

import itertools
import math

import numpy as np
import pytest

from candid import metrics as M


def test_ece_hand_value():
    # N=4, all confidences in one bin (n_bins=2): acc=0.5, conf=0.75 -> ECE=0.25.
    P = np.array([[0.9, 0.1], [0.8, 0.2], [0.6, 0.4], [0.3, 0.7]])
    y = np.array([0, 0, 1, 0])
    assert abs(M.ece(P, y, n_bins=2) - 0.25) < 1e-9


def test_debiased_ece_hand_value():
    P = np.array([[0.9, 0.1], [0.8, 0.2], [0.6, 0.4], [0.3, 0.7]])
    y = np.array([0, 0, 1, 0])
    # noise = sqrt(2*0.75*0.25/(pi*4)) ~= 0.1727; debiased ~= 0.0773.
    got = M.debiased_ece(P, y, n_bins=2)
    assert abs(got - (0.25 - np.sqrt(2 * 0.75 * 0.25 / (np.pi * 4)))) < 1e-9
    assert 0.0 <= got <= M.ece(P, y, n_bins=2)


def test_brier_hand_value():
    P = np.array([[0.9, 0.1], [0.8, 0.2], [0.6, 0.4], [0.3, 0.7]])
    y = np.array([0, 0, 1, 0])
    # 0.02, 0.08, 0.72, 0.98 -> mean 0.45.
    assert abs(M.brier_score(P, y) - 0.45) < 1e-9


def test_murphy_keys_and_uncertainty():
    P = np.array([[0.9, 0.1], [0.8, 0.2], [0.6, 0.4], [0.3, 0.7]])
    y = np.array([0, 0, 1, 0])
    d = M.murphy_decomposition(P, y, n_bins=2)
    assert set(d) == {"reliability", "resolution", "uncertainty", "brier"}
    assert abs(d["uncertainty"] - 0.1875) < 1e-9  # base 0.75/0.25 both ways
    assert abs(d["brier"] - 0.45) < 1e-9
    assert d["reliability"] >= 0.0 and d["resolution"] >= 0.0


def test_selective_risk_hand_value():
    conf = np.array([0.9, 0.8, 0.6, 0.7])
    corr = np.array([True, True, False, False])
    r = M.selective_risk_at_fpr(conf, corr, fpr_target=0.5)
    # s=[0.1,0.2,0.4,0.3]; correct s=[0.1,0.2]; tau=0.2; retain 1 -> cov 0.25, risk 0.
    assert abs(r["threshold"] - 0.2) < 1e-9
    assert abs(r["coverage"] - 0.25) < 1e-9
    assert abs(r["selective_risk"] - 0.0) < 1e-9
    assert r["n_retained"] == 1 and r["n_abstained"] == 3


def test_coverage():
    assert abs(M.coverage([True, False, True]) - 1 / 3) < 1e-9
    assert abs(M.coverage([False, False]) - 1.0) < 1e-9


def test_auroc_hand_value():
    # pos=[0.35,0.8], neg=[0.1,0.4]: 3/4 pairs correct -> 0.75.
    assert abs(M.auroc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]) - 0.75) < 1e-9
    assert M.auroc([0.5], [1]) == 0.5  # degenerate -> 0.5


def test_auprc_hand_value():
    # ys=[1,0,1,0]: AP = 0.5*1 + 0.5*(2/3) = 0.8333.
    assert abs(M.auprc([0.9, 0.8, 0.3, 0.1], [1, 0, 1, 0]) - 5 / 6) < 1e-9
    assert M.auprc([0.1], [0]) == 0.0


def _rate_within_target(count, n_correct, target):
    # Compare the rounded binary64 empirical rate, NOT exact count/n, with
    # the unmodified target. Integer ratios avoid NumPy scalar promotion.
    rn, rd = (count / n_correct).as_integer_ratio()
    tn, td = target.as_integer_ratio()
    return rn * td <= tn * rd


def _summary_at_threshold(scores, correctness, threshold):
    retained = [i for i, score in enumerate(scores) if score < threshold]
    n_retained = len(retained)
    return {
        "threshold": threshold,
        "coverage": n_retained / len(scores),
        "selective_risk": (
            sum(not correctness[i] for i in retained) / n_retained
            if n_retained else 0.0
        ),
        "n_retained": n_retained,
        "n_abstained": len(scores) - n_retained,
    }


def _assert_selective_risk(confidences, correctness, target):
    # Independent enumeration oracle: no grouping, cumulative counts, target*n
    # budget, or np.nextafter. Share only the original quantile starting point.
    scores = [1.0 - float(c) for c in np.asarray(confidences, dtype=np.float64)]
    correct_scores = [s for s, correct in zip(scores, correctness) if correct]
    old_tau = float(np.quantile(correct_scores, 1.0 - target, method="higher"))
    candidates = {old_tau, *(math.nextafter(s, math.inf) for s in correct_scores)}
    expected_tau = next(
        t for t in sorted(candidates)
        if t >= old_tau and _rate_within_target(
            sum(s >= t for s in correct_scores), len(correct_scores), target
        )
    )
    result = M.selective_risk_at_fpr(confidences, correctness, target)
    assert result == _summary_at_threshold(scores, correctness, expected_tau)
    assert type(result["threshold"]) is float
    assert type(result["coverage"]) is float
    assert type(result["selective_risk"]) is float
    assert type(result["n_retained"]) is int
    assert type(result["n_abstained"]) is int
    assert result["n_retained"] + result["n_abstained"] == len(scores)
    actual_count = sum(s >= result["threshold"] for s in correct_scores)
    assert _rate_within_target(actual_count, len(correct_scores), target)
    old_count = sum(s >= old_tau for s in correct_scores)
    if _rate_within_target(old_count, len(correct_scores), target):
        # Every previously valid output, not just the cap, is preserved exactly.
        assert result == _summary_at_threshold(scores, correctness, old_tau)
    else:
        assert result["threshold"] > old_tau
    return result


@pytest.mark.parametrize("correct_conf, expected_count", [
    ([0.9, 0.9], 0),
    ([0.9, 0.8], 0),
    ([0.9], 0),
    ([0.9] * 10, 0),
    (np.linspace(1.0, 0.9, 11), 1),
])
def test_selective_risk_issue_examples(correct_conf, expected_count):
    conf = np.r_[correct_conf, 0.1]
    corr = np.r_[np.ones(len(correct_conf), dtype=bool), False]
    result = _assert_selective_risk(conf, corr, 0.1)
    assert int(((1.0 - conf[corr]) >= result["threshold"]).sum()) == expected_count


@pytest.mark.parametrize("correct_conf, target", [
    ([0.9, 0.9, 0.8, 0.8], 0.5),  # Admissible top tie: leave it alone.
    ([0.9, 0.8, 0.8, 0.8], 0.5),  # Cannot take just part of a tie group.
    ([0.9, 0.8, 0.8, 0.7], 0.5),  # Skip middle tie, retain higher group.
    ([0.75, 0.5, 0.25], 0.5),
])
def test_selective_risk_whole_ties_and_errors_in_gaps(correct_conf, target):
    conf = list(correct_conf) + [0.8, 0.625, 0.375, 0.1]
    corr = [True] * len(correct_conf) + [False] * 4
    _assert_selective_risk(conf, corr, target)


def test_selective_risk_successor_still_uses_inclusive_comparison():
    threshold = math.nextafter(0.5, math.inf)
    conf = [0.5, 0.5, 0.75, 0.5, 1.0 - threshold]
    corr = [True, True, True, False, False]
    result = _assert_selective_risk(conf, corr, 0.1)
    assert result["threshold"] == threshold
    # The error tied with excluded correct scores is retained; the error
    # exactly at the returned successor must still abstain.
    assert (1.0 - np.asarray(conf) >= threshold).tolist() == [False] * 4 + [True]
    assert result["selective_risk"] == 0.25


def test_selective_risk_does_not_lower_an_already_valid_quantile():
    # Lowering tau into the gap would reject an additional error at score .375.
    conf = [0.75, 0.5, 0.25, 0.625]
    corr = [True, True, True, False]
    result = _assert_selective_risk(conf, corr, 0.7)
    assert result["threshold"] == 0.5
    assert result["n_retained"] == 2 and result["selective_risk"] == 0.5


@pytest.mark.parametrize("n_correct, target, expected_count", [
    (10, 0.1, 1), (100, 0.29, 29), (10, 0.3, 3),
    (50, 0.58, 29), (10, 0.7, 7),
    (10, math.nextafter(0.9, 0.0), 8),
    (10, 0.9, 9), (10, math.nextafter(0.9, 1.0), 9),
])
def test_selective_risk_decimal_rate_boundaries(n_correct, target, expected_count):
    conf = np.r_[np.linspace(1.0, 0.0, n_correct), 0.37]
    corr = [True] * n_correct + [False]
    result = _assert_selective_risk(conf, corr, target)
    assert int(((1.0 - conf[:n_correct]) >= result["threshold"]).sum()) == expected_count


@pytest.mark.parametrize("scalar_type", [np.float16, np.float32, np.float64, np.longdouble])
@pytest.mark.parametrize("value", [0.1, 0.3, 0.7, 0.9])
def test_selective_risk_numpy_scalar_targets(scalar_type, value):
    target = scalar_type(value)
    conf = np.r_[np.linspace(1.0, 0.0, 10), 0.37]
    _assert_selective_risk(conf, [True] * 10 + [False], target)


@pytest.mark.skipif(
    np.finfo(np.longdouble).nmant <= np.finfo(np.float64).nmant,
    reason="longdouble has no extra precision on this platform",
)
def test_selective_risk_preserves_longdouble_target_precision():
    rate = np.longdouble(0.9)
    conf = np.r_[np.linspace(1.0, 0.0, 10), 0.37]
    for target, count in [
        (np.nextafter(rate, np.longdouble(0)), 8),
        (rate, 9), (np.nextafter(rate, np.longdouble(1)), 9),
    ]:
        result = _assert_selective_risk(conf, [True] * 10 + [False], target)
        assert int(((1.0 - conf[:10]) >= result["threshold"]).sum()) == count


def test_selective_risk_float16_quantile_can_need_more_than_one_rank():
    # Lower-precision 1 - target can displace multiple quantile ranks; blindly
    # advancing the old threshold by one ULP is not enough to enforce the cap.
    n_correct = 50_000
    target = np.float16(0.1)
    conf = np.r_[np.linspace(1.0, 0.0, n_correct), 0.37]
    corr = np.r_[np.ones(n_correct, dtype=bool), False]
    scores = 1.0 - conf[:n_correct]
    old_tau = float(np.quantile(scores, 1.0 - target, method="higher"))
    result = M.selective_risk_at_fpr(conf, corr, target)
    count = int((scores >= result["threshold"]).sum())
    assert _rate_within_target(count, n_correct, target)
    assert result["threshold"] > old_tau
    previous = math.nextafter(result["threshold"], -math.inf)
    assert not _rate_within_target(int((scores >= previous).sum()), n_correct, target)
    assert result == _summary_at_threshold(list(1.0 - conf), corr, result["threshold"])


@pytest.mark.parametrize("correct_conf", [
    [0.0], [1.0], [math.nextafter(0.0, 1.0)],
    [math.nextafter(1.0, 0.0)], [0.0, math.nextafter(0.0, 1.0)],
])
def test_selective_risk_endpoints_score_collisions_and_error_policy(correct_conf):
    before = np.geterr()
    with np.errstate(all="raise"):
        result = _assert_selective_risk(
            correct_conf + [0.5], [True] * len(correct_conf) + [False], 0.1
        )
        assert np.geterr() == dict(divide="raise", over="raise", under="raise", invalid="raise")
    assert np.geterr() == before
    if correct_conf == [1.0]:
        assert result["threshold"] == math.nextafter(0.0, math.inf)
    if correct_conf[0] == 0.0:
        assert result["threshold"] == math.nextafter(1.0, math.inf)


def test_selective_risk_exhaustive_small_multisets():
    targets = [0.01, 0.1, 0.25, 0.3, 0.5, 0.7, 0.9, 0.99]
    for n_correct in range(1, 5):
        for values in itertools.combinations_with_replacement([0.0, 0.25, 0.5, 0.75, 1.0], n_correct):
            conf = list(values) + [0.0, 0.375, 0.9, 1.0]
            corr = [True] * n_correct + [False] * 4
            previous = None
            for target in targets:
                result = _assert_selective_risk(conf, corr, target)
                if previous is not None:
                    assert result["threshold"] <= previous["threshold"]
                    assert result["n_abstained"] >= previous["n_abstained"]
                previous = result


def test_selective_risk_seeded_cases_and_permutation_invariance():
    rng = np.random.default_rng(20261022)
    for _ in range(250):
        n_correct, n_errors = int(rng.integers(1, 25)), int(rng.integers(1, 8))
        conf = rng.integers(0, 17, n_correct + n_errors) / 16.0
        corr = np.r_[np.ones(n_correct, dtype=bool), np.zeros(n_errors, dtype=bool)]
        # Probe adjacent targets around an attainable interior rate, if any.
        rate = int(rng.integers(1, n_correct)) / n_correct if n_correct > 1 else 0.5
        for target in [math.nextafter(rate, 0.0), rate, math.nextafter(rate, 1.0)]:
            result = _assert_selective_risk(conf, corr, target)
            order = rng.permutation(len(conf))
            assert _assert_selective_risk(conf[order], corr[order], target) == result


@pytest.mark.parametrize("correctness, risk", [([True, True], 0.0), ([False, False], 1.0)])
def test_selective_risk_preserves_legacy_single_class_sentinel(correctness, risk):
    result = M.selective_risk_at_fpr([0.0, 1.0], correctness, 0.1)
    assert result == {
        "threshold": 1.0, "coverage": 1.0, "selective_risk": risk,
        "n_retained": 2, "n_abstained": 0,
    }
    # Existing limitation: this sentinel does not reconstruct the branch's mask.
    assert int(((1.0 - np.array([0.0, 1.0])) >= result["threshold"]).sum()) == 1


def test_selective_risk_preserves_empty_input_behavior():
    with pytest.warns(RuntimeWarning):
        result = M.selective_risk_at_fpr([], [], 0.1)
    assert math.isnan(result.pop("selective_risk"))
    assert result == {"threshold": 1.0, "coverage": 1.0, "n_retained": 0, "n_abstained": 0}


@pytest.mark.parametrize("target", [0.0, 1.0, -0.1, 1.1])
def test_selective_risk_preserves_target_validation(target):
    with pytest.raises(AssertionError):
        M.selective_risk_at_fpr([0.9, 0.1], [True, False], target)


def test_selective_risk_preserves_length_validation():
    with pytest.raises(AssertionError):
        M.selective_risk_at_fpr([0.9, 0.1], [True], 0.1)
