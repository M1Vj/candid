"""Hand-checkable unit tests for every preregistered estimator."""

import numpy as np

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
