"""Temperature confinement + load-bearing ECE gate."""

import numpy as np
import pytest

from candid.backbone import TemperatureScaler
from candid import metrics as M


def _overconfident_stub(n=20):
    # Logits [[5, 0]] -> prob ~0.993 always class 0; labels alternate 0/1.
    logits = np.tile([[5.0, 0.0]], (n, 1))
    labels = np.array([i % 2 for i in range(n)])
    P = np.tile([[0.99330715, 0.00669285]], (n, 1))
    return logits, labels, P


def test_miscalibrated_stub_fails_ece_gate():
    _, labels, P = _overconfident_stub()
    e = M.ece(P, labels, n_bins=10)
    # acc=0.5 vs conf~0.993 -> ECE ~0.49, must fail a 0.1 gate (load-bearing).
    assert e > 0.4
    assert not (e < 0.1), "ECE gate must FAIL on this miscalibrated stub"


def test_temperature_fit_improves_stub():
    logits, labels, P = _overconfident_stub()
    before = M.ece(P, labels, n_bins=10)
    sc = TemperatureScaler()
    T = sc.fit(logits[:10], labels[:10])  # held-out half only
    after = M.ece(sc.calibrate(logits[10:]), labels[10:], n_bins=10)
    assert T > 3.0  # balanced labels push T high toward uniform
    assert after < before


def test_temperature_confined_to_split_passed():
    rng = np.random.RandomState(0)
    cal_a = rng.randn(30, 3)
    cal_b = rng.randn(30, 3) + 1.0
    y_a = rng.randint(0, 3, 30)
    y_b = rng.randint(0, 3, 30)
    sc = TemperatureScaler()
    t_a = sc.fit(cal_a, y_a)
    # Refitting the same split reproduces T exactly (pure function).
    assert sc.fit(cal_a, y_a) == t_a
    # Eval data never touches T: calibrate on anything, T unchanged.
    sc.fit(cal_a, y_a)
    _ = sc.calibrate(rng.randn(50, 3))
    assert sc.temperature_ == t_a
    assert sc.n_cal_ == 30  # only the passed split's size is recorded
    # A different split generally gives a different T (reads only its args).
    t_b = sc.fit(cal_b, y_b)
    assert isinstance(t_b, float) and t_b > 0.0


def test_calibrate_before_fit_raises():
    sc = TemperatureScaler()
    with pytest.raises(RuntimeError):
        sc.calibrate(np.zeros((4, 2)))
