"""The explicit none channel is an abstention, not a usable candidate."""

import numpy as np
import pytest
import torch

from candid.conformal import SplitConformalAbstainer
from candid.model import CandidModel


def _fixed_model(monkeypatch, logits):
    """Exercise decide with synthetic logits, without training or a provider."""
    logits = torch.tensor(logits, dtype=torch.float64)
    k = logits.shape[1] - 1
    model = CandidModel(vocab_size=4, dim=4, n_options=k, alpha=0.2)

    def forward(ids):
        rows = logits[ids[:, 0]]
        return torch.zeros(len(ids), k, 4), rows, torch.zeros(len(ids), 4)

    monkeypatch.setattr(model, "forward", forward)
    ids = torch.arange(len(logits)).reshape(-1, 1)
    return model, ids


@pytest.mark.parametrize("k", [1, 2, 4, 16])
@pytest.mark.parametrize("return_sets", [True, False])
def test_explicit_channel_abstains_before_calibration(monkeypatch, k, return_sets):
    logits = np.zeros((2, k + 1))
    logits[0, k] = 12.0
    logits[1, 0] = 12.0
    model, ids = _fixed_model(monkeypatch, logits)

    out = model.decide(ids, return_conformal_sets=return_sets)

    assert out.abstain.tolist() == [True, False]
    assert out.abstain.dtype == np.bool_
    assert out.probs.argmax(axis=1).tolist() == [k, 0]
    assert out.probs.shape == (2, k + 1)
    assert all(len(options) == k for options in out.options)
    assert out.calibrated is False
    assert out.conformal_sets is None
    assert not model.scaler.is_fitted and not model.conformal.is_fitted


@pytest.mark.parametrize("return_sets", [True, False])
@pytest.mark.parametrize("temperature_fitted", [True, False])
def test_conformal_none_singleton_is_not_accepted(monkeypatch, return_sets, temperature_fitted):
    # With threshold 0.4: none singleton, real singleton, empty, two real
    # candidates, and one real candidate plus none, respectively.
    probs = np.array([
        [0.05, 0.05, 0.90],
        [0.90, 0.05, 0.05],
        [0.34, 0.33, 0.33],
        [0.45, 0.45, 0.10],
        [0.45, 0.10, 0.45],
    ])
    model, ids = _fixed_model(monkeypatch, np.log(probs))
    model.conformal.fit(np.tile([0.4, 0.3, 0.3], (5, 1)), np.zeros(5, dtype=int))
    if temperature_fitted:
        model.scaler.temperature_ = 1.0
    before = (model.conformal.qhat_, model.scaler.temperature_, model.scaler.n_cal_)

    out = model.decide(ids, return_conformal_sets=return_sets)

    assert out.abstain.tolist() == [True, False, True, True, True]
    assert out.calibrated is temperature_fitted
    np.testing.assert_allclose(out.probs, probs)
    expected_sets = [{2}, {0}, set(), {0, 1}, {0, 2}]
    assert out.conformal_sets == (expected_sets if return_sets else None)
    assert before == (model.conformal.qhat_, model.scaler.temperature_, model.scaler.n_cal_)


def test_prefit_low_confidence_and_existing_tie_policy(monkeypatch):
    model, ids = _fixed_model(monkeypatch, [
        [0.0, 0.0, 0.0],
        [0.0, -np.inf, 0.0],
        [-np.inf, 0.0, 0.0],
        [0.0, 0.0, -np.inf],
    ])

    out = model.decide(ids)

    # Preserve the threshold (< 0.5) and first-index argmax tie behavior.
    assert out.abstain.tolist() == [True, False, False, False]
    assert out.probs.max(axis=1).tolist() == [1 / 3, 0.5, 0.5, 0.5]


def test_public_calibration_path_respects_none_label(monkeypatch):
    model, ids = _fixed_model(monkeypatch, [[0.0, 0.0, 8.0]] * 5)

    info = model.fit_calibration(ids, np.full(5, 2))
    calibration_logits = model._cal_logits.copy()
    calibration_labels = model._cal_labels.copy()
    out = model.decide(ids)

    assert info["n_cal"] == 5
    assert out.calibrated is True
    assert out.conformal_sets == [{2}] * 5
    assert out.abstain.tolist() == [True] * 5
    np.testing.assert_array_equal(model._cal_logits, calibration_logits)
    np.testing.assert_array_equal(model._cal_labels, calibration_labels)


def test_real_distribution_head_can_request_abstention():
    model = CandidModel(vocab_size=4, dim=4, n_options=2)
    with torch.no_grad():
        for parameter in model.dist_head.parameters():
            parameter.zero_()
        model.dist_head.abstain_mlp[-1].bias.fill_(12.0)

    out = model.decide(torch.zeros(3, 2, dtype=torch.long))

    assert out.probs.argmax(axis=1).tolist() == [2, 2, 2]
    assert out.abstain.tolist() == [True, True, True]


def test_generic_conformal_helper_keeps_final_class_ordinary():
    # The model, not the general class-set helper, owns the none-channel meaning.
    conformal = SplitConformalAbstainer(alpha=0.2)
    conformal.fit(np.tile([0.4, 0.3, 0.3], (5, 1)), np.zeros(5, dtype=int))
    assert conformal.should_abstain(np.array([[0.05, 0.05, 0.90]])).tolist() == [False]
