"""One-call model, decoders, conformal, and set loss."""

import numpy as np
import torch

from candid.model import CandidModel
from candid.conformal import SplitConformalAbstainer
from candid.losses import hungarian_assignment, set_loss

PHRASES = ["yes", "no", "maybe", "none"]
EMBS = torch.tensor(
    [[1.0, 0.0, 0.0, 0.0],
     [0.0, 1.0, 0.0, 0.0],
     [0.0, 0.0, 1.0, 0.0],
     [0.0, 0.0, 0.0, 1.0]]
    * 8,
    dtype=torch.float32,
)[:4]


def _model(k=4):
    torch.manual_seed(0)
    return CandidModel(
        vocab_size=16, dim=4, n_options=k, phrases=PHRASES,
        phrase_embs=torch.eye(4), alpha=0.2, seed=0,
    )


def _ids(b=6, l=5):
    return torch.remainder(
        torch.arange(b * l, dtype=torch.long).reshape(b, l) * 7 + 3, 16
    )


def test_one_call_shape_and_simplex():
    m = _model()
    out = m.decide(_ids())
    assert len(out.options) == 6 and all(len(o) == 4 for o in out.options)
    assert out.probs.shape == (6, 5)  # K options + abstain channel
    assert np.allclose(out.probs.sum(axis=1), 1.0, atol=1e-6)
    assert out.abstain.shape == (6,)
    assert out.calibrated is False  # no held-out fit yet


def test_calibrated_flag_and_confinement():
    m = _model()
    cal_ids = _ids(b=16)
    cal_y = np.array([i % 5 for i in range(16)])
    info = m.fit_calibration(cal_ids, cal_y)
    assert m.is_calibrated and info["n_cal"] == 16
    t0 = m.scaler.temperature_
    out = m.decide(_ids(b=4))
    assert out.calibrated is True
    assert m.scaler.temperature_ == t0  # eval never refits T
    assert out.conformal_sets is not None
    assert all(isinstance(s, set) for s in out.conformal_sets)


def test_two_decoders_comparable():
    m = _model()
    ids = _ids(b=3)
    r = m.decide(ids, decoder="retrieval")
    l = m.decide(ids, decoder="learned")
    assert len(r.options) == len(l.options) == 3
    for row in r.options + l.options:
        assert len(row) == 4
        for s in row:
            assert s in PHRASES  # both decode into the same comparable space


def test_conformal_singleton_rule():
    c = SplitConformalAbstainer(alpha=0.2)
    cal_p = np.array([[0.7, 0.2, 0.1], [0.6, 0.3, 0.1],
                      [0.5, 0.3, 0.2], [0.8, 0.1, 0.1], [0.4, 0.4, 0.2]])
    cal_y = np.array([0, 0, 0, 0, 1])
    q = c.fit(cal_p, cal_y)
    assert 0.0 <= q <= 1.0
    sets = c.prediction_sets(np.array([[0.9, 0.05, 0.05], [0.34, 0.33, 0.33]]))
    assert len(sets[0]) == 1 and len(sets[1]) != 1
    assert c.should_abstain(np.array([[0.9, 0.05, 0.05]])).tolist() == [False]


def test_hungarian_and_set_loss():
    cost = torch.tensor([[1.0, 2.0], [2.0, 1.0]])
    assert hungarian_assignment(cost) == [0, 1]
    torch.manual_seed(1)
    m = _model(k=2)
    m.eval()
    with torch.no_grad():
        opt, logits, _ = m.forward(_ids(b=2, l=4))
    tgt_idx = torch.tensor([[0, 1], [2, 3]])
    tgt_emb = torch.eye(4)[tgt_idx]
    out = set_loss(opt, logits, tgt_idx, tgt_emb)
    assert set(out) == {"loss", "cls", "emb", "brier"}
    assert all(v >= 0.0 for v in out.values())
