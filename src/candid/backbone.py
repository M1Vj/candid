"""Backbone wrapper + temperature scaling.

Design choice (ambiguous in CANDID-DESIGN.md): the backbone is a small
encoder producing a pooled vector plus token memory. We ship a tiny
embedding-bag encoder for CPU tests and a wrapper that accepts any
torch encoder. Temperature scaling is a standalone pure function over the
calibration split only; it never sees eval data (enforced by API: `fit`
takes exactly the arrays passed to it and stores nothing else).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn


@dataclass
class BackboneOutput:
    pooled: torch.Tensor  # (B, D)
    memory: torch.Tensor  # (B, L, D)


class TinyBackbone(nn.Module):
    """Minimal CPU encoder: embedding + mean pool. Deterministic given seed."""

    def __init__(self, vocab_size: int = 64, dim: int = 32, seed: int = 0) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.emb = nn.Embedding(vocab_size, dim)
        with torch.no_grad():
            self.emb.weight.copy_(
                torch.randn(vocab_size, dim, generator=g) * 0.1
            )
        self.dim = dim

    def forward(self, ids: torch.Tensor) -> BackboneOutput:
        # ids: (B, L) long
        h = self.emb(ids)  # (B, L, D)
        pooled = h.mean(dim=1)
        return BackboneOutput(pooled=pooled, memory=h)


class DecisionBackbone(nn.Module):
    """Wraps an encoder with a linear decision head.

    The head logits are *uncalibrated*; calibration happens only via
    TemperatureScaler fitted on a held-out split.
    """

    def __init__(self, encoder: nn.Module, dim: int, n_classes: int) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(dim, n_classes)

    def forward(self, ids: torch.Tensor) -> tuple[BackboneOutput, torch.Tensor]:
        out = self.encoder(ids)
        if isinstance(out, BackboneOutput):
            bo = out
        else:  # pragma: no cover - duck-typed encoders
            bo = BackboneOutput(pooled=out, memory=out.unsqueeze(1))
        return bo, self.head(bo.pooled)


def _nll_for_T(logits: np.ndarray, labels: np.ndarray, T: float) -> float:
    z = logits / T
    z = z - z.max(axis=1, keepdims=True)
    exp = np.exp(z)
    probs = exp / exp.sum(axis=1, keepdims=True)
    p = probs[np.arange(len(labels)), labels]
    return float(-np.log(np.clip(p, 1e-12, 1.0)).mean())


class TemperatureScaler:
    """Single scalar T fitted on a held-out split only.

    Usage:
        scaler = TemperatureScaler()
        scaler.fit(cal_logits, cal_labels)   # calibration split ONLY
        probs = scaler.predict_proba(eval_logits)  # eval never affects T

    `fit` is a pure function of its two arguments: the fitted temperature
    provably cannot depend on eval data because eval data is never an input.
    `predict_proba` raises if called before `fit` so no claim of calibrated
    output can be made before the held-out fit has happened.
    """

    def __init__(self) -> None:
        self.temperature_: float | None = None
        self.n_cal_: int = 0

    @property
    def is_fitted(self) -> bool:
        return self.temperature_ is not None

    def fit(self, cal_logits: np.ndarray, cal_labels: np.ndarray) -> float:
        cal_logits = np.asarray(cal_logits, dtype=np.float64)
        cal_labels = np.asarray(cal_labels, dtype=np.int64)
        assert cal_logits.ndim == 2 and cal_logits.shape[0] == cal_labels.shape[0]
        assert cal_logits.shape[0] >= 2, "need >=2 calibration points"
        # Golden-section search on log(T) in [log(0.05), log(20)].
        lo, hi = float(np.log(0.05)), float(np.log(20.0))
        gr = (np.sqrt(5.0) - 1.0) / 2.0
        c = hi - gr * (hi - lo)
        d = lo + gr * (hi - lo)
        fc = _nll_for_T(cal_logits, cal_labels, float(np.exp(c)))
        fd = _nll_for_T(cal_logits, cal_labels, float(np.exp(d)))
        for _ in range(100):
            if fc < fd:
                hi, fd = d, fc
                d = c
                c = hi - gr * (hi - lo)
                fc = _nll_for_T(cal_logits, cal_labels, float(np.exp(c)))
            else:
                lo, fc = c, fd
                c = d
                d = lo + gr * (hi - lo)
                fd = _nll_for_T(cal_logits, cal_labels, float(np.exp(d)))
        T = float(np.exp((lo + hi) / 2.0))
        self.temperature_ = T
        self.n_cal_ = int(cal_logits.shape[0])
        return T

    def calibrate(self, logits: np.ndarray) -> np.ndarray:
        if self.temperature_ is None:
            raise RuntimeError("TemperatureScaler not fitted: call fit() on a held-out split first")
        z = np.asarray(logits, dtype=np.float64) / self.temperature_
        z = z - z.max(axis=1, keepdims=True)
        exp = np.exp(z)
        return exp / exp.sum(axis=1, keepdims=True)

    # Alias used by the model layer.
    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        return self.calibrate(logits)
