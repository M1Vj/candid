"""One-call CANDID model.

A caller obtains, in one call, a candidate option set of size K together
with a calibrated probability over that set and an abstain channel::

    model = CandidModel(vocab_size=64, dim=32, n_options=4,
                        phrases=[...], phrase_embs=...)
    out = model.decide(ids)          # uncalibrated until fitted
    model.fit_calibration(cal_ids, cal_labels)
    out = model.decide(ids)          # calibrated=True

Calibration discipline: temperature and conformal thresholds are fitted
only inside fit_calibration / fit_conformal on the explicitly passed
calibration split. decide() never updates them; is_calibrated is False
until the held-out fit has happened, so no calibrated claim can be made
before then.

The final distribution channel (index K) means none of the K candidates.
It always requests abstention when selected: after conformal fitting, only
a singleton containing a real candidate is accepted; before fitting, the
model abstains on a none-channel winner or when every probability is < 0.5.

Design choice: model emits phrase-table strings for comparability (R@K
computable). Alternative rejected: free-text generation (breaks one-pass
and comparability).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from .backbone import TinyBackbone, TemperatureScaler
from .conformal import SplitConformalAbstainer
from .decoding import RetrievalDecoder, LearnedClassifierDecoder
from .distribution import OptionDistributionHead
from .queries import OptionQueryModule


@dataclass
class CandidOutput:
    options: list[list[str]]  # (B, K) candidate strings
    probs: np.ndarray  # (B, K+1) calibrated if fitted else raw softmax
    abstain: np.ndarray  # (B,) bool
    calibrated: bool
    conformal_sets: list[set[int]] | None = None


class CandidModel(nn.Module):
    def __init__(
        self,
        vocab_size: int = 64,
        dim: int = 32,
        n_options: int = 4,
        phrases: list[str] | None = None,
        phrase_embs: torch.Tensor | None = None,
        alpha: float = 0.1,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.n_options = n_options
        self.encoder = TinyBackbone(vocab_size=vocab_size, dim=dim, seed=seed)
        self.queries = OptionQueryModule(dim=dim, n_options=n_options, seed=seed)
        self.dist_head = OptionDistributionHead(dim=dim, seed=seed)
        self.scaler = TemperatureScaler()
        self.conformal = SplitConformalAbstainer(alpha=alpha)
        self._cal_logits: np.ndarray | None = None
        self._cal_labels: np.ndarray | None = None
        if phrases is not None and phrase_embs is not None:
            self.retrieval = RetrievalDecoder(phrases, phrase_embs)
            self.learned_decoder = LearnedClassifierDecoder(dim, phrases, seed=seed)
        else:
            self.retrieval = None
            self.learned_decoder = None

    @property
    def is_calibrated(self) -> bool:
        return self.scaler.is_fitted

    def forward(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bo = self.encoder(ids)
        opt = self.queries(bo.pooled, bo.memory)  # (B, K, D)
        logits = self.dist_head(opt, bo.pooled)  # (B, K+1)
        return opt, logits, bo.pooled

    @torch.no_grad()
    def _raw_logits(self, ids: torch.Tensor) -> np.ndarray:
        self.eval()
        _, logits, _ = self.forward(ids)
        return logits.detach().cpu().numpy()

    def fit_calibration(self, cal_ids: torch.Tensor, cal_labels: np.ndarray) -> dict:
        """Fit temperature AND conformal on the passed calibration split only."""
        logits = self._raw_logits(cal_ids)
        T = self.scaler.fit(logits, np.asarray(cal_labels))
        cal_probs = self.scaler.calibrate(logits)
        qhat = self.conformal.fit(cal_probs, np.asarray(cal_labels))
        self._cal_logits = logits.copy()
        self._cal_labels = np.asarray(cal_labels).copy()
        return {"temperature": T, "qhat": qhat, "n_cal": len(cal_labels)}

    def decide(
        self,
        ids: torch.Tensor,
        decoder: str = "retrieval",
        return_conformal_sets: bool = True,
    ) -> CandidOutput:
        opt, logits_t, _ = self.forward(ids)
        logits = logits_t.detach().cpu().numpy()
        if self.scaler.is_fitted:
            probs = self.scaler.calibrate(logits)
            calibrated = True
        else:
            z = logits - logits.max(axis=1, keepdims=True)
            e = np.exp(z)
            probs = e / e.sum(axis=1, keepdims=True)
            calibrated = False
        if self.conformal.is_fitted:
            sets = self.conformal.prediction_sets(probs)
            abstain = np.array(
                [len(s) != 1 or self.n_options in s for s in sets], dtype=bool
            )
        else:
            sets = None
            # Keep the low-confidence fallback, and honor explicit abstention.
            abstain = (probs.max(axis=1) < 0.5) | (
                probs.argmax(axis=1) == self.n_options
            )
        if decoder == "retrieval" and self.retrieval is not None:
            options = self.retrieval.decode(opt.detach().cpu())["strings"]
        elif decoder == "learned" and self.learned_decoder is not None:
            self.learned_decoder.eval()
            with torch.no_grad():
                options = self.learned_decoder.decode(opt.detach().cpu())["strings"]
        else:
            options = [
                [f"option_{k}" for k in range(self.n_options)] for _ in range(len(ids))
            ]
        if not return_conformal_sets:
            sets = None
        return CandidOutput(
            options=options,
            probs=probs,
            abstain=np.asarray(abstain),
            calibrated=calibrated,
            conformal_sets=sets,
        )
