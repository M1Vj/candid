"""Split-conformal abstention on top of the calibrated distribution.

Nonconformity score: s = 1 - p_true on the calibration split.
Threshold: qhat = ceil((n+1)(1-alpha))/n quantile of calibration scores
(finite-sample corrected). At test time the prediction set is
C(x) = {c : p_c >= 1 - qhat}; the model abstains iff |C(x)| != 1
(empty = uncertain, >1 = ambiguous).

When the corrected rank exceeds n, use qhat = 1, the upper bound of
1 - p_true for valid probabilities. This is equivalent to an infinite
threshold for prediction-set membership, but keeps returned metadata finite.
The complete class set then abstains unless it contains just one class.

Design choice: singleton rule for abstention. Alternative rejected:
abstain iff max-prob < tau (equivalent to empty-set check only, misses
ambiguity between two strong options).
"""

from __future__ import annotations

import numpy as np


class SplitConformalAbstainer:
    def __init__(self, alpha: float = 0.1) -> None:
        assert 0.0 < alpha < 1.0
        self.alpha = alpha
        self.qhat_: float | None = None

    @property
    def is_fitted(self) -> bool:
        return self.qhat_ is not None

    def fit(self, cal_probs: np.ndarray, cal_labels: np.ndarray) -> float:
        cal_probs = np.asarray(cal_probs, dtype=np.float64)
        cal_labels = np.asarray(cal_labels, dtype=np.int64)
        p_true = cal_probs[np.arange(len(cal_labels)), cal_labels]
        scores = 1.0 - p_true
        n = len(scores)
        rank = np.ceil((n + 1) * (1.0 - self.alpha))
        if n > 0 and rank > n:
            self.qhat_ = 1.0
        else:
            # Preserve the finite-rank estimator and empty-input rejection.
            level = float(rank / n)
            level = min(max(level, 0.0), 1.0)
            self.qhat_ = float(np.quantile(scores, level, method="higher"))
        return self.qhat_

    def prediction_sets(self, probs: np.ndarray) -> list[set[int]]:
        if self.qhat_ is None:
            raise RuntimeError("SplitConformalAbstainer not fitted")
        probs = np.asarray(probs, dtype=np.float64)
        thresh = 1.0 - self.qhat_
        return [set(np.flatnonzero(row >= thresh).tolist()) for row in probs]

    def should_abstain(self, probs: np.ndarray) -> np.ndarray:
        return np.array([len(s) != 1 for s in self.prediction_sets(probs)], dtype=bool)
