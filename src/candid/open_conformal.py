"""CANDID Phase 2 Pillar 3: Dual-Certified Open-Set Risk Control (OS-CRC-1D & OS-LTT).

Mathematically valid, zero-leakage open-set calibration built strictly in NumPy + stdlib
(zero scipy/sklearn dependencies), preserving legacy SplitConformalAbstainer untouched:

  1. Conditional within-set probability:
       p_cond(c_top | x) = max_{k < K} p_ver(c_k | x) / (1 - p_null(x) + eps)
  2. Deterministic L2-regularized logistic MatchabilityEstimator M_hat(x) fitted strictly
     on disjoint ``dev`` using 4 features [p_null, U_epi, U_ale, r_geo] (or standalone
     M_hat(x) = 1 - p_null(x) for ablation).
  3. 1D fused correctness score:
       s(x) = M_hat(x) * p_cond(c_top | x) in [0, 1].
  4. OS-CRC-1D (Angelopoulos et al. 2022, Theorem 1):
       Strict-inequality decision rule Answer iff s(x) > lambda_hat.
       Right-continuous loss L_i(lambda) = 1{s(X_i) > lambda and c_top(X_i) != Y_i} in {0, 1}.
       Exact tie-safe closed-form calibration certifying marginal_selective_risk <= alpha
       on all 6 families even when proposal recall M < 1 - alpha.
  5. OS-LTT (Angelopoulos et al. 2021, Section 3.2):
       Exact-binomial tail p-values certifying conditional_selective_risk <= alpha w.p.
       >= 1 - delta over i.i.d. calibration samples via OS-LTT-1D (Bonf-5: 5 dev-chosen
       quantiles, delta_eff = delta / 5, n_min = 38 at alpha=0.10, delta=0.10) and
       OS-LTT-2D (Bonf-25: 5x5 dev-chosen grid over (M_hat, p_cond), delta_eff = delta / 25,
       n_min = 53 at alpha=0.10, delta=0.10).
  6. Zero-leakage post-hoc ABSTAIN_MISS vs ABSTAIN_AMBIG attribution using log-deficits:
       Delta_miss = -log(M_hat), Delta_ambig = -log(p_cond).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .metrics import auroc as candid_auroc
from .stats import clopper_pearson_ci


def conditional_top1_prob(ver_probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Compute p_cond(c_top | x) = max_{k<K} p_ver(c_k|x) / (1 - p_null(x) + eps)."""
    P = np.asarray(ver_probs, dtype=np.float64)
    if P.ndim != 2 or P.shape[1] < 2:
        raise ValueError(f"ver_probs must have shape (N, K+1) with K>=1, got {P.shape}")
    p_real = P[:, :-1]
    p_null = np.clip(P[:, -1], 0.0, 1.0)
    denom = np.maximum(1.0 - p_null, 0.0) + float(eps)
    return np.clip(p_real.max(axis=1) / denom, 0.0, 1.0)


def exact_binom_cdf(k: int, n: int, p: float) -> float:
    """Exact P(Bin(n, p) <= k) computed in log-space without scipy."""
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}")
    if not (0.0 <= p <= 1.0):
        raise ValueError(f"p must be in [0, 1], got {p}")
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if p == 0.0:
        return 1.0
    if p == 1.0:
        return 0.0

    log_p = math.log(p)
    log_q = math.log(1.0 - p)
    lgamma_n1 = math.lgamma(n + 1)
    log_terms = [
        lgamma_n1
        - math.lgamma(j + 1)
        - math.lgamma(n - j + 1)
        + j * log_p
        + (n - j) * log_q
        for j in range(k + 1)
    ]
    m = max(log_terms)
    total = math.exp(m) * sum(math.exp(lt - m) for lt in log_terms)
    return float(min(max(total, 0.0), 1.0))


class MatchabilityEstimator:
    """Deterministic L2-regularized logistic regression for M_hat(x) = P(y in S_K | x).

    Fitted strictly on disjoint ``dev`` data (never on ``cal`` or ``eval``).
    Also supports ``mode="standalone_null"`` returning ``1 - p_null(x)`` directly.
    """

    def __init__(
        self,
        l2_reg: float = 1.0,
        max_iter: int = 50,
        tol: float = 1e-8,
        mode: str = "logistic",
    ) -> None:
        if mode not in ("logistic", "standalone_null"):
            raise ValueError(f"Unknown mode {mode!r}")
        self.l2_reg = float(l2_reg)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.mode = mode
        self.mean_: Optional[np.ndarray] = None
        self.std_: Optional[np.ndarray] = None
        self.coef_: Optional[np.ndarray] = None
        self.intercept_: float = 0.0
        self.is_fitted_: bool = False

    def fit(self, features: np.ndarray, hit_labels: np.ndarray) -> "MatchabilityEstimator":
        """Fit on dev features (N, F) and binary hit indicators y in {0, 1}."""
        X = np.asarray(features, dtype=np.float64)
        y = np.asarray(hit_labels, dtype=np.float64)
        if X.ndim != 2 or y.ndim != 1 or len(X) != len(y):
            raise ValueError(f"Invalid shapes X={X.shape}, y={y.shape}")
        if self.mode == "standalone_null":
            self.is_fitted_ = True
            return self

        N, F = X.shape
        self.mean_ = X.mean(axis=0)
        std = X.std(axis=0)
        self.std_ = np.where(std > 1e-8, std, 1.0)
        Xs = (X - self.mean_) / self.std_

        # Handle degenerate all-hit or all-miss dev splits smoothly via Laplace prior
        pos_rate = float(np.clip(y.mean(), 1e-4, 1.0 - 1e-4))
        if np.all(y == 0.0) or np.all(y == 1.0):
            self.coef_ = np.zeros(F, dtype=np.float64)
            self.intercept_ = float(math.log(pos_rate / (1.0 - pos_rate)))
            self.is_fitted_ = True
            return self

        # Augmented design matrix [1, Xs] with L2 penalty on non-intercept weights only
        Xa = np.hstack([np.ones((N, 1), dtype=np.float64), Xs])
        w = np.zeros(F + 1, dtype=np.float64)
        w[0] = math.log(pos_rate / (1.0 - pos_rate))
        reg_diag = np.zeros(F + 1, dtype=np.float64)
        reg_diag[1:] = self.l2_reg

        def _obj(wv: np.ndarray) -> float:
            zv = np.clip(Xa @ wv, -30.0, 30.0)
            nll = np.sum(np.logaddexp(0.0, zv) - y * zv)
            pen = 0.5 * float(np.sum(reg_diag * (wv ** 2)))
            return float(nll + pen)

        cur_obj = _obj(w)
        for _ in range(self.max_iter):
            z = np.clip(Xa @ w, -30.0, 30.0)
            p = 1.0 / (1.0 + np.exp(-z))
            grad = (Xa.T @ (p - y)) + reg_diag * w
            W = np.maximum(p * (1.0 - p), 1e-6)
            H = (Xa.T * W) @ Xa + np.diag(reg_diag + 1e-6)
            try:
                step = np.linalg.solve(H, grad)
            except np.linalg.LinAlgError:
                step = np.linalg.lstsq(H, grad, rcond=None)[0]
            # Armijo backtracking line search for guaranteed monotonic convergence on small dev splits
            alpha_ls = 1.0
            w_new = w - step
            while alpha_ls > 1e-4:
                w_cand = w - alpha_ls * step
                if _obj(w_cand) <= cur_obj + 1e-12:
                    w_new = w_cand
                    break
                alpha_ls *= 0.5
            if float(np.max(np.abs(w_new - w))) < self.tol:
                w = w_new
                break
            w = w_new
            cur_obj = _obj(w)

        self.intercept_ = float(w[0])
        self.coef_ = w[1:].copy()
        self.is_fitted_ = True
        return self

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        """Predict M_hat(x) = P(y in S_K | x) in (1e-6, 1 - 1e-6)."""
        if not self.is_fitted_:
            raise RuntimeError("MatchabilityEstimator must be fitted before predict_proba")
        X = np.asarray(features, dtype=np.float64)
        if self.mode == "standalone_null":
            # Column 0 is p_null(x)
            return np.clip(1.0 - X[:, 0], 1e-6, 1.0 - 1e-6)
        assert self.mean_ is not None and self.std_ is not None and self.coef_ is not None
        Xs = (X - self.mean_) / self.std_
        z = np.clip(self.intercept_ + Xs @ self.coef_, -30.0, 30.0)
        return np.clip(1.0 / (1.0 + np.exp(-z)), 1e-6, 1.0 - 1e-6)


@dataclass
class AbstainAttribution:
    answer_mask: np.ndarray  # (N,) bool: True if answered (s > lambda_hat)
    abstain_miss_mask: np.ndarray  # (N,) bool: abstained and Delta_miss >= Delta_ambig
    abstain_ambig_mask: np.ndarray  # (N,) bool: abstained and Delta_ambig > Delta_miss
    delta_miss: np.ndarray  # (N,) float: -log(M_hat)
    delta_ambig: np.ndarray  # (N,) float: -log(p_cond)


class OpenSetConformalRiskController:
    """Right-continuous strict-inequality 1D CRC (OS-CRC-1D) for open-set abstention.

    Decision rule: Answer c_top(x) iff s(x) > lambda_hat, where s(x) = M_hat(x) * p_cond(x).
    Loss: L_i(lambda) = 1{s(X_i) > lambda and c_top(X_i) != Y_i} in {0, 1}.

    Satisfies all 4 Theorem 1 conditions of Angelopoulos et al. (2022, arXiv:2208.02814):
      (i) 1D scalar lambda in [0, 1], non-increasing in lambda;
      (ii) strictly right-continuous everywhere (strict > inequality);
      (iii) bounded B = 1;
      (iv) L_i(1.0) = 0 <= alpha a.s. (since s(x) <= 1.0).
    """

    def __init__(self, alpha: float = 0.10) -> None:
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        self.alpha = float(alpha)
        self.lambda_hat_: Optional[float] = None
        self.n_cal_: int = 0
        self.k_max_: int = -1
        self.n_cal_errors_: int = 0

    @property
    def is_fitted(self) -> bool:
        return self.lambda_hat_ is not None

    def fit(self, cal_scores: np.ndarray, cal_correct: np.ndarray) -> float:
        """Exact tie-safe closed-form OS-CRC-1D calibration."""
        s = np.clip(np.asarray(cal_scores, dtype=np.float64), 0.0, 1.0)
        corr = np.asarray(cal_correct, dtype=bool)
        if s.ndim != 1 or corr.ndim != 1 or len(s) != len(corr):
            raise ValueError("cal_scores and cal_correct must be 1D arrays of equal length")
        n = len(s)
        if n == 0:
            raise ValueError("Calibration set cannot be empty")

        self.n_cal_ = n
        k_max = int(math.floor((n + 1) * self.alpha)) - 1
        self.k_max_ = k_max

        err_scores = np.sort(s[~corr])
        m = len(err_scores)
        self.n_cal_errors_ = m

        if k_max < 0:
            lam = 1.0
        elif k_max < m:
            # 1-based e_{(m - k_max)} == 0-based err_scores[m - 1 - k_max]
            lam = float(err_scores[m - 1 - k_max])
        else:
            # At most m <= k_max errors even if all positive scores are answered
            lam = 0.0

        # Sanity-verify Theorem 1 finite-sample inequality directly on calibration errors
        emp_err = int(np.sum((s > lam) & (~corr)))
        assert (k_max < 0 and emp_err == 0) or (emp_err + 1) / (n + 1) <= self.alpha + 1e-12, (
            f"CRC invariant failed: ({emp_err}+1)/({n}+1) > {self.alpha}"
        )
        self.lambda_hat_ = lam
        return lam

    def predict(
        self,
        m_hat: np.ndarray,
        p_cond: np.ndarray,
        eps: float = 1e-12,
    ) -> AbstainAttribution:
        """Apply strict-inequality rule s(x) > lambda_hat + zero-leakage attribution."""
        if self.lambda_hat_ is None:
            raise RuntimeError("OpenSetConformalRiskController must be fitted first")
        mh = np.clip(np.asarray(m_hat, dtype=np.float64), eps, 1.0)
        pc = np.clip(np.asarray(p_cond, dtype=np.float64), eps, 1.0)
        s = np.clip(mh * pc, 0.0, 1.0)
        answer_mask = s > self.lambda_hat_
        abstain_mask = ~answer_mask

        delta_miss = -np.log(mh)
        delta_ambig = -np.log(pc)
        abstain_miss = abstain_mask & (delta_miss >= delta_ambig)
        abstain_ambig = abstain_mask & (delta_ambig > delta_miss)
        return AbstainAttribution(
            answer_mask=answer_mask,
            abstain_miss_mask=abstain_miss,
            abstain_ambig_mask=abstain_ambig,
            delta_miss=delta_miss,
            delta_ambig=delta_ambig,
        )


class OpenSetLTTController:
    """Exact-binomial Learn-then-Test (OS-LTT) for conditional selective risk control.

    Certifies P(wrong | answered) <= alpha with probability >= 1 - delta over finite
    i.i.d. calibration samples using exact binomial tail p-values (Angelopoulos et al. 2021).
    Supports:
      - ``mode="1d"`` (``Bonf-5``): 5 ``dev``-chosen quantiles of ``s(x)``, ``delta_eff = delta / 5``
        (``delta_eff = 0.02``, ``n_min = 38`` at ``alpha = 0.10, delta = 0.10``).
      - ``mode="2d"`` (``Bonf-25``): 5x5 ``dev``-chosen grid of ``(M_hat, p_cond)``, ``delta_eff = delta / 25``
        (``delta_eff = 0.004``, ``n_min = 53`` at ``alpha = 0.10, delta = 0.10``).
    """

    def __init__(
        self,
        alpha: float = 0.10,
        delta: float = 0.10,
        mode: str = "1d",
        grid_size: int = 5,
    ) -> None:
        if mode not in ("1d", "2d"):
            raise ValueError(f"mode must be '1d' or '2d', got {mode!r}")
        self.alpha = float(alpha)
        self.delta = float(delta)
        self.mode = mode
        self.grid_size = int(grid_size)
        self.threshold_: Optional[tuple[float, ...]] = None
        self.valid_configs_: list[dict] = []
        self.vacuous_: bool = True
        self.delta_eff_: float = 0.0

    @staticmethod
    def min_n_zero_error(alpha: float, delta_eff: float) -> int:
        """Minimum answered calibration points required for p <= delta_eff at k=0 errors."""
        return int(math.ceil(math.log(delta_eff) / math.log(1.0 - alpha)))

    def fit(
        self,
        dev_m_hat: np.ndarray,
        dev_p_cond: np.ndarray,
        cal_m_hat: np.ndarray,
        cal_p_cond: np.ndarray,
        cal_correct: np.ndarray,
    ) -> Optional[tuple[float, ...]]:
        """Choose candidate thresholds strictly on dev, then certify on cal."""
        dm = np.asarray(dev_m_hat, dtype=np.float64)
        dp = np.asarray(dev_p_cond, dtype=np.float64)
        cm = np.asarray(cal_m_hat, dtype=np.float64)
        cp = np.asarray(cal_p_cond, dtype=np.float64)
        cc = np.asarray(cal_correct, dtype=bool)
        quantiles = np.linspace(0.15, 0.85, self.grid_size)

        self.valid_configs_ = []
        if self.mode == "1d":
            ds = np.clip(dm * dp, 0.0, 1.0)
            cs = np.clip(cm * cp, 0.0, 1.0)
            cands = np.unique(np.quantile(ds, quantiles))
            self.delta_eff_ = self.delta / float(self.grid_size)
            for lam in cands:
                ans = cs > lam
                n_ans = int(ans.sum())
                if n_ans == 0:
                    continue
                k_err = int(np.sum(ans & (~cc)))
                pval = exact_binom_cdf(k_err, n_ans, self.alpha)
                if pval <= self.delta_eff_:
                    self.valid_configs_.append(
                        {
                            "threshold": (float(lam),),
                            "n_cal_answered": n_ans,
                            "k_cal_errors": k_err,
                            "p_value": pval,
                            "cal_answer_rate": n_ans / len(cc),
                        }
                    )
        else:
            m_cands = np.unique(np.quantile(dm, quantiles))
            p_cands = np.unique(np.quantile(dp, quantiles))
            self.delta_eff_ = self.delta / float(self.grid_size * self.grid_size)
            for tm in m_cands:
                for tp in p_cands:
                    ans = (cm > tm) & (cp > tp)
                    n_ans = int(ans.sum())
                    if n_ans == 0:
                        continue
                    k_err = int(np.sum(ans & (~cc)))
                    pval = exact_binom_cdf(k_err, n_ans, self.alpha)
                    if pval <= self.delta_eff_:
                        self.valid_configs_.append(
                            {
                                "threshold": (float(tm), float(tp)),
                                "n_cal_answered": n_ans,
                                "k_cal_errors": k_err,
                                "p_value": pval,
                                "cal_answer_rate": n_ans / len(cc),
                            }
                        )

        if not self.valid_configs_:
            self.vacuous_ = True
            self.threshold_ = (1.0,) if self.mode == "1d" else (1.0, 1.0)
            return None

        self.vacuous_ = False
        best = max(
            self.valid_configs_,
            key=lambda d: (d["cal_answer_rate"], -d["p_value"]),
        )
        self.threshold_ = best["threshold"]
        return self.threshold_

    def should_answer(self, m_hat: np.ndarray, p_cond: np.ndarray) -> np.ndarray:
        if self.threshold_ is None:
            raise RuntimeError("OpenSetLTTController must be fitted first")
        mh = np.asarray(m_hat, dtype=np.float64)
        pc = np.asarray(p_cond, dtype=np.float64)
        if self.vacuous_:
            return np.zeros(len(mh), dtype=bool)
        if self.mode == "1d":
            return np.clip(mh * pc, 0.0, 1.0) > self.threshold_[0]
        return (mh > self.threshold_[0]) & (pc > self.threshold_[1])


def evaluate_open_set_decisions(
    answer_mask: np.ndarray,
    top1_correct: np.ndarray,
    gold_in_set: np.ndarray,
    abstain_miss_mask: Optional[np.ndarray] = None,
    abstain_ambig_mask: Optional[np.ndarray] = None,
    m_hat: Optional[np.ndarray] = None,
) -> dict:
    """Evaluate open-set selective risk with explicit marginal vs conditional separation."""
    ans = np.asarray(answer_mask, dtype=bool)
    corr = np.asarray(top1_correct, dtype=bool)
    hit = np.asarray(gold_in_set, dtype=bool)
    n = len(ans)
    if n == 0:
        raise ValueError("Cannot evaluate empty arrays")

    n_ans = int(ans.sum())
    n_wrong_ans = int(np.sum(ans & (~corr)))
    marg_risk = n_wrong_ans / n
    cond_risk = (n_wrong_ans / n_ans) if n_ans > 0 else 0.0
    ans_rate = n_ans / n

    marg_ci = clopper_pearson_ci(n_wrong_ans, n)
    cond_ci = clopper_pearson_ci(n_wrong_ans, n_ans) if n_ans > 0 else (0.0, 1.0)
    ans_ci = clopper_pearson_ci(n_ans, n)

    out: dict = {
        "n_eval": n,
        "n_answered": n_ans,
        "n_abstained": n - n_ans,
        "n_wrong_answered": n_wrong_ans,
        "answer_rate": float(ans_rate),
        "answer_rate_ci95": [float(ans_ci[0]), float(ans_ci[1])],
        "marginal_selective_risk": float(marg_risk),
        "marginal_selective_risk_ci95": [float(marg_ci[0]), float(marg_ci[1])],
        "conditional_selective_risk": float(cond_risk),
        "conditional_selective_risk_ci95": [float(cond_ci[0]), float(cond_ci[1])],
        "proposal_recall": float(hit.mean()),
        "top1_accuracy": float(corr.mean()),
    }

    if m_hat is not None:
        # Miss detection: positive class = miss (y not in S_K), score = 1 - M_hat
        miss_labels = (~hit).astype(np.int64)
        miss_scores = 1.0 - np.asarray(m_hat, dtype=np.float64)
        out["miss_rate"] = float(miss_labels.mean())
        out["miss_detection_auroc"] = float(candid_auroc(miss_scores, miss_labels))

    if abstain_miss_mask is not None and abstain_ambig_mask is not None:
        am = np.asarray(abstain_miss_mask, dtype=bool)
        aa = np.asarray(abstain_ambig_mask, dtype=bool)
        # 3-way true state: miss (~hit), hit_wrong (hit & ~corr), hit_right (hit & corr)
        true_miss = ~hit
        true_hit_wrong = hit & (~corr)
        true_hit_right = hit & corr
        out["abstain_attribution_confusion"] = {
            "ABSTAIN_MISS": {
                "true_miss": int(np.sum(am & true_miss)),
                "true_hit_wrong": int(np.sum(am & true_hit_wrong)),
                "true_hit_right": int(np.sum(am & true_hit_right)),
            },
            "ABSTAIN_AMBIG": {
                "true_miss": int(np.sum(aa & true_miss)),
                "true_hit_wrong": int(np.sum(aa & true_hit_wrong)),
                "true_hit_right": int(np.sum(aa & true_hit_right)),
            },
            "ANSWERED": {
                "true_miss": int(np.sum(ans & true_miss)),
                "true_hit_wrong": int(np.sum(ans & true_hit_wrong)),
                "true_hit_right": int(np.sum(ans & true_hit_right)),
            },
        }
    return out
