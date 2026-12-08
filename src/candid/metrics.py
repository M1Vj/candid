"""Preregistered estimator set for CANDID.

All functions take plain numpy arrays; no sklearn/scipy dependency so the
package stays CPU-installable offline.

Conventions
-----------
probs: (N, C) predicted distribution, rows sum to 1.
labels: (N,) integer gold class in [0, C).
confidence: max prob; prediction: argmax prob.
n_bins: positive integer for binned estimators; nonpositive counts raise
    ValueError rather than describing an empty partition as calibrated.

Estimators
----------
ece: equal-width binned expected calibration error.
debiased_ece: noise-subtracted ECE. Per bin, subtract the expected absolute
    deviation of the accuracy estimate under perfect calibration,
    E|acc - conf| ~= sqrt(2*conf*(1-conf)/(pi*n_b)) (normal approximation
    to the binomial), floored at zero, then take the weighted mean. This
    matches the Roelofs et al. intuition that small bins inflate raw ECE.
brier_score: mean squared error to one-hot labels.
murphy_decomposition: per-class one-vs-rest binned decomposition into
    (reliability, resolution, uncertainty) averaged over classes.
selective_risk_at_fpr: error detector s = 1 - confidence; threshold chosen
    on correct samples so P(abstain | correct) <= fpr_target; report risk
    P(error | retained) and coverage P(retained).
coverage: fraction not abstained.
auroc / auprc: error-detection scores (positive = error, score = 1-conf).
"""

from __future__ import annotations

from operator import index

import numpy as np


def _as_arrays(probs, labels):
    P = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    assert P.ndim == 2 and y.ndim == 1 and len(P) == len(y)
    return P, y


def _bin_edges(n_bins: int) -> np.ndarray:
    """Reject empty bin partitions instead of reporting zero calibration error."""
    if n_bins <= 0:
        raise ValueError("n_bins must be greater than zero")
    # Convert before addition so fixed-width NumPy integers cannot wrap.
    return np.linspace(0.0, 1.0, index(n_bins) + 1)


def ece(probs, labels, n_bins: int = 10) -> float:
    P, y = _as_arrays(probs, labels)
    conf = P.max(axis=1)
    pred = P.argmax(axis=1)
    correct = (pred == y).astype(np.float64)
    edges = _bin_edges(n_bins)
    total = 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        m = (conf > lo) & (conf <= hi) if b > 0 else (conf >= lo) & (conf <= hi)
        n_b = int(m.sum())
        if n_b == 0:
            continue
        total += (n_b / len(y)) * abs(float(correct[m].mean()) - float(conf[m].mean()))
    return float(total)


def debiased_ece(probs, labels, n_bins: int = 10) -> float:
    P, y = _as_arrays(probs, labels)
    conf = P.max(axis=1)
    pred = P.argmax(axis=1)
    correct = (pred == y).astype(np.float64)
    edges = _bin_edges(n_bins)
    total = 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        m = (conf > lo) & (conf <= hi) if b > 0 else (conf >= lo) & (conf <= hi)
        n_b = int(m.sum())
        if n_b == 0:
            continue
        c_b = float(conf[m].mean())
        a_b = float(correct[m].mean())
        # Expected |acc - conf| under perfect calibration (normal approx).
        noise = float(np.sqrt(2.0 * c_b * (1.0 - c_b) / (np.pi * n_b)))
        total += (n_b / len(y)) * max(0.0, abs(a_b - c_b) - noise)
    return float(total)


def brier_score(probs, labels) -> float:
    P, y = _as_arrays(probs, labels)
    Y = np.zeros_like(P)
    Y[np.arange(len(y)), y] = 1.0
    return float(np.mean(np.sum((P - Y) ** 2, axis=1)))


def murphy_decomposition(probs, labels, n_bins: int = 10) -> dict:
    """One-vs-rest binned Murphy decomposition, averaged over classes."""
    P, y = _as_arrays(probs, labels)
    N, C = P.shape
    edges = _bin_edges(n_bins)
    rels, ress, uncs = [], [], []
    for c in range(C):
        pc = P[:, c]
        yc = (y == c).astype(np.float64)
        base = float(yc.mean())
        uncs.append(base * (1.0 - base))
        rel, res = 0.0, 0.0
        for b in range(n_bins):
            lo, hi = edges[b], edges[b + 1]
            m = (pc > lo) & (pc <= hi) if b > 0 else (pc >= lo) & (pc <= hi)
            n_b = int(m.sum())
            if n_b == 0:
                continue
            w = n_b / N
            rel += w * (float(yc[m].mean()) - float(pc[m].mean())) ** 2
            res += w * (float(yc[m].mean()) - base) ** 2
        rels.append(rel)
        ress.append(res)
    return {
        "reliability": float(np.mean(rels)),
        "resolution": float(np.mean(ress)),
        "uncertainty": float(np.mean(uncs)),
        "brier": brier_score(P, y),
    }


def selective_risk_at_fpr(confidences, correctness, fpr_target: float = 0.1) -> dict:
    """Abstain on s = 1 - confidence with FPR capped on correct samples.

    FPR here = P(abstain | correct). Start with the (1 - fpr_target)
    quantile of s among correct samples (higher interpolation), abstaining
    iff s >= tau. Keep an already-valid threshold; otherwise raise it to
    the first representable value above a correct-score group that meets
    the cap. Ties are never split.

    For finite one-dimensional confidences in [0, 1] with both correctness
    classes present, compare the binary64 empirical ratio (number of correct
    samples abstained / number correct) to the supplied floating target
    without reducing either scalar's precision. Thresholds may exceed 1 or
    be subnormal; retain their full precision when reconstructing the mask.
    Returns threshold, coverage, selective risk, and counts.

    The legacy single-class/empty-input branch is unchanged: it reports no
    abstentions and threshold 1.0, which is a sentinel, not necessarily an
    executable cutoff (a zero confidence has score 1).
    """
    conf = np.asarray(confidences, dtype=np.float64)
    corr = np.asarray(correctness, dtype=bool)
    assert len(conf) == len(corr) and 0.0 < fpr_target < 1.0
    s = 1.0 - conf
    if corr.sum() == 0 or (~corr).sum() == 0:
        return {"threshold": 1.0, "coverage": 1.0, "selective_risk": float((~corr).mean()),
                "n_retained": int(len(conf)), "n_abstained": 0}
    tau = float(np.quantile(s[corr], 1.0 - fpr_target, method="higher"))
    correct_scores = s[corr]
    n_correct = len(correct_scores)
    if np.float64(int(np.count_nonzero(correct_scores >= tau)) / n_correct) > fpr_target:
        values, group_sizes = np.unique(correct_scores, return_counts=True)
        n_above = n_correct
        for boundary, group_size in zip(values, group_sizes):
            n_above -= int(group_size)
            # Strong float64 rates avoid float16/32 target scalar promotion.
            if np.float64(n_above / n_correct) <= fpr_target:
                # The successor of zero is intentionally subnormal.
                with np.errstate(under="ignore"):
                    tau = float(np.nextafter(boundary, np.inf))
                break
    abstain = s >= tau
    retained = ~abstain
    n_ret = int(retained.sum())
    risk = float((~corr[retained]).mean()) if n_ret else 0.0
    return {"threshold": tau, "coverage": float(n_ret / len(conf)),
            "selective_risk": risk, "n_retained": n_ret,
            "n_abstained": int(abstain.sum())}


def coverage(abstained) -> float:
    a = np.asarray(abstained, dtype=bool)
    return float((~a).mean()) if len(a) else 1.0


def auroc(scores, labels) -> float:
    """P(score_pos > score_neg) + 0.5 P(tie); 0.5 if degenerate.

    Uses linear auxiliary memory rather than a matrix of all score pairs.
    """
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    # Count strictly smaller and equal negative scores without allocating
    # a positive-by-negative matrix. NaN pairs contribute zero, as in the
    # pairwise comparisons, but still count toward the original denominator.
    n_pairs = len(pos) * len(neg)
    neg = np.sort(neg[~np.isnan(neg)])
    pos = pos[~np.isnan(pos)]
    left = np.searchsorted(neg, pos, side="left")
    right = np.searchsorted(neg, pos, side="right")
    # Python integers avoid overflowing fixed-width pair-count accumulators.
    gt = sum(map(int, left)) / n_pairs
    eq = sum(map(int, right - left)) / n_pairs
    return float(gt + 0.5 * eq)


def auprc(scores, labels) -> float:
    """Step-function average precision (positive = 1), grouping tied scores.

    Sum recall increments times precision at each distinct score threshold;
    this is not trapezoidal PR area or precision-envelope interpolation.
    """
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    P = int((y == 1).sum())
    if P == 0:
        return 0.0
    order = np.argsort(-s, kind="stable")
    ys = y[order]
    tp_cum = np.cumsum(ys == 1)
    sorted_scores = s[order]
    # A threshold includes every row with that score, never part of a tie.
    ends = np.r_[np.flatnonzero(sorted_scores[:-1] != sorted_scores[1:]), len(ys) - 1]
    prec = tp_cum[ends] / (ends + 1)
    rec = tp_cum[ends] / P
    # Integrate the step-function precision-recall curve.
    ap = 0.0
    prev_r = 0.0
    for p, r in zip(prec.tolist(), rec.tolist()):
        ap += (r - prev_r) * p
        prev_r = r
    return float(ap)
