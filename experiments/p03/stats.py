"""P03 shared stats (owned by this lane): partial correlation, IRLS logistic LR test.

Stdlib + numpy only. No sklearn on this machine.
"""

from __future__ import annotations

import math

import numpy as np

Z95 = 1.959963984540054


def pearson(x, y) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 3 or x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def partial_corr(y, x, z) -> dict:
    """Pearson partial correlation r(y,x | z) via linear residuals."""
    y = np.asarray(y, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    n = len(y)
    Z = np.column_stack([np.ones(n), z])
    beta_y, *_ = np.linalg.lstsq(Z, y, rcond=None)
    beta_x, *_ = np.linalg.lstsq(Z, x, rcond=None)
    ry = y - Z @ beta_y
    rx = x - Z @ beta_x
    r = pearson(rx, ry)
    return {"r": r, "n": n}


def chi2_1_sf(d: float) -> float:
    """Survival function of chi-square(1) at d (d >= 0)."""
    if d <= 0:
        return 1.0
    return float(math.erfc(math.sqrt(d / 2.0)))


def irls_logit(y, X, max_iter: int = 200, tol: float = 1e-8) -> dict:
    """Logistic regression by IRLS. Returns beta, ll, n_iter, converged.

    With complete separation (our R@K=0 => y=0 mechanism) coefficients
    diverge; we cap iterations and report the flag instead of pretending
    convergence.
    """
    y = np.asarray(y, dtype=np.float64)
    X = np.asarray(X, dtype=np.float64)
    n, p = X.shape
    beta = np.zeros(p)
    for it in range(max_iter):
        lin = X @ beta
        mu = 1.0 / (1.0 + np.exp(-np.clip(lin, -500, 500)))
        mu = np.clip(mu, 1e-12, 1 - 1e-12)
        w = mu * (1 - mu)
        grad = X.T @ (y - mu)
        hess = (X.T * w) @ X
        try:
            step = np.linalg.solve(hess + 1e-10 * np.eye(p), grad)
        except np.linalg.LinAlgError:
            return {"beta": beta.tolist(), "ll": loglik(y, X, beta),
                    "n_iter": it, "converged": False, "singular": True}
        beta = beta + step
        if float(np.max(np.abs(step))) < tol:
            return {"beta": beta.tolist(), "ll": loglik(y, X, beta),
                    "n_iter": it + 1, "converged": True, "singular": False}
    return {"beta": beta.tolist(), "ll": loglik(y, X, beta),
            "n_iter": max_iter, "converged": False, "singular": False}


def loglik(y, X, beta) -> float:
    lin = np.asarray(X, dtype=np.float64) @ np.asarray(beta, dtype=np.float64)
    mu = 1.0 / (1.0 + np.exp(-np.clip(lin, -500, 500)))
    mu = np.clip(mu, 1e-12, 1 - 1e-12)
    y = np.asarray(y, dtype=np.float64)
    return float(np.sum(y * np.log(mu) + (1 - y) * np.log(1 - mu)))


def lr_test(y, X_red, X_full) -> dict:
    """Likelihood-ratio comparison of nested logistic models."""
    red = irls_logit(y, X_red)
    full = irls_logit(y, X_full)
    d = 2.0 * (full["ll"] - red["ll"])
    # Complete separation check: predictor perfectly separates y.
    return {
        "D": float(d),
        "df": int(X_full.shape[1] - X_red.shape[1]),
        "p_chi2": chi2_1_sf(max(0.0, d)),
        "ll_reduced": red["ll"],
        "ll_full": full["ll"],
        "reduced_converged": red["converged"],
        "full_converged": full["converged"],
        "full_beta": full["beta"],
        "n": int(len(np.asarray(y))),
    }


def check_separation(y, h) -> dict:
    """Test whether binary predictor h perfectly separates binary y."""
    y = np.asarray(y)
    h = np.asarray(h)
    # The tautology mechanism: h==0 => y==0 always?
    leak = bool(np.all(y[h == 0] == 0)) if np.any(h == 0) else False
    return {
        "h0_implies_y0": leak,
        "n_h0": int(np.sum(h == 0)),
        "n_h1": int(np.sum(h == 1)),
        "y1_rate_given_h1": float(np.mean(y[h == 1])) if np.any(h == 1) else float("nan"),
    }


def stratify_gaps(conf, acc1, acc0, n_bins: int, label: str) -> dict:
    """Split items into n_bins by conf quantiles; report per-bin R1/R0/gap."""
    conf = np.asarray(conf, dtype=np.float64)
    acc1 = np.asarray(acc1, dtype=np.float64)
    acc0 = np.asarray(acc0, dtype=np.float64)
    qs = np.quantile(conf, np.linspace(0, 1, n_bins + 1))
    # Guard duplicate edges (e.g. conf with few unique values like sst2 K=2).
    edges = sorted(set(float(q) for q in qs))
    bins = []
    for b in range(len(edges) - 1):
        lo, hi = edges[b], edges[b + 1]
        if b == len(edges) - 2:
            m = (conf >= lo) & (conf <= hi)
        else:
            m = (conf >= lo) & (conf < hi)
        if int(m.sum()) == 0:
            continue
        bins.append({
            "bin": b, "lo": lo, "hi": hi, "n": int(m.sum()),
            "mean_R1_acc": float(np.mean(acc1[m])),
            "mean_R0_acc": float(np.mean(acc0[m])),
            "gap": float(np.mean(acc1[m]) - np.mean(acc0[m])),
        })
    return {"scheme": label, "n_bins_requested": n_bins,
            "n_bins_actual": len(bins), "edges": edges, "bins": bins}
