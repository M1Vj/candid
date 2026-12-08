"""Statistical inference utilities for CANDID Phase 2 (pure NumPy + stdlib).

Implements v2.1 Spec P1-2 confirmatory rigor:
  - ``clopper_pearson_ci``: Exact Clopper-Pearson binomial confidence interval via
    pure-Python exact binomial tail bisection (zero scipy dependency).
  - ``paired_bootstrap_test``: Deterministic paired bootstrap CI and p-value
    (10,000 resamples, pinned seed).
  - ``holm_bonferroni``: Exact Holm-Bonferroni FWER adjustment (alpha_FWER = 0.05)
    across confirmatory hypotheses H1-H4.
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np


def _binom_cdf(k: int, n: int, p: float) -> float:
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    log_p = math.log(p)
    log_q = math.log(1.0 - p)
    lg_n1 = math.lgamma(n + 1)
    log_terms = [
        lg_n1
        - math.lgamma(j + 1)
        - math.lgamma(n - j + 1)
        + j * log_p
        + (n - j) * log_q
        for j in range(k + 1)
    ]
    m = max(log_terms)
    return float(min(max(math.exp(m) * sum(math.exp(lt - m) for lt in log_terms), 0.0), 1.0))


def _binom_sf(k: int, n: int, p: float) -> float:
    """Exact P(Bin(n, p) >= k)."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    return _binom_cdf(n - k, n, 1.0 - p)


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact Clopper-Pearson (1 - alpha) binomial confidence interval for k/n."""
    if n <= 0:
        return (0.0, 1.0)
    if k < 0 or k > n:
        raise ValueError(f"k={k} must be in [0, {n}]")
    half_alpha = alpha / 2.0

    if k == 0:
        lo = 0.0
    else:
        # Solve P(Bin(n, p) >= k) = alpha/2 (monotonically increasing in p)
        a, b = 0.0, 1.0
        for _ in range(70):
            mid = 0.5 * (a + b)
            if _binom_sf(k, n, mid) < half_alpha:
                a = mid
            else:
                b = mid
        lo = 0.5 * (a + b)

    if k == n:
        hi = 1.0
    else:
        # Solve P(Bin(n, p) <= k) = alpha/2 (monotonically decreasing in p)
        a, b = 0.0, 1.0
        for _ in range(70):
            mid = 0.5 * (a + b)
            if _binom_cdf(k, n, mid) > half_alpha:
                a = mid
            else:
                b = mid
        hi = 0.5 * (a + b)

    return (float(lo), float(hi))


def paired_bootstrap_test(
    values_a: Sequence[float] | np.ndarray,
    values_b: Sequence[float] | np.ndarray,
    *,
    n_resamples: int = 10_000,
    seed: int = 20261204,
    alpha: float = 0.05,
    alternative: str = "greater",
) -> dict[str, float]:
    """Deterministic paired bootstrap for delta = mean(values_a - values_b).

    Parameters
    ----------
    alternative:
        ``"greater"`` tests H1: mean(a - b) > 0;
        ``"less"`` tests H1: mean(a - b) < 0;
        ``"two-sided"`` tests H1: mean(a - b) != 0.
    """
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    if a.ndim != 1 or b.ndim != 1 or len(a) != len(b) or len(a) == 0:
        raise ValueError("values_a and values_b must be non-empty 1D arrays of equal length")
    if alternative not in ("greater", "less", "two-sided"):
        raise ValueError(f"Unsupported alternative {alternative!r}")

    diff = a - b
    n = len(diff)
    obs = float(diff.mean())
    rng = np.random.default_rng(seed)

    # Chunked vectorized bootstrap to keep peak memory small even for n=10034
    deltas = np.empty(n_resamples, dtype=np.float64)
    chunk = 500
    for start in range(0, n_resamples, chunk):
        m = min(chunk, n_resamples - start)
        idx = rng.integers(0, n, size=(m, n))
        deltas[start : start + m] = diff[idx].mean(axis=1)

    lo = float(np.quantile(deltas, alpha / 2.0))
    hi = float(np.quantile(deltas, 1.0 - alpha / 2.0))

    # Centered bootstrap null p-value with +1 continuity correction
    centered = deltas - obs
    if alternative == "greater":
        pval = float((1 + np.sum(centered >= obs)) / (n_resamples + 1))
    elif alternative == "less":
        pval = float((1 + np.sum(centered <= obs)) / (n_resamples + 1))
    else:
        pval = float((1 + np.sum(np.abs(centered) >= abs(obs))) / (n_resamples + 1))

    return {
        "n": int(n),
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "delta": obs,
        "ci_low": lo,
        "ci_high": hi,
        "p_value": pval,
        "n_resamples": int(n_resamples),
        "seed": int(seed),
    }


def holm_bonferroni(
    p_values: Mapping[str, float],
    alpha_fwer: float = 0.05,
) -> dict[str, dict[str, float | bool | int]]:
    """Apply Holm-Bonferroni step-down FWER adjustment across named hypotheses."""
    if not p_values:
        return {}
    if not (0.0 < alpha_fwer < 1.0):
        raise ValueError(f"alpha_fwer must be in (0, 1), got {alpha_fwer}")

    items = sorted(p_values.items(), key=lambda kv: float(kv[1]))
    m = len(items)
    running_max = 0.0
    rejected_so_far = True
    results: dict[str, dict[str, float | bool | int]] = {}

    for rank, (name, raw_p) in enumerate(items):
        p = float(raw_p)
        if not (0.0 <= p <= 1.0):
            raise ValueError(f"p-value for {name!r} out of [0, 1]: {p}")
        mult = m - rank
        adj = min(1.0, max(running_max, p * mult))
        running_max = adj
        threshold = alpha_fwer / mult
        reject = bool(rejected_so_far and (p <= threshold))
        if not reject:
            rejected_so_far = False
        results[name] = {
            "raw_p": p,
            "adjusted_p": float(adj),
            "holm_threshold": float(threshold),
            "rank": rank + 1,
            "reject_null": reject,
        }
    return results
