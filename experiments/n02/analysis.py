"""N02 analysis utilities (owned by this lane): seed replication + task-controlled stats.

All functions are stdlib + numpy. No statistical test is run without its
assumptions being checked by a paired ``check_*`` function whose verdict is
reported alongside the result; any test whose assumptions fail is reported
as ``not_run`` with the reason, never as a p-value.

Conventions
-----------
- One observation = one fixture row, seed-averaged (averaging over seeds
  FIRST avoids pseudo-replication: the same row under 5 seeds is not 5
  independent items).
- ``correct`` in {0,1} per (row, seed); ``row_score`` = mean over seeds.
- R@K ``hit`` in {0,1} per row (deterministic by construction for all
  three arms; verified, not estimated).
"""

from __future__ import annotations

import math
import random as _random

import numpy as np

Z95 = 1.959963984540054


def wilson_ci(x: float, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson 95% interval for a binomial proportion (x successes of n).

    Assumption: n independent Bernoulli trials with fixed p. Here n =
    distinct fixture rows (seeds averaged first, so no repeated row).
    """
    if n <= 0:
        return (0.0, 1.0)
    p = x / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def check_binomial_assumptions(n: int, k_constant: bool, distinct_rows: bool) -> dict:
    return {
        "n_rows": n,
        "k_constant_within_family": bool(k_constant),
        "distinct_rows": bool(distinct_rows),
        "ok": bool(n >= 5 and k_constant and distinct_rows),
        "note": "n>=5, single K (one chance level), distinct rows; "
                "seeds averaged first so rows are not repeated.",
    }


def monte_carlo_chance_p(
    row_scores: list[float],
    chance: float,
    n_seeds: int,
    n_rep: int = 20000,
    seed: int = 12345,
) -> dict:
    """One-sided Monte Carlo p for H0: scorer picks uniformly among K.

    Null: each (row, seed) correct ~ Bernoulli(chance) independently; the
    test statistic is the seed-averaged accuracy. Replicates the exact
    averaging pipeline under H0. Assumption: under H0 every option is
    equiprobable (this IS the chance claim being tested) and rows are
    independent (distinct fixture rows). Seeded RNG; exact draws reported.
    """
    rng = _random.Random(seed)
    n = len(row_scores)
    obs = float(np.mean(row_scores))
    # Each row_score is a mean over n_seeds Bernoulli(chance) under H0.
    sims = []
    for _ in range(n_rep):
        draws = [sum(1 for _ in range(n_seeds) if rng.random() < chance) / n_seeds for _ in range(n)]
        sims.append(float(np.mean(draws)))
    sims = np.asarray(sims)
    p = float((sims >= obs).mean())
    return {"observed": obs, "chance": chance, "p_one_sided": p, "n_rep": n_rep, "seed": seed}


def phi_correlation(hits: list[int], correct: list[int]) -> dict:
    """Pooled binary-binary association (phi = Pearson on 0/1), DESCRIPTIVE.

    Reported with a Fisher-z 95% CI for reference, but flagged: Fisher-z
    assumes bivariate normality, which binary data violates. No p-value is
    claimed from this; inference comes from the permutation/sign tests.
    """
    h = np.asarray(hits, dtype=np.float64)
    c = np.asarray(correct, dtype=np.float64)
    n = len(h)
    if n < 3 or h.std() == 0 or c.std() == 0:
        return {"phi": None, "ci95": None, "n": n, "note": "degenerate: no variance"}
    r = float(np.corrcoef(h, c)[0, 1])
    if abs(r) >= 1.0:
        return {"phi": r, "ci95": (r, r), "n": n, "note": "perfect association"}
    z = 0.5 * math.log((1 + r) / (1 - r))
    se = 1.0 / math.sqrt(n - 3)
    lo_z, hi_z = z - Z95 * se, z + Z95 * se
    return {
        "phi": r,
        "ci95": (
            (math.exp(2 * lo_z) - 1) / (math.exp(2 * lo_z) + 1),
            (math.exp(2 * hi_z) - 1) / (math.exp(2 * hi_z) + 1),
        ),
        "n": n,
        "note": "descriptive only; Fisher-z normality assumption violated for binary data",
    }


def check_sign_test_assumptions(n_families: int, all_positive: bool) -> dict:
    return {
        "n_families": n_families,
        "assumption": "family gaps independent (six distinct sources/splits); "
                      "under H0 (R@K irrelevant within task) each gap sign is a fair coin",
        "ok": bool(n_families >= 6),
        "note": "only 6 families: exact binomial p reported, labelled small-N.",
    }


def sign_test(n_positive: int, n_total: int) -> dict:
    """Exact one-sided sign test: H0 p=0.5 per family gap sign."""
    p = sum(math.comb(n_total, k) for k in range(n_positive, n_total + 1)) / (2 ** n_total)
    return {"n_positive": n_positive, "n_total": n_total, "p_one_sided": float(p)}


def seed_summary(values_per_seed: list[float]) -> dict:
    v = np.asarray(values_per_seed, dtype=np.float64)
    return {
        "mean": float(v.mean()),
        "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
        "min": float(v.min()),
        "max": float(v.max()),
        "n_seeds": len(v),
    }
