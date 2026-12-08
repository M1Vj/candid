"""P03 distractor-authoring ablation on full-split gsm8k (owned by this lane).

Usage (repo root): python3 experiments/p03/run_distractors.py

Three option-set regimes with the gold ALWAYS present
(R@K=1 by construction in all three; verified, not assumed), K matched
per item across regimes (mostly 5; some deduped 4/2):

  arithmetic : the row's own gold_option_set (documented rule
               [n, n+1, n-1, 2n, n+10], gold first).
  retrieved  : gold + the 4 numerically nearest DISTINCT golds from the
               full-split gold pool (nearest-neighbour retrieval over real
               labels only), gold first.
  randomstr  : gold + 4 seeded random lowercase strings, verified
               non-matching, gold first.

Same scorer and seeds as N02; 5 seeds. Reports per-regime accuracy
(mean/sd/min/max, Wilson 95% CI, mean chance) and all pairwise gaps, i.e.
how far accuracy moves when only distractor plausibility changes.

Writes results/p03/{distractor_metrics.json,distractor_table.csv,distractor_table.md}.
"""

from __future__ import annotations

import csv
import json
import random
import string
import sys
import time
from pathlib import Path

sys.path.insert(0, ".")
sys.path.insert(0, "src")
sys.path.insert(0, "experiments/n02")

import numpy as np

from bench.metrics import normalize_answer, option_hit
from closed_set import decide, make_backbone  # noqa: E402
from analysis import seed_summary, wilson_ci  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]
FAM = "gsm8k"
FULL = Path("results/p03/full")
OUT = Path("results/p03")

REGIMES = ("arithmetic", "retrieved", "randomstr")


def load_gsm8k() -> list:
    rows = []
    for line in (FULL / f"{FAM}.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def to_float(s: str) -> float:
    return float(str(s).replace(",", "").replace("$", "").strip())


def retrieved_nn_options(gold: str, pool_floats: list, pool_strs: list, k: int) -> list:
    """Gold + (k-1) numerically nearest distinct pool golds (verbatim strings)."""
    g = to_float(gold)
    gold_n = normalize_answer(gold)
    order = sorted(range(len(pool_floats)), key=lambda j: (abs(pool_floats[j] - g), j))
    picked = []
    for j in order:
        if normalize_answer(pool_strs[j]) == gold_n:
            continue
        if pool_strs[j] not in picked:
            picked.append(pool_strs[j])
        if len(picked) == k - 1:
            break
    assert len(picked) == k - 1, f"pool too small around {gold!r}"
    return [gold] + picked


def random_string_options(gold: str, seed: int, k: int) -> list:
    """Gold + (k-1) seeded random lowercase strings (verified non-matching)."""
    rng = random.Random(seed)
    gold_n = normalize_answer(gold)
    picked = []
    while len(picked) < k - 1:
        s = "".join(rng.choice(string.ascii_lowercase) for _ in range(8))
        if normalize_answer(s) != gold_n and s not in picked:
            picked.append(s)
    return [gold] + picked


def main() -> int:
    t0 = time.time()
    rows = load_gsm8k()
    n = len(rows)
    assert n > 8, f"{FAM}: only {n} rows, need the full split"
    # K varies across items (deduped arithmetic sets); every regime uses
    # the SAME per-item K, so K is matched within item across regimes.
    k_counts: dict = {}
    for r in rows:
        kk = len(r["gold_option_set"])
        k_counts[kk] = k_counts.get(kk, 0) + 1
    mean_chance = float(sum(1.0 / len(r["gold_option_set"]) for r in rows) / n)
    backbones = {s: make_backbone(s) for s in SEEDS}
    pool_strs = [r["gold_answer"] for r in rows]
    pool_floats = [to_float(g) for g in pool_strs]

    optsets = {}
    for i, row in enumerate(rows):
        gold = row["gold_answer"]
        ki = len(row["gold_option_set"])
        arith = list(row["gold_option_set"])
        retr = retrieved_nn_options(gold, pool_floats, pool_strs, ki)
        rstr = random_string_options(gold, seed=7000 + i, k=ki)
        for name, opts in (("arithmetic", arith), ("retrieved", retr), ("randomstr", rstr)):
            assert len(opts) == ki, (name, i)
            assert option_hit(gold, opts), (name, i, opts, gold)
        optsets[i] = {"arithmetic": arith, "retrieved": retr, "randomstr": rstr}

    per_regime = {}
    for regime in REGIMES:
        seed_acc, per_item = [], []
        for s in SEEDS:
            bb = backbones[s]
            correct = 0
            for i, row in enumerate(rows):
                out = decide(bb, row["input"], optsets[i][regime], seed=s)
                if normalize_answer(out["pred_option"]) == normalize_answer(row["gold_answer"]):
                    correct += 1
            seed_acc.append(correct / n)
        # per-item accuracy averaged over seeds (for the R@K=1 difficulty view)
        for i, row in enumerate(rows):
            c = sum(
                1 for s in SEEDS
                if normalize_answer(
                    decide(backbones[s], row["input"], optsets[i][regime], seed=s)["pred_option"]
                ) == normalize_answer(row["gold_answer"])
            )
            per_item.append(c / len(SEEDS))
        agg = seed_summary(seed_acc)
        x_round = int(round(agg["mean"] * n))
        lo, hi = wilson_ci(x_round, n)
        per_regime[regime] = {
            "n": n, "K_counts": {str(kk): vv for kk, vv in k_counts.items()},
            "R@K": 1.0, "mean_chance": mean_chance,
            "acc_mean": agg["mean"], "acc_sd": agg["sd"],
            "acc_min": agg["min"], "acc_max": agg["max"],
            "seed_acc": seed_acc, "wilson95": [lo, hi],
            "mean_item_acc": float(np.mean(per_item)),
        }
        print(f"{regime}: R@K=1.0 acc={agg['mean']:.3f}±{agg['sd']:.3f} "
              f"mean_chance={mean_chance:.3f} CI=[{lo:.3f},{hi:.3f}]", flush=True)

    gaps = {}
    for a in REGIMES:
        for b in REGIMES:
            if a < b:
                gaps[f"{a}_minus_{b}"] = per_regime[a]["acc_mean"] - per_regime[b]["acc_mean"]
    spread = max(r["acc_mean"] for r in per_regime.values()) - min(
        r["acc_mean"] for r in per_regime.values())
    print(f"gaps={ {k: round(v, 4) for k, v in gaps.items()} } max_spread={spread:.4f}")

    metrics = {
        "family": FAM, "seeds": SEEDS, "K_counts": {str(kk): vv for kk, vv in k_counts.items()},
        "mean_chance": mean_chance, "regimes": per_regime,
        "pairwise_gaps_acc": gaps, "max_spread_acc": spread,
        "cpu_wall_seconds": time.time() - t0,
        "method": ("gold always present (R@K=1), gold first, same scorer+seeds; "
                   "K matched per item across regimes (mostly 5); "
                   "only distractor content varies; randomstr seeded per item (7000+i)"),
    }
    (OUT / "distractor_metrics.json").write_text(json.dumps(metrics, indent=2))
    with open(OUT / "distractor_table.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["regime", "n", "K_mode", "R@K", "acc_mean", "acc_sd",
                    "acc_min", "acc_max", "mean_chance", "wilson_lo", "wilson_hi"])
        for regime in REGIMES:
            r = per_regime[regime]
            kmode = max(k_counts, key=lambda kk: k_counts[kk])
            w.writerow([regime, r["n"], kmode, f"{r['R@K']:.3f}",
                        f"{r['acc_mean']:.3f}", f"{r['acc_sd']:.3f}",
                        f"{r['acc_min']:.3f}", f"{r['acc_max']:.3f}",
                        f"{r['mean_chance']:.3f}", f"{r['wilson95'][0]:.3f}",
                        f"{r['wilson95'][1]:.3f}"])
    lines = ["| regime | n | K | R@K | acc (mean±sd, seeds=5) | chance | 95% CI |",
             "|---|---|---|---|---|---|---|"]
    for regime in REGIMES:
        r = per_regime[regime]
        kmode = max(k_counts, key=lambda kk: k_counts[kk])
        lines.append(f"| {regime} | {r['n']} | {kmode} | {r['R@K']:.2f} | "
                     f"{r['acc_mean']:.3f}±{r['acc_sd']:.3f} | {r['mean_chance']:.3f} | "
                     f"[{r['wilson95'][0]:.2f},{r['wilson95'][1]:.2f}] |")
    lines.append(f"\npairwise gaps (acc): { {k: round(v, 4) for k, v in gaps.items()} }; "
                 f"max spread {spread:.4f} at fixed R@K=1.")
    (OUT / "distractor_table.md").write_text("\n".join(lines) + "\n")
    print(f"wrote results/p03/distractor_* wall={time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
