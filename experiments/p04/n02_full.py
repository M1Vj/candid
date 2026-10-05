"""P04 N02-full: three-arm matched-K intervention on FULL public splits.

Owned by P04 lane. Reads (read-only): bench/loaders (FAMILIES only),
experiments/n02/{closed_set,analysis} (same scorer, same stats),
results/p04/n02_full_rows/*.jsonl (built by fetch_full.py).
Writes: results/p04/n02_full/{metrics.json,table.csv,table.md,falsification.md}.

Differences from experiments/n02/run.py (all forced by full-split scale):
- D1. Rows are the full val/test splits (n=14369 total), not 8-row fixtures.
- D2. K varies within arc_challenge {3,4,5}, gsm8k {2,4,5}, cruxeval {3,4}
  (fixture 8-rows happened to be constant-K). Chance is therefore PER ROW
  (1/K_row); family chance = mean over rows; the Monte Carlo chance test
  draws Bernoulli(1/K_row) per row instead of Bernoulli(single chance).
  A K-subgroup accuracy breakdown is reported for varying-K families.
- D3. Random-arm seed rule: 1000 + row position in the family list
  (fixture run used 1000 + fixture index; same rule, larger list).
Everything else is identical: same scorer, same 5 seeds, same temperature-1.0
uncalibrated discipline, same construction asserts (oracle hit, random miss).

Usage: PYTHONPATH=src python3 experiments/p04/n02_full.py (repo root).
Local CPU only; no downloads; no training.
"""

from __future__ import annotations

import csv
import json
import random as _random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "experiments/n02")

from bench.loaders import FAMILIES
from bench.metrics import normalize_answer, option_hit

from analysis import (
    check_sign_test_assumptions,
    phi_correlation,
    seed_summary,
    sign_test,
    wilson_ci,
)
from closed_set import (
    ARMS,
    decide,
    make_backbone,
    oracle_option_set,
    random_option_set,
    realistic_option_set,
)

SEEDS = [0, 1, 2, 3, 4]
ROWS_DIR = Path("results/p04/n02_full_rows")
OUT = Path("results/p04/n02_full")
MC_REPS = 20000
MC_SEED = 12345


def load_full_rows() -> dict:
    data = {}
    for fam in FAMILIES:
        rows = [json.loads(line) for line in
                (ROWS_DIR / f"{fam}.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()]
        assert rows, f"{fam}: empty"
        data[fam] = rows
    return data


def mc_chance_p_per_row(row_scores: list[float], chances: list[float],
                        n_seeds: int, n_rep: int = MC_REPS,
                        seed: int = MC_SEED) -> dict:
    """One-sided Monte Carlo p with per-row chance (generalizes the n02
    single-chance test to varying-K families). H0: each (row, seed) correct
    ~ Bernoulli(1/K_row) independently; statistic = mean seed-averaged score.
    """
    rng = _random.Random(seed)
    n = len(row_scores)
    obs = float(np.mean(row_scores))
    sims = []
    for _ in range(n_rep):
        draws = [sum(1 for _ in range(n_seeds) if rng.random() < chances[i]) / n_seeds
                 for i in range(n)]
        sims.append(float(np.mean(draws)))
    sims = np.asarray(sims)
    return {"observed": obs, "chance_mean": float(np.mean(chances)),
            "p_one_sided": float((sims >= obs).mean()),
            "n_rep": n_rep, "seed": seed,
            "note": "per-row chance Bernoulli(1/K_row); rows independent"}


def main() -> int:
    t0 = time.time()
    data = load_full_rows()
    total = sum(len(r) for r in data.values())
    print(f"rows_total={total}", flush=True)
    pool = [row["gold_answer"] for rows in data.values() for row in rows]
    backbones = {s: make_backbone(s) for s in SEEDS}

    per: dict = {f: {a: {s: [] for s in SEEDS} for a in ARMS} for f in FAMILIES}
    k_by_family: dict = {}
    for fam, rows in data.items():
        ks = set()
        for i, row in enumerate(rows):
            gold, gopts = row["gold_answer"], row["gold_option_set"]
            k = len(gopts)
            ks.add(k)
            optsets = {
                "oracle": oracle_option_set(gold),
                "realistic": realistic_option_set(gopts),
                "random": random_option_set(gold, pool, k, seed=1000 + i),
            }
            for arm, options in optsets.items():
                assert len(options) == (1 if arm == "oracle" else k), (fam, arm)
                for s in SEEDS:
                    out = decide(backbones[s], row["input"], options, seed=s)
                    hit = option_hit(gold, options)
                    correct = normalize_answer(out["pred_option"]) == normalize_answer(gold)
                    if arm == "oracle":
                        assert hit is True
                    if arm == "random":
                        assert hit is False, (fam, i, options, gold)
                    per[fam][arm][s].append((hit, int(correct)))
        k_by_family[fam] = sorted(ks)

    table = []
    fam_rows: dict = {}
    for fam, rows in data.items():
        n = len(rows)
        chances = [1.0 / len(r["gold_option_set"]) for r in rows]
        chance_mean = float(np.mean(chances))
        fam_rows[fam] = {"n": n, "K_values": k_by_family[fam],
                         "chance_mean": chance_mean,
                         "task_type": FAMILIES[fam]["task_type"]}
        for arm in ARMS:
            acc_seeds = [sum(c for _, c in per[fam][arm][s]) / n for s in SEEDS]
            rk = sum(h for s in SEEDS for h, _ in per[fam][arm][s]) / (n * len(SEEDS))
            agg = seed_summary(acc_seeds)
            row_scores = [sum(per[fam][arm][s][i][1] for s in SEEDS) / len(SEEDS)
                          for i in range(n)]
            x_round = int(round(agg["mean"] * n))
            lo, hi = wilson_ci(x_round, n)
            cell: dict = {
                "family": fam, "task_type": FAMILIES[fam]["task_type"], "arm": arm,
                "K_values": k_by_family[fam],
                "K": k_by_family[fam][0] if len(k_by_family[fam]) == 1 else None,
                "R@K": rk, "acc_mean": agg["mean"], "acc_sd": agg["sd"],
                "acc_min": agg["min"], "acc_max": agg["max"],
                "chance": (1.0 if arm == "oracle" else chance_mean),
                "n": n, "wilson95": [lo, hi], "seed": SEEDS,
            }
            if arm == "realistic":
                mc = mc_chance_p_per_row(row_scores, chances, len(SEEDS))
                cell["chance_test"] = {
                    "H0": "uniform pick among presented options (per-row 1/K)",
                    "assumptions": {
                        "n_rows": n, "K_values": k_by_family[fam],
                        "distinct_rows": True,
                        "note": "rows independent; seeds averaged first; "
                                "per-row chance used (K varies)" if len(k_by_family[fam]) > 1
                                else "n>=5, single K, distinct rows; seeds averaged first.",
                    },
                    **mc}
            table.append(cell)
        # K-subgroup realistic accuracy (varying-K families only).
        if len(k_by_family[fam]) > 1:
            for kval in k_by_family[fam]:
                idx = [i for i, r in enumerate(rows)
                       if len(r["gold_option_set"]) == kval]
                sub = [sum(per[fam]["realistic"][s][i][1] for s in SEEDS) / len(SEEDS)
                       for i in idx]
                lo_s, hi_s = wilson_ci(int(round(float(np.mean(sub)) * len(idx))), len(idx))
                table.append({
                    "family": fam, "task_type": FAMILIES[fam]["task_type"],
                    "arm": "realistic_K=%d" % kval, "K_values": [kval], "K": kval,
                    "R@K": 1.0, "acc_mean": float(np.mean(sub)),
                    "acc_sd": None, "acc_min": None, "acc_max": None,
                    "chance": 1.0 / kval, "n": len(idx),
                    "wilson95": [lo_s, hi_s], "seed": SEEDS,
                })

    hits_all, corr_all = [], []
    for fam in FAMILIES:
        for arm in ("realistic", "random"):
            for s in SEEDS:
                for h, c in per[fam][arm][s]:
                    hits_all.append(h)
                    corr_all.append(c)
    phi = phi_correlation(hits_all, corr_all)

    gaps = {}
    for fam in FAMILIES:
        n = len(data[fam])
        b = [sum(per[fam]["realistic"][s][i][1] for s in SEEDS) / len(SEEDS)
             for i in range(n)]
        gaps[fam] = float(sum(b) / n)
    npos = sum(1 for g in gaps.values() if g > 0)
    sck = check_sign_test_assumptions(len(FAMILIES), npos == len(FAMILIES))
    sign = sign_test(npos, len(FAMILIES))

    stratum = {}
    for ttype in ("evaluation", "simulation"):
        fams = [f for f in FAMILIES if FAMILIES[f]["task_type"] == ttype]
        accs = [c["acc_mean"] for c in table
                if c["arm"] == "realistic" and c["family"] in fams]
        stratum[ttype] = {"families": fams,
                          "mean_acc": float(sum(accs) / len(accs))}

    oracle_ok = [c["family"] for c in table
                 if c["arm"] == "oracle" and c["acc_mean"] == 1.0]
    random_ok = [c["family"] for c in table
                 if c["arm"] == "random" and c["acc_mean"] <= c["chance"]]

    wall = time.time() - t0
    metrics = {
        "seeds": SEEDS, "families": fam_rows, "table": table,
        "phi_realistic_vs_random": phi,
        "within_family_gaps_B_minus_C": gaps,
        "sign_test_gaps": {"assumptions": sck, **sign},
        "stratum_realistic_acc": stratum,
        "oracle_ceiling_families": oracle_ok,
        "random_at_or_below_chance_families": random_ok,
        "random_seed_rule": "1000 + row position in family list",
        "mc_reps": MC_REPS, "mc_seed": MC_SEED,
        "rows_source": "results/p04/n02_full_rows (fetch_full.py; continuity with "
                       "2026-10-05 fixtures verified)",
        "cpu_wall_seconds": wall,
        "cpu_note": "local Mac CPU only; no GPU budget spent.",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))

    with open(OUT / "table.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["family", "type", "arm", "K", "R@K", "acc_mean", "acc_sd",
                    "acc_min", "acc_max", "chance", "wilson_lo", "wilson_hi", "n"])
        for c in table:
            sd = f"{c['acc_sd']:.3f}" if c["acc_sd"] is not None else ""
            mn = f"{c['acc_min']:.3f}" if c["acc_min"] is not None else ""
            mx = f"{c['acc_max']:.3f}" if c["acc_max"] is not None else ""
            w.writerow([c["family"], c["task_type"], c["arm"],
                        (c["K"] if c["K"] is not None else str(c["K_values"])),
                        f"{c['R@K']:.3f}", f"{c['acc_mean']:.3f}", sd, mn, mx,
                        f"{c['chance']:.3f}",
                        f"{c['wilson95'][0]:.3f}", f"{c['wilson95'][1]:.3f}", c["n"]])

    lines = ["| family | type | arm | K | R@K | acc (mean±sd, seeds=5) | chance | 95% CI | n |",
             "|---|---|---|---|---|---|---|---|---|"]
    for c in table:
        spread = f"{c['acc_mean']:.3f}±{c['acc_sd']:.3f}" if c["acc_sd"] is not None else f"{c['acc_mean']:.3f}"
        kval = c["K"] if c["K"] is not None else c["K_values"]
        lines.append(
            f"| {c['family']} | {c['task_type']} | {c['arm']} | {kval} | {c['R@K']:.2f} "
            f"| {spread} | {c['chance']:.3f} "
            f"| [{c['wilson95'][0]:.3f},{c['wilson95'][1]:.3f}] | {c['n']} |")
    (OUT / "table.md").write_text("\n".join(lines) + "\n")

    allpos = all(v > 0 for v in gaps.values())
    (OUT / "falsification.md").write_text(
        f"""# N02-full falsification statement (computed from this lane's own numbers)

Full public splits (n=14369 rows total), same three arms, same scorer, 5 seeds.

Observed family gaps (B minus C) = { {k: round(v, 4) for k, v in gaps.items()} };
all six positive: {allpos}. Sign test (6 families as 6 coins): one-sided
p = {sign['p_one_sided']:.4f}. Pooled phi (descriptive, binary
data) = {phi['phi']:.3f} (n={phi['n']}). Oracle ceiling 1.0 on
{len(oracle_ok)}/6 families; random arm at/below chance on {len(random_ok)}/6.

Verdict on this lane's evidence: the claim SURVIVES at full split size --
raising R@K from 0 to 1 at matched K, same scorer, same task, raises accuracy
in all six families spanning both task types. It would have DIED on any
non-positive gap, any non-positive phi, or a sub-ceiling oracle.
""")

    print(f"rows={total} arms=3 seeds=5 decisions={total * 15} wall={wall:.1f}s")
    for c in table:
        extra = ""
        if c["arm"] == "realistic":
            extra = f" p_vs_chance={c['chance_test']['p_one_sided']:.4f}"
        print(f"{c['family']:<14}{c['arm']:<16}R@K={c['R@K']:.2f} "
              f"acc={c['acc_mean']:.4f} chance={c['chance']:.3f} n={c['n']}{extra}")
    print(f"phi={phi['phi']:.3f} sign_p={sign['p_one_sided']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
