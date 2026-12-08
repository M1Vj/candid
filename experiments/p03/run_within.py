"""P03 within-task item-level analysis (owned by this lane).

Usage (repo root): python3 experiments/p03/run_within.py

For each bench family on FULL splits: every item is run under two matched-K
arms with the same N02 scorer -- R1 (gold-plus-distractors, hit=1) and R0
(gold-absent matched-K random options, hit=0) -- over 5 seeds. Per-item
difficulty proxies come from the R1 trials only (ceiling = mean R1 accuracy,
conf = mean max-softmax, pgold = mean gold-softmax). Then, per family:

  (a) trial-level partial correlation r(hit, correct | conf);
  (b) logistic LR test difficulty-only vs difficulty+hit (with an explicit
      complete-separation check -- the tautology mechanism);
  (c) stratified B-minus-C gaps by conf tercile (deciles when n>=500);
  (d) R1-only difficulty association (tautology-free: conf vs ceiling).

Writes results/p03/within_metrics.json + within_table.csv/md.
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "src")
sys.path.insert(0, "experiments/n02")
sys.path.insert(0, "experiments/p03")

from bench.metrics import normalize_answer  # noqa: E402
from closed_set import (  # noqa: E402
    decide,
    make_backbone,
    random_option_set,
    realistic_option_set,
)
from stats import (  # noqa: E402
    check_separation,
    lr_test,
    partial_corr,
    pearson,
    stratify_gaps,
)

SEEDS = [0, 1, 2, 3, 4]
FULL = Path("results/p03/full")
OUT = Path("results/p03")


def load_full(family: str) -> list:
    rows = []
    with open(FULL / f"{family}.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def main() -> int:
    t0 = time.time()
    fams = sorted(p.stem for p in FULL.glob("*.jsonl") if p.stem != "build_report")
    if not fams:
        print("no full splits present; run build_full.py first")
        return 2
    backbones = {s: make_backbone(s) for s in SEEDS}
    per_family = {}
    for fam in fams:
        rows = load_full(fam)
        n = len(rows)
        pool = [r["gold_answer"] for r in rows]
        k_counts = {}
        for r in rows:
            kk = len(r["gold_option_set"])
            k_counts[kk] = k_counts.get(kk, 0) + 1
        ks = sorted(k_counts)
        k_mode = max(ks, key=lambda kk: k_counts[kk])
        mean_chance = float(sum(1.0 / len(r["gold_option_set"]) for r in rows) / n)

        ceil = np.zeros(n)
        conf = np.zeros(n)
        pgold = np.zeros(n)
        acc0 = np.zeros(n)
        y_list, h_list, d_list = [], [], []
        for i, row in enumerate(rows):
            gold = row["gold_answer"]
            ki = len(row["gold_option_set"])
            opts1 = realistic_option_set(row["gold_option_set"])
            opts0 = random_option_set(gold, pool, ki, seed=1000 + i)
            assert len(opts1) == ki and len(opts0) == ki
            gidx = next(j for j, o in enumerate(opts1)
                        if normalize_answer(o) == normalize_answer(gold))
            c1, mx, pg = [], [], []
            c0 = []
            for s in SEEDS:
                o1 = decide(backbones[s], row["input"], opts1, seed=s)
                hit1 = normalize_answer(o1["pred_option"]) == normalize_answer(gold)
                c1.append(float(hit1))
                probs = np.asarray(o1["probs"][:-1], dtype=np.float64)
                mx.append(float(probs.max()))
                pg.append(float(probs[gidx] / probs.sum()))
                o0 = decide(backbones[s], row["input"], opts0, seed=s)
                hit0 = normalize_answer(o0["pred_option"]) == normalize_answer(gold)
                c0.append(float(hit0))
                y_list += [float(hit1), float(hit0)]
                h_list += [1.0, 0.0]
            ceil[i] = float(np.mean(c1))
            conf[i] = float(np.mean(mx))
            pgold[i] = float(np.mean(pg))
            acc0[i] = float(np.mean(c0))
        d_list = np.repeat(conf, 2 * len(SEEDS))
        y = np.asarray(y_list)
        h = np.asarray(h_list)
        d = np.asarray(d_list, dtype=np.float64)

        assert float(y[h == 0].max()) == 0.0, f"{fam}: R0 arm scored >0?!"

        pc = partial_corr(y, h, d)
        sep = check_separation(y, h)
        X_red = np.column_stack([np.ones_like(d), d])
        X_full = np.column_stack([np.ones_like(d), d, h])
        lr = lr_test(y, X_red, X_full)
        lr["complete_separation"] = sep["h0_implies_y0"]
        tert = stratify_gaps(conf, ceil, acc0, 3, "conf-tercile")
        dec = stratify_gaps(conf, ceil, acc0, 10, "conf-decile") if n >= 500 else None
        r1diff = pearson(conf, ceil)
        r1diff_pg = pearson(pgold, ceil)
        per_family[fam] = {
            "n_items": n, "K_counts": {str(kk): vv for kk, vv in k_counts.items()},
            "K_mode": k_mode, "mean_chance": mean_chance, "seeds": SEEDS,
            "n_trials": int(len(y)),
            "R0_identically_zero": True,
            "mean_R1_acc": float(np.mean(ceil)),
            "mean_R0_acc": float(np.mean(acc0)),
            "partial_r_hit_correct_given_conf": pc,
            "separation": sep,
            "lr_difficulty_vs_difficulty_plus_hit": lr,
            "strata_tercile": tert,
            "strata_decile": dec,
            "R1_only_conf_vs_ceiling_r": r1diff,
            "R1_only_pgold_vs_ceiling_r": r1diff_pg,
            "conf_quantiles": {
                "min": float(conf.min()), "q25": float(np.quantile(conf, 0.25)),
                "median": float(np.median(conf)), "q75": float(np.quantile(conf, 0.75)),
                "max": float(conf.max()),
            },
        }
        print(f"{fam}: n={n} Ks={k_counts} R1={np.mean(ceil):.3f} R0={np.mean(acc0):.3f} "
              f"partial_r={pc['r']:.3f} LR_D={lr['D']:.1f} sep={sep['h0_implies_y0']} "
              f"R1conf_r={r1diff:.3f}", flush=True)

    metrics = {"families": per_family, "cpu_wall_seconds": time.time() - t0,
               "method": "same scorer+seeds as N02; per-item R1/R0 arms, difficulty from R1 trials only"}
    (OUT / "within_metrics.json").write_text(json.dumps(metrics, indent=2))
    with open(OUT / "within_table.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["family", "n", "K_mode", "R1_acc", "R0_acc", "partial_r",
                    "LR_D", "LR_p", "separation", "R1_conf_r", "tercile_gaps"])
        for fam, m in per_family.items():
            gaps = ";".join(f"{b['n']}:{b['gap']:.3f}" for b in m["strata_tercile"]["bins"])
            w.writerow([fam, m["n_items"], m["K_mode"], f"{m['mean_R1_acc']:.3f}",
                        f"{m['mean_R0_acc']:.3f}", f"{m['partial_r_hit_correct_given_conf']['r']:.3f}",
                        f"{m['lr_difficulty_vs_difficulty_plus_hit']['D']:.1f}",
                        f"{m['lr_difficulty_vs_difficulty_plus_hit']['p_chi2']:.3g}",
                        m["lr_difficulty_vs_difficulty_plus_hit"]["complete_separation"],
                        f"{m['R1_only_conf_vs_ceiling_r']:.3f}", gaps])
    lines = ["| family | n | K | R1 acc | R0 acc | partial r(hit,correct|conf) | LR D (df=1) | separation | R1-only conf~ceiling r | tercile gaps |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for fam, m in per_family.items():
        lr = m["lr_difficulty_vs_difficulty_plus_hit"]
        gaps = "; ".join(f"n={b['n']}:+{b['gap']:.3f}" for b in m["strata_tercile"]["bins"])
        lines.append(f"| {fam} | {m['n_items']} | {m['K_mode']} | {m['mean_R1_acc']:.3f} | "
                     f"{m['mean_R0_acc']:.3f} | {m['partial_r_hit_correct_given_conf']['r']:.3f} | "
                     f"{lr['D']:.1f} (p={lr['p_chi2']:.2g}) | {lr['complete_separation']} | "
                     f"{m['R1_only_conf_vs_ceiling_r']:.3f} | {gaps} |")
    (OUT / "within_table.md").write_text("\n".join(lines) + "\n")
    print(f"wrote results/p03/within_* wall={time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
