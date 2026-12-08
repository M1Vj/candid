"""P02 match-cost + inventory experiment (owned by this lane).

Usage (repo root): PYTHONPATH=src python -m experiments.p02.run
Writes results/p02/{metrics.json,table.csv,table.md}. CPU only, no downloads.

Two coupled fixes for the critic's objections:

A. Match-cost ablation. For each fixture row we build synthetic predicted
   slots with KNOWN provenance (verbatim / case-variant / near-miss /
   distractor, seeded), embed them with the n02 TinyBackbone scorer, build
   (K x T) cost matrices under three match costs (exact string, embedding
   cosine, IDF-weighted token overlap; cls term uniform so the match term is
   isolated), solve with three solvers (exact/scipy, greedy, fixed-diagonal
   control), and score whether each derived slot recovers its source target.
   Primary read: per-cost alignment accuracy with the EXACT solver (does the
   cost carry the signal?), and per-solver cost ratio (does the assignment do
   work vs the fixed-diagonal control?).

B. Calibration reference class. With the same n02 scorer and the same
   seeds/revisions, fit TemperatureScaler on a held-out 4-row half and report
   binary-confidence ECE/Brier (+ multiclass where defined) over (i) a FIXED
   held-out inventory (union of the family's fixture option sets, same C for
   every row) and (ii) each input's SELF-GENERATED top-K set (retrieval-ranked
   from the same inventory; misses count as confident errors). States which
   reference class the calibration claim refers to.

Seeds/revisions: seeds [0..4] (superset of n01's seed 0, same backbone family
as n02); dataset revisions pinned to experiments/n01 FAMILY_SPECS (the n01
code pins; n01's own metrics_eval.json records arc_challenge as
UNPINNED_FALLBACK -- reproduced verbatim in metrics.json).
"""

from __future__ import annotations

import csv
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, "experiments/n02")

import numpy as np
import torch
import torch.nn.functional as F

from bench.loaders import FAMILIES, load_all
from bench.metrics import normalize_answer
from candid.backbone import TemperatureScaler
from candid import metrics as M
from candid.losses import (
    assign_targets_to_slots,
    assignment_total,
    build_match_cost,
    compute_idf,
    fixed_diagonal_assignment,
    greedy_assignment,
    idf_overlap,
)
from closed_set import make_backbone, score_options, softmax

SEEDS = [0, 1, 2, 3, 4]
OUT = Path("results/p02")
COSTS = ("exact", "cosine", "idf")
SOLVERS = ("exact", "greedy", "fixed")

# n01 code pins (experiments/n01/n01_job.py FAMILY_SPECS), same revisions.
REVISIONS = {
    "sst2": "8d51e7e4887a4caaa95b3fbebbf53c0490b58bbb",
    "arc_challenge": "210d026faf9955652af8916fad021475a3f00453",
    "hellaswag": "218ec52e09a7e7462a5400043bb9a69a41d06b76",
    "gsm8k": "740312add88f781978c0658806c59bc2815b9866",
    "cruxeval": "b96af0450242eb4da433032b90998f25588a5d0f",
    "humaneval": "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544",
}
REVISION_NOTES = (
    "n01 metrics_eval.json records arc_challenge as UNPINNED_FALLBACK; "
    "code pin 210d026f... reproduced above for provenance."
)


# ------------------------------------------------ synthetic generator slots


def _near_miss(text: str) -> str:
    toks = str(text).split()
    try:
        v = float(" ".join(text.split()).lower())
        if v.is_integer():
            return str(int(v) + 1)
        return repr(v + 1.0)
    except ValueError:
        pass
    if len(toks) > 1:
        return " ".join(toks[:-1])
    return str(text) + "?"


def synthetic_slots(gold_opts: list, pool: list, seed: int, row_idx: int):
    """Deterministic synthetic predicted slots with known source targets.

    Mode m = (seed*7 + row_idx*13 + i*5) % 4: 0 verbatim, 1 case/whitespace
    variant (normalized-equal), 2 near-miss (normalized-different but close),
    3 distractor from pool (no source target, src=-1).
    """
    slots, src, modes = [], [], []
    rng_pool = [c for c in pool]
    for i in range(len(gold_opts)):
        g = gold_opts[i % len(gold_opts)]
        m = (seed * 7 + row_idx * 13 + i * 5) % 4
        if m == 0:
            s, j = g, i % len(gold_opts)
        elif m == 1:
            s, j = "  " + " ".join(g.split()).upper() + " ", i % len(gold_opts)
        elif m == 2:
            s, j = _near_miss(g), i % len(gold_opts)
            if normalize_answer(s) == normalize_answer(g):
                s = str(g) + " ~"
        else:
            cand = None
            for c in rng_pool[(seed + row_idx + i) % max(len(rng_pool), 1):] + rng_pool:
                if normalize_answer(c) != normalize_answer(g):
                    cand = c
                    break
            s = cand if cand is not None else f"__p02_distractor_{seed}_{row_idx}_{i}__"
            j = -1
        slots.append(s)
        src.append(j)
        modes.append(m)
    # A generator emits an UNORDERED set: shuffle slot order with a seeded
    # permutation so the fixed-diagonal control cannot win by construction
    # (slot i no longer derives from target i). Provenance rides along.
    rng = random.Random(1000 * seed + row_idx)
    perm = list(range(len(slots)))
    rng.shuffle(perm)
    slots = [slots[i] for i in perm]
    src = [src[i] for i in perm]
    modes = [modes[i] for i in perm]
    return slots, src, modes


@torch.no_grad()
def _embed(backbone, texts: list) -> torch.Tensor:
    from closed_set import tokenize

    seqs = [tokenize(x) for x in texts]
    width = max(len(s) for s in seqs)
    ids = torch.tensor([s + [0] * (width - len(s)) for s in seqs], dtype=torch.long)
    backbone.eval()
    return backbone(ids).pooled


def cost_matrices(slots, targets, backbone, idf):
    """Build (K x T) match-cost matrices under the three ablated costs.

    Uniform slot log-probs isolate the match penalty: every cost equals
    -log(1/K) + penalty, so assignment differences are pure match-cost
    effects (stated in the outputs).
    """
    q = F.normalize(_embed(backbone, slots).float(), dim=-1)
    t = F.normalize(_embed(backbone, targets).float(), dim=-1)
    logp = torch.zeros(len(slots))
    return {
        "exact": build_match_cost("exact", logp, q, t, slots, targets),
        "cosine": build_match_cost("cosine", logp, q, t),
        "idf": build_match_cost("idf", logp, q, t, slots, targets, idf),
    }


def solve(cost: torch.Tensor, solver: str):
    n, m = cost.shape
    if solver == "exact":
        return assign_targets_to_slots(cost, solver="exact")
    if solver == "greedy":
        return assign_targets_to_slots(cost, solver="greedy")
    if solver == "fixed":
        return assign_targets_to_slots(cost, solver="fixed")
    raise ValueError(solver)


# ------------------------------------------------ calibration helpers


def main() -> int:
    t0 = time.time()
    data = load_all()
    pool = [row["gold_answer"] for rows in data.values() for row in rows]
    backbones = {s: make_backbone(s) for s in SEEDS}

    # ---------------- Part A: match-cost ablation ----------------
    # align[cost][solver] = list of per-derived-slot correct flags
    align = {c: {s: [] for s in SOLVERS} for c in COSTS}
    # excess[cost][solver] = assigned_total - optimal_total (absolute excess
    # cost; a ratio is unstable when the optimum is ~0, as cosine allows)
    excess = {c: {s: [] for s in ("greedy", "fixed")} for c in COSTS}
    # verbatim-recovery diagnostic per cost (exact solver, mode-0 slots only)
    verbatim = {c: [] for c in COSTS}
    n_derived = 0
    for fam, rows in data.items():
        idf = compute_idf([o for r in rows for o in r["gold_option_set"]])
        for ri, row in enumerate(rows):
            targets = list(row["gold_option_set"])
            for s in SEEDS:
                slots, src, modes = synthetic_slots(targets, pool, s, ri)
                mats = cost_matrices(slots, targets, backbones[s], idf)
                opt_totals = {}
                for c in COSTS:
                    opt = assign_targets_to_slots(mats[c], solver="exact")
                    opt_totals[c] = assignment_total(mats[c], opt)
                for c in COSTS:
                    for solv in SOLVERS:
                        a = solve(mats[c], solv)
                        # slot_for_target[j] = slot; invert to target_for_slot
                        t_for_s = [-1] * len(slots)
                        for j, i in enumerate(a):
                            t_for_s[i] = j
                        for i, j0 in enumerate(src):
                            if j0 == -1:
                                continue
                            align[c][solv].append(1 if t_for_s[i] == j0 else 0)
                            if modes[i] == 0:
                                verbatim[c].append(1 if t_for_s[i] == j0 else 0)
                        if solv != "exact":
                            tot = assignment_total(mats[c], a)
                            excess[c][solv].append(tot - opt_totals[c])
                n_derived += sum(1 for j in src if j != -1)

    # ---------------- Part B: calibration reference class ----------------
    cal = {}
    for fam, rows in data.items():
        inv = list(dict.fromkeys(o for r in rows for o in r["gold_option_set"]))
        K = len(rows[0]["gold_option_set"])
        fixed_conf, fixed_corr = [], []
        fixed_P, fixed_y = [], []
        gen_conf, gen_corr, gen_hits = [], [], []
        for s in SEEDS:
            bb = backbones[s]
            # fixed inventory: same C for every row
            logits_all = [score_options(bb, r["input"], inv) for r in rows]
            cal_idx, ev_idx = [0, 1, 2, 3], [4, 5, 6, 7]
            sc = TemperatureScaler()
            sc.fit(np.array([logits_all[i] for i in cal_idx]),
                   np.array([inv.index(rows[i]["gold_answer"]) for i in cal_idx]))
            for i in ev_idx:
                p = sc.calibrate(np.array([logits_all[i]]))[0]
                pred = int(np.argmax(p))
                gold = inv.index(rows[i]["gold_answer"])
                fixed_conf.append(float(p.max()))
                fixed_corr.append(1 if pred == gold else 0)
                fixed_P.append(p.tolist())
                fixed_y.append(gold)
            # self-generated: top-K retrieval-ranked from the same inventory.
            # Held-out discipline kept: only eval rows scored here, with T
            # from the fixed-inventory fit on the disjoint cal rows.
            for i in ev_idx:
                l = score_options(bb, rows[i]["input"], inv)
                order = np.argsort(-l, kind="stable")[:K]
                gen = [inv[k] for k in order]
                # temperature from the fixed fit (same scorer, held-out T)
                lp = np.array([score_options(bb, rows[i]["input"], gen)])
                # reuse T: calibrate with the fixed scaler
                p = sc.calibrate(lp)[0]
                pred_s = gen[int(np.argmax(p))]
                hit = pred_s is not None and normalize_answer(pred_s) == normalize_answer(rows[i]["gold_answer"])
                gen_conf.append(float(p.max()))
                gen_corr.append(1 if hit else 0)
                gen_hits.append(1 if any(
                    normalize_answer(g) == normalize_answer(rows[i]["gold_answer"]) for g in gen) else 0)
        nC = len(inv)
        # Binary view: class 1 = "the top pick is correct", confidence = max
        # prob. Columns are [P(incorrect), P(correct)] so argmax==label means
        # a correct decision (earlier draft had the columns flipped).
        fxc, fxc_corr = np.array(fixed_conf), np.array(fixed_corr)
        gnc, gnc_corr = np.array(gen_conf), np.array(gen_corr)
        fixed_bin = {"ece": M.ece(np.stack([1 - fxc, fxc], 1), fxc_corr, n_bins=10),
                     "brier": float(np.mean((fxc - fxc_corr) ** 2))}
        gen_bin = {"ece": M.ece(np.stack([1 - gnc, gnc], 1), gnc_corr, n_bins=10),
                   "brier": float(np.mean((gnc - gnc_corr) ** 2))}
        cal[fam] = {
            "inventory_size": nC, "K": K, "n_eval": len(fixed_corr),
            "fixed": {**fixed_bin,
                      "multiclass_ece": M.ece(np.array(fixed_P), np.array(fixed_y), n_bins=10),
                      "multiclass_brier": M.brier_score(np.array(fixed_P), np.array(fixed_y))},
            "self_generated": {**gen_bin, "recall": float(np.mean(gen_hits)),
                               "n_eval": len(gen_corr)},
        }

    align_table = {}
    for c in COSTS:
        align_table[c] = {}
        for solv in SOLVERS:
            v = align[c][solv]
            align_table[c][solv] = {
                "acc": float(np.mean(v)) if v else 0.0, "n": len(v)}
        for solv in ("greedy", "fixed"):
            v = excess[c][solv]
            align_table[c][solv]["cost_excess_vs_opt"] = float(np.mean(v)) if v else 0.0

    metrics = {
        "seeds": SEEDS,
        "revisions": REVISIONS,
        "revision_notes": REVISION_NOTES,
        "families": {f: {"n_rows": len(r), "K": len(r[0]["gold_option_set"])} for f, r in data.items()},
        "n_derived_slots": n_derived,
        "partA_alignment": align_table,
        "partA_verbatim_recovery_exact_solver": {
            c: {"acc": float(np.mean(verbatim[c])) if verbatim[c] else 0.0, "n": len(verbatim[c])}
            for c in COSTS},
        "partB_calibration": cal,
        "claim_reference": ("calibration numbers are reported over BOTH a FIXED held-out "
                            "inventory (same C every row; classic post-hoc calibration) and "
                            "each input's SELF-GENERATED top-K set (misses count as errors). "
                            "The CANDID calibration claim refers to the SELF-GENERATED "
                            "reference class; the FIXED numbers are the control."),
        "cpu_wall_seconds": time.time() - t0,
        "cpu_note": "local Mac CPU only; no Colab units spent.",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))

    with open(OUT / "table.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cost", "solver", "align_acc", "n", "cost_excess_vs_opt"])
        for c in COSTS:
            for solv in SOLVERS:
                d = align_table[c][solv]
                w.writerow([c, solv, f"{d['acc']:.3f}", d["n"],
                            f"{d.get('cost_excess_vs_opt', 0.0):.3f}"])
        for fam, d in cal.items():
            w.writerow([f"cal:{fam}", "fixed", f"ECE={d['fixed']['ece']:.3f}", d["n_eval"], ""])
            w.writerow([f"cal:{fam}", "selfgen", f"ECE={d['self_generated']['ece']:.3f}",
                        d["self_generated"]["n_eval"], ""])

    lines = ["| cost | solver | align acc (exact target recovery) | n | excess cost vs opt |",
             "|---|---|---|---|---|"]
    for c in COSTS:
        for solv in SOLVERS:
            d = align_table[c][solv]
            lines.append(f"| {c} | {solv} | {d['acc']:.3f} | {d['n']} | "
                         f"{d.get('cost_excess_vs_opt', 0.0):.3f} |")
    lines += ["", "| family | fixed ECE/Brier (C=inv) | selfgen ECE/Brier (K) | selfgen recall |",
              "|---|---|---|---|"]
    for fam, d in cal.items():
        lines.append(f"| {fam} | {d['fixed']['ece']:.3f}/{d['fixed']['brier']:.3f} "
                     f"(multi {d['fixed']['multiclass_ece']:.3f}/{d['fixed']['multiclass_brier']:.3f}) "
                     f"| {d['self_generated']['ece']:.3f}/{d['self_generated']['brier']:.3f} "
                     f"| {d['self_generated']['recall']:.3f} |")
    (OUT / "table.md").write_text("\n".join(lines) + "\n")

    print(f"derived_slots={n_derived} wall={metrics['cpu_wall_seconds']:.1f}s")
    for c in COSTS:
        for solv in SOLVERS:
            d = align_table[c][solv]
            print(f"{c:<7}{solv:<7}acc={d['acc']:.3f} n={d['n']} "
                  f"excess={d.get('cost_excess_vs_opt', 0.0):.3f}")
    for fam, d in cal.items():
        print(f"{fam:<14}fixed ECE={d['fixed']['ece']:.3f} Brier={d['fixed']['brier']:.3f} "
              f"| selfgen ECE={d['self_generated']['ece']:.3f} "
              f"Brier={d['self_generated']['brier']:.3f} recall={d['self_generated']['recall']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
