"""P01 analysis (local CPU): merge regime metrics into comparison tables.

Usage: python3 experiments/p01/analyze.py results/p01/metrics_eval.json
       results/p01/metrics_sim.json results/p01
Writes: table.csv, table.md, summary.json under the outdir.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ARMS = ("one_pass", "two_pass", "gold_given")
KS = ("1", "2", "4", "8", "16")
FAMILY_ORDER = ("sst2", "arc_challenge", "hellaswag", "gsm8k", "cruxeval", "humaneval")


def main() -> int:
    eval_path, sim_path, outdir = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    metrics = {}
    for p in (eval_path, sim_path):
        m = json.loads(Path(p).read_text())
        for fam, fam_out in m["per_family"].items():
            metrics[fam] = fam_out
    missing = [f for f in FAMILY_ORDER if f not in metrics]
    assert not missing, f"missing families: {missing}"
    outdir.mkdir(parents=True, exist_ok=True)

    with open(outdir / "table.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["family", "arm", "K", "n", "recall", "accuracy",
                    "cond_acc_given_recall", "ece", "brier", "abstention_rate",
                    "n_hits"])
        for fam in FAMILY_ORDER:
            for arm in ARMS:
                for k in KS:
                    c = metrics[fam]["arms"][arm]["at_k"][k]
                    w.writerow([fam, arm, k, c["n"], f"{c['recall']:.4f}",
                                f"{c['accuracy']:.4f}",
                                ("" if c["cond_acc_given_recall"] is None
                                 else f"{c['cond_acc_given_recall']:.4f}"),
                                f"{c['ece']:.4f}", f"{c['brier']:.4f}",
                                f"{c['abstention_rate']:.4f}", c["n_hits"]])

    # one line per (family, arm); cells are recall/accuracy at each K
    lines = ["| family | arm | K=1 | K=2 | K=4 | K=8 | K=16 | ECE@16 | Brier@16 | abst@16 |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for fam in FAMILY_ORDER:
        for arm in ARMS:
            cells = []
            for k in KS:
                c = metrics[fam]["arms"][arm]["at_k"][k]
                cells.append(f"{c['recall']:.2f}/{c['accuracy']:.2f}")
            c16 = metrics[fam]["arms"][arm]["at_k"]["16"]
            lines.append(f"| {fam} | {arm} | " + " | ".join(cells) +
                         f" | {c16['ece']:.3f} | {c16['brier']:.3f} | "
                         f"{c16['abstention_rate']:.2f} |")
    (outdir / "table.md").write_text("\n".join(lines) + "\n")

    summary = {"families": {}, "mean_over_families_at_16": {}}
    for arm in ARMS:
        agg = {"recall": 0.0, "accuracy": 0.0, "ece": 0.0, "brier": 0.0,
               "abstention_rate": 0.0}
        for fam in FAMILY_ORDER:
            c = metrics[fam]["arms"][arm]["at_k"]["16"]
            summary["families"].setdefault(fam, {})[arm] = {
                k2: c[k2] for k2 in ("recall", "accuracy",
                                     "cond_acc_given_recall", "ece", "brier",
                                     "abstention_rate", "n_hits", "n")}
            for k2 in agg:
                agg[k2] += c[k2]
        summary["mean_over_families_at_16"][arm] = {
            k2: v / len(FAMILY_ORDER) for k2, v in agg.items()}
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["mean_over_families_at_16"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
