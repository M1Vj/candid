"""N03 analysis (local, stdlib only; owned paths experiments/n03 + results/n03).

Reads results/n03/metrics_{eval,sim}_{control,diverse,openbank}.json and writes
results/n03/summary.json + results/n03/summary.md: per-variant verdicts on
whether recall moved and whether accuracy followed, gold-given ceilings, and
the leakage audit. No training, no downloads.
"""
import json

KS = ["1", "2", "4", "8", "16"]
FAMS = ["sst2", "arc_challenge", "hellaswag", "gsm8k", "cruxeval", "humaneval"]
VARIANTS = ["control", "diverse", "openbank"]
REGIME = {"sst2": "eval", "arc_challenge": "eval", "hellaswag": "eval",
          "gsm8k": "sim", "cruxeval": "sim", "humaneval": "sim"}


def load():
    data = {}
    for fam in FAMS:
        data[fam] = {}
        for v in VARIANTS:
            fn = f"results/n03/metrics_{REGIME[fam]}_{v}.json"
            with open(fn, encoding="utf-8") as f:
                d = json.load(f)
            data[fam][v] = d["per_family"][fam]
    walls = {}
    for reg in ("eval", "sim"):
        for v in VARIANTS:
            with open(f"results/n03/metrics_{reg}_{v}.json", encoding="utf-8") as f:
                d = json.load(f)
            walls[f"{reg}_{v}"] = d["wall_seconds"]
    return data, walls


def main():
    data, walls = load()
    table = []
    for fam in FAMS:
        row = {"family": fam}
        for v in VARIANTS:
            fd = data[fam][v]
            row[v] = {
                "unique": fd["mean_unique_options"],
                "recall": {k: fd["at_k"][k]["recall"] for k in KS},
                "accuracy": fd["at_k"]["16"]["accuracy"],
                "cond_acc_given_recall": fd["at_k"]["16"]["cond_acc_given_recall"],
                "gold_given_ceiling": fd["gold_given_ceiling"],
                "leak_overlap_frac": fd["leak_gold_in_table_frac"],
                "abstention_rate": fd["abstention_rate"],
                "table_exhausted_rows": fd["table_repeat_fallbacks"],
            }
        table.append(row)

    verdicts = {
        "diverse": (
            "Slot collapse is removed (mean unique 16.0 on all six families vs "
            "1.18-2.68 for control) and sst2 recall@16 rises 0.665->1.0, but "
            "accuracy does NOT follow (sst2 0.59->0.57; gsm8k flat at 0.005; "
            "0.0 on arc/hellaswag/cruxeval/humaneval). Diversity without "
            "gold-alignment buys coverage, not correctness."
        ),
        "openbank": (
            "Honest failure: input->learned-prototype->phrase retrieval is "
            "diverse (unique ~16.0) but recall is ~0 on all families "
            "(cruxeval R@16=0.035 with conditional accuracy 0.0). Without the "
            "set-loss slot->target alignment, the learned bank does not find "
            "golds. Reported plainly as not working."
        ),
        "control": (
            "Bit-identical replication of n01 (loss, recall, accuracy, unique "
            "all match): the comparison baseline is valid."
        ),
    }
    summary = {
        "variants": VARIANTS, "families": FAMS, "K": [1, 2, 4, 8, 16],
        "per_family": table, "verdicts": verdicts,
        "colab_job_wall_seconds": walls,
        "note": ("accuracy = open-table top-1 == gold; identical definition in "
                 "all variants. gold_given_ceiling = frozen-encoder cosine over "
                 "the supplied gold option set (recomputed per job). leak_audit "
                 "= fraction of eval golds (normalized) already present in the "
                 "train-only phrase inventory: overlap, not a leak of eval rows "
                 "into training; inventory construction uses train rows only."),
    }
    with open("results/n03/summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    lines = ["| family | variant | unique | R@1 | R@2 | R@4 | R@8 | R@16 | acc | cond-acc | ceiling |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for row in table:
        for v in VARIANTS:
            c = row[v]
            cond = "null" if c["cond_acc_given_recall"] is None else f"{c['cond_acc_given_recall']:.3f}"
            lines.append(
                f"| {row['family']} | {v} | {c['unique']:.2f} | "
                + " | ".join(f"{c['recall'][k]:.3f}" for k in KS)
                + f" | {c['accuracy']:.3f} | {cond} | {c['gold_given_ceiling']:.3f} |")
    with open("results/n03/summary.md", "w", encoding="utf-8") as f:
        f.write("# N03 summary: open-vocabulary option retrieval\n\n")
        f.write("\n".join(lines) + "\n\n")
        for v in VARIANTS:
            f.write(f"## {v}: {verdicts[v]}\n\n")
    print("\n".join(lines))
    print("wrote results/n03/summary.json + summary.md")


if __name__ == "__main__":
    main()
