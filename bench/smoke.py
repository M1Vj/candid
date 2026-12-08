"""Smoke run: per-family row counts + R@K sanity. Run: python -m bench.smoke (repo root).

For each family it loads the dev fixtures and reports R@K at k=1 and k=4
with the gold option set itself as the predicted set (oracle; expect 1.0
whenever the set covers the gold within k) and with the gold held out
(ablation; expect 0.0 for native-option families). Any deviation from the
expected pattern fails loudly (exit 1).
"""

from __future__ import annotations

import sys

from bench.loaders import FAMILIES, load_all
from bench.metrics import normalize_answer, option_set_recall_at_k


def main() -> int:
    data = load_all()
    total = 0
    failed = False
    print(f"{'family':<14}{'type':<12}{'rows':<6}{'R@1':<7}{'R@4':<7}notes")
    for name in FAMILIES:
        rows = data[name]
        total += len(rows)
        golds = [row["gold_answer"] for row in rows]
        option_sets = [row["gold_option_set"] for row in rows]
        r1 = option_set_recall_at_k(golds, option_sets, k=1)
        r4 = option_set_recall_at_k(golds, option_sets, k=4)
        # Oracle check: with gold placed first, R@1 must be 1.0 by construction.
        oracle = [[row["gold_answer"]] for row in rows]
        r_oracle = option_set_recall_at_k(golds, oracle, k=1)
        # Ablation check: gold held out of every set must give 0.0.
        held_out = [
            [o for o in row["gold_option_set"] if normalize_answer(o) != normalize_answer(row["gold_answer"])]
            or ["__none__"]
            for row in rows
        ]
        r_held = option_set_recall_at_k(golds, held_out, k=99)
        ok = r_oracle == 1.0 and r_held == 0.0
        failed |= not ok
        print(
            f"{name:<14}{FAMILIES[name]['task_type']:<12}{len(rows):<6}"
            f"{r1:<7.3f}{r4:<7.3f}oracle_R@1={r_oracle:.1f} heldout_R@99={r_held:.1f} "
            f"{'OK' if ok else 'FAIL'}"
        )
    print(f"total rows: {total}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
