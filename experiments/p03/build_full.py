"""P03 build_full: raw full payloads -> full-split bench rows (owned by this lane).

Usage (repo root): python3 experiments/p03/build_full.py

Mirrors bench/build_fixtures.py row-for-row (same input templates, same
distractor rules) but over the FULL raw splits in results/p03/raw_full/.
Two deliberate, documented differences vs the 8-row dev fixtures:

1. cruxeval/humaneval retrieved negatives cycle over the FULL gold pool
   (800 / 164 rows) instead of 8 fixture rows.
2. gsm8k arithmetic options are float-tolerant: dev fixtures assumed
   integer golds (``int(gold)``); the full test split may contain
   decimals/commas, so parsing strips commas/currency and formats back
   without loss. Rows whose gold has no ``####`` marker or no parseable
   number are DROPPED and counted (never invented).

Output: results/p03/full/<bench-family>.jsonl (schema identical to
bench/fixtures/*.jsonl) + results/p03/full/build_report.json.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, "bench")
import build_fixtures as bf
sys.path.insert(0, ".")

RAW = Path("results/p03/raw_full")
OUT = Path("results/p03/full")

# raw-file key -> bench family name
NAMES = {
    "sst2": "sst2",
    "arc": "arc_challenge",
    "hellaswag": "hellaswag",
    "gsm8k": "gsm8k",
    "cruxeval": "cruxeval",
    "humaneval": "humaneval",
}

TASK_TYPE = {
    "sst2": "evaluation", "arc_challenge": "evaluation",
    "hellaswag": "evaluation", "gsm8k": "simulation",
    "cruxeval": "simulation", "humaneval": "simulation",
}


def full_raw(name: str) -> list:
    payload = json.loads((RAW / f"{name}.json").read_text(encoding="utf-8"))
    return payload["rows"]


def fmt_num(value: float) -> str:
    if float(value).is_integer():
        return str(int(value))
    return repr(float(value))


def parse_gsm8k_number(text: str) -> float | None:
    cleaned = text.strip().replace(",", "").replace("$", "")
    try:
        return float(cleaned)
    except ValueError:
        return None


def gsm8k_options_full(gold: str) -> tuple[list | None, bool]:
    """Documented arithmetic rule, float-tolerant. Returns (options, comma_style).

    Boundary (found 2026-10-05 on the full split): some golds carry
    thousands separators ("2,125") while bench.metrics.normalize_answer
    does NOT strip commas, so "2,125" != "2125" in normalized space (the
    dev fixture's first 8 rows had no comma golds, hiding this). The gold
    stays verbatim; candidates are rendered in the SAME grouping style as
    the gold so the documented rule keeps exact normalized coverage.
    """
    value = parse_gsm8k_number(gold)
    if value is None:
        return None, False
    use_commas = "," in gold

    def fmt(v: float) -> str:
        s = fmt_num(v)
        if use_commas and "." not in s:
            s = f"{int(s):,}"
        return s

    candidates = [value, value + 1, value - 1, value * 2, value + 10]
    options = [fmt(candidates[0])]
    for candidate in candidates[1:]:
        if candidate >= 0 and fmt(candidate) not in options:
            options.append(fmt(candidate))
    return options, use_commas


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    report: dict = {"families": {}}
    available = [n for n in NAMES if (RAW / f"{n}.json").exists()]
    print(f"raw available: {available}", flush=True)

    # ---- sst2 (verbatim label inventory) ----
    if "sst2" in available:
        names = ["negative", "positive"]
        rows = [
            {"family": "sst2", "task_type": "evaluation",
             "input": r["row"]["sentence"],
             "gold_answer": names[r["row"]["label"]],
             "gold_option_set": list(names),
             "source_id": f"sst2-val-{r['row']['idx']}",
             "source_split": "validation"}
            for r in full_raw("sst2")
        ]
        (OUT / "sst2.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
        report["families"]["sst2"] = {"n": len(rows)}

    # ---- arc_challenge (verbatim source options) ----
    if "arc" in available:
        rows = []
        for r in full_raw("arc"):
            row = r["row"]
            texts = row["choices"]["text"]
            labels = row["choices"]["label"]
            gold_text = texts[labels.index(row["answerKey"])]
            rows.append({"family": "arc_challenge", "task_type": "evaluation",
                         "input": row["question"], "gold_answer": gold_text,
                         "gold_option_set": list(texts),
                         "source_id": row["id"], "source_split": "test"})
        (OUT / "arc_challenge.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
        report["families"]["arc_challenge"] = {"n": len(rows)}

    # ---- hellaswag (verbatim endings) ----
    if "hellaswag" in available:
        rows = [
            {"family": "hellaswag", "task_type": "evaluation",
             "input": r["row"]["ctx"],
             "gold_answer": r["row"]["endings"][int(r["row"]["label"])],
             "gold_option_set": list(r["row"]["endings"]),
             "source_id": f"hellaswag-val-{r['row']['ind']}",
             "source_split": "validation"}
            for r in full_raw("hellaswag")
        ]
        (OUT / "hellaswag.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
        report["families"]["hellaswag"] = {"n": len(rows)}

    # ---- gsm8k (arithmetic distractors, float-tolerant) ----
    if "gsm8k" in available:
        rows, dropped, non_integer, comma_style = [], 0, 0, 0
        for k, r in enumerate(full_raw("gsm8k")):
            try:
                gold = bf.gsm8k_gold(r["row"]["answer"])
            except (AssertionError, AttributeError):
                dropped += 1
                continue
            options, commas = gsm8k_options_full(gold)
            if not options:
                dropped += 1
                continue
            if parse_gsm8k_number(gold) is not None and not float(parse_gsm8k_number(gold)).is_integer():
                non_integer += 1
            comma_style += int(commas)
            rows.append({"family": "gsm8k", "task_type": "simulation",
                         "input": r["row"]["question"], "gold_answer": gold,
                         "gold_option_set": options,
                         "source_id": f"gsm8k-socratic-test-{r.get('row_idx', k)}",
                         "source_split": "test"})
        (OUT / "gsm8k.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
        report["families"]["gsm8k"] = {
            "n": len(rows), "dropped_unparseable": dropped,
            "non_integer_golds": non_integer,
            "comma_grouped_golds": comma_style,
            "note": "arithmetic rule [n,n+1,n-1,2n,n+10], gold first, deduped; "
                    "comma-grouped golds keep comma rendering (normalize_answer "
                    "does not strip commas)",
        }

    # ---- cruxeval (retrieved negatives over the FULL pool) ----
    if "cruxeval" in available:
        raw = full_raw("cruxeval")
        golds = [r["row"]["output"] for r in raw]
        option_sets = bf.with_retrieved_negatives("cruxeval", golds)
        rows = [
            {"family": "cruxeval", "task_type": "simulation",
             "input": f"{r['row']['code']}\n# call: f({r['row']['input']})",
             "gold_answer": r["row"]["output"],
             "gold_option_set": option_sets[i],
             "source_id": r["row"]["id"], "source_split": "test"}
            for i, r in enumerate(raw)
        ]
        (OUT / "cruxeval.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
        report["families"]["cruxeval"] = {
            "n": len(rows),
            "note": "retrieved negatives cycle over the full 800-row gold pool",
        }

    # ---- humaneval (retrieved negatives over the FULL pool) ----
    if "humaneval" in available:
        raw = full_raw("humaneval")
        golds = [r["row"]["canonical_solution"] for r in raw]
        option_sets = bf.with_retrieved_negatives("humaneval", golds)
        rows = [
            {"family": "humaneval", "task_type": "simulation",
             "input": r["row"]["prompt"],
             "gold_answer": r["row"]["canonical_solution"],
             "gold_option_set": option_sets[i],
             "source_id": r["row"]["task_id"], "source_split": "test"}
            for i, r in enumerate(raw)
        ]
        (OUT / "humaneval.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
        report["families"]["humaneval"] = {
            "n": len(rows),
            "note": "retrieved negatives cycle over the full 164-task gold pool",
        }

    # ---- validate: gold covered by option set (same invariant as loaders) ----
    from bench.metrics import normalize_answer
    for fam, info in report["families"].items():
        bad = 0
        for line in (OUT / f"{fam}.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            gold = normalize_answer(row["gold_answer"])
            if all(normalize_answer(o) != gold for o in row["gold_option_set"]):
                bad += 1
        info["gold_coverage_violations"] = bad
        assert bad == 0, f"{fam}: {bad} rows with gold outside option set"
        print(f"{fam}: n={info['n']} coverage_ok", flush=True)

    (OUT / "build_report.json").write_text(json.dumps(report, indent=2))
    print("wrote results/p03/full/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
