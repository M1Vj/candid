"""One-off provenance script: raw HF rows -> bench/fixtures/*.jsonl.

Input: the six ``M01-raw/*.json`` files, each a verbatim
``datasets-server.huggingface.co/rows`` response (HTTP 200, fetched
2026-10-05 through the proxy-bypass ``nx`` wrapper; exact endpoints and
row counts in SOURCES.md). Re-running requires those files; loading the
fixtures afterwards needs nothing but this repo.

Sampling: first 8 rows of each response (row_idx 0-7), in source order.
Gold answers are verbatim. Only the *distractor* options for open-answer
families are constructed, by the documented rules below — no gold label is
ever invented.

Distractor rules (also recorded in SOURCES.md):
- gsm8k (integer golds): [gold, gold+1, gold-1 (if >= 0), gold*2, gold+10],
  deduplicated, gold first. Pure arithmetic of the verbatim gold.
- cruxeval: retrieved negatives — the gold outputs of the next 3 fixture
  rows (cyclic), i.e. only real source labels are used as distractors.
- humaneval: retrieved negatives — canonical solutions of 3 sibling fixture
  tasks (cyclic), i.e. only real source labels are used as distractors.
- sst2: the real ClassLabel inventory ["negative", "positive"] (order as in
  the source features block).
- arc_challenge / hellaswag: the source's own option lists, gold included.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path

RAW_DIR = Path(
    os.environ.get("CANDID_RAW_DIR", str(Path(tempfile.gettempdir()) / "candid" / "M01-raw"))
)
OUT_DIR = Path(__file__).parent / "fixtures"
N_ROWS = 8


def raw_rows(name: str):
    payload = json.loads((RAW_DIR / f"{name}.json").read_text(encoding="utf-8"))
    return payload["rows"][:N_ROWS]


def write(name: str, rows: list) -> None:
    assert len(rows) == N_ROWS, f"{name}: got {len(rows)} rows, want {N_ROWS}"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{name}.jsonl"
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {path} ({len(rows)} rows)")


def build_sst2() -> None:
    names = ["negative", "positive"]  # ClassLabel names, source features block
    rows = [
        {
            "family": "sst2",
            "task_type": "evaluation",
            "input": r["row"]["sentence"],
            "gold_answer": names[r["row"]["label"]],
            "gold_option_set": list(names),
            "source_id": f"sst2-val-{r['row']['idx']}",
            "source_split": "validation",
        }
        for r in raw_rows("sst2")
    ]
    write("sst2", rows)


def build_arc() -> None:
    rows = []
    for r in raw_rows("arc"):
        row = r["row"]
        texts = row["choices"]["text"]
        labels = row["choices"]["label"]
        gold_text = texts[labels.index(row["answerKey"])]
        rows.append(
            {
                "family": "arc_challenge",
                "task_type": "evaluation",
                "input": row["question"],
                "gold_answer": gold_text,
                "gold_option_set": list(texts),
                "source_id": row["id"],
                "source_split": "test",
            }
        )
    write("arc_challenge", rows)


def build_hellaswag() -> None:
    rows = [
        {
            "family": "hellaswag",
            "task_type": "evaluation",
            "input": r["row"]["ctx"],
            "gold_answer": r["row"]["endings"][int(r["row"]["label"])],
            "gold_option_set": list(r["row"]["endings"]),
            "source_id": f"hellaswag-val-{r['row']['ind']}",
            "source_split": "validation",
        }
        for r in raw_rows("hellaswag")
    ]
    write("hellaswag", rows)


def gsm8k_gold(answer: str) -> str:
    match = re.search(r"####\s*(.+)", answer)
    assert match, f"no #### gold in {answer!r}"
    return match.group(1).strip()


def gsm8k_options(gold: str) -> list:
    value = int(gold)  # all 8 sampled golds are integers (verified at build)
    candidates = [value, value + 1, value - 1, value * 2, value + 10]
    options = [str(candidates[0])]
    for candidate in candidates[1:]:
        if candidate >= 0 and str(candidate) not in options:
            options.append(str(candidate))
    return options


def build_gsm8k() -> None:
    rows = [
        {
            "family": "gsm8k",
            "task_type": "simulation",
            "input": r["row"]["question"],
            "gold_answer": (gold := gsm8k_gold(r["row"]["answer"])),
            "gold_option_set": gsm8k_options(gold),
            "source_id": f"gsm8k-socratic-test-{r['row_idx']}",
            "source_split": "test",
        }
        for r in raw_rows("gsm8k")
    ]
    write("gsm8k", rows)


def with_retrieved_negatives(family: str, golds: list, width: int = 3) -> list:
    assert len(golds) > width
    option_sets = []
    for i, gold in enumerate(golds):
        options = [gold]
        for j in range(1, width + 1):
            candidate = golds[(i + j) % len(golds)]
            if candidate not in options:
                options.append(candidate)
        option_sets.append(options)
    return option_sets


def build_cruxeval() -> None:
    raw = raw_rows("cruxeval")
    golds = [r["row"]["output"] for r in raw]
    option_sets = with_retrieved_negatives("cruxeval", golds)
    rows = [
        {
            "family": "cruxeval",
            "task_type": "simulation",
            "input": f"{r['row']['code']}\n# call: f({r['row']['input']})",
            "gold_answer": r["row"]["output"],
            "gold_option_set": option_sets[i],
            "source_id": r["row"]["id"],
            "source_split": "test",
        }
        for i, r in enumerate(raw)
    ]
    write("cruxeval", rows)


def build_humaneval() -> None:
    raw = raw_rows("humaneval")
    golds = [r["row"]["canonical_solution"] for r in raw]
    option_sets = with_retrieved_negatives("humaneval", golds)
    rows = [
        {
            "family": "humaneval",
            "task_type": "simulation",
            "input": r["row"]["prompt"],
            "gold_answer": r["row"]["canonical_solution"],
            "gold_option_set": option_sets[i],
            "source_id": r["row"]["task_id"],
            "source_split": "test",
        }
        for i, r in enumerate(raw)
    ]
    write("humaneval", rows)


if __name__ == "__main__":
    build_sst2()
    build_arc()
    build_hellaswag()
    build_gsm8k()
    build_cruxeval()
    build_humaneval()
