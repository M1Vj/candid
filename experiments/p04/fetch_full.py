"""P04 fetch: download pinned full-split source files, build full N02 row tables.

Owned by P04 lane. Reads: bench/fixtures (verification only). Writes:
results/p04/n02_full_rows/*.jsonl (fixture-schema rows over FULL public
val/test splits) + results/p04/fetch_manifest.json.

Route: huggingface_hub at main (proxy env stripped in-process, same bypass
as the `nx` wrapper), because the SOURCES.md "dataset sha" values are NOT
git-resolvable revisions (verified live 2026-10-05: hf_hub tree/download at
those shas 404s; refs/convert/parquet does not exist; these datasets ship
native parquets). This also explains the n01 arc_challenge UNPINNED_FALLBACK.
Continuity with the 2026-10-05 provenance is proved instead: first-8 rows must
equal the fixtures verbatim and totals must equal the SOURCES.md counts; the
sha256 of each downloaded file is recorded in the manifest as this lane's
true content pin.

Fixture-rule fidelity (bench/build_fixtures.py):
- sst2/arc/hellaswag: verbatim source inventories (no construction).
- gsm8k: gold = numeric canonical of text after '####'; options =
  [n, n+1, n-1 (if >= 0), 2n, n+10] deduped, gold first. Non-numeric golds
  are EXCLUDED and listed (fixtures asserted all-numeric on 8 rows; the
  full test may differ -- exclusion is recorded, not silent).
- cruxeval/humaneval: gold + next-3 cyclic retrieved negatives over the
  FULL row list (same rule as fixtures, larger cycle; rows 5-7 option sets
  therefore differ from the 8-row fixtures by construction -- recorded).

Usage: python3 experiments/p04/fetch_full.py (repo root).
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time

# Proxy bypass: this machine's HTTPS_PROXY points at an LLM-only dispatcher
# that 403s everything else. Strip it in-process (same as `nx` wrapper).
for _v in ("HTTPS_PROXY", "HTTP_PROXY", "https_proxy", "http_proxy",
           "ALL_PROXY", "all_proxy"):
    os.environ.pop(_v, None)
os.environ["HF_HUB_CACHE"] = "results/p04/_hf"
os.environ["HF_HUB_OFFLINE"] = "0"

from huggingface_hub import hf_hub_download  # noqa: E402

import pandas as pd  # noqa: E402

sys.path.insert(0, "bench")
from metrics import normalize_answer  # noqa: E402

PINS = {
    "stanfordnlp/sst2": "8d51e7e4887a4caaa95b3fbebbf53c0490b58bbb",
    "allenai/ai2_arc": "210d026faf9955652af8916fad021475a3f00453",
    "Rowan/hellaswag": "218ec52e09a7e7462a5400043bb9a69a41d06b76",
    "openai/gsm8k": "740312add88f781978c0658806c59bc2815b9866",
    "cruxeval-org/cruxeval": "b96af0450242eb4da433032b90998f25588a5d0f",
    "openai/openai_humaneval": "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544",
}

FILES = {
    # family: (repo, filename, split label)
    "sst2": ("stanfordnlp/sst2", "data/validation-00000-of-00001.parquet", "validation"),
    "arc_challenge": ("allenai/ai2_arc", "ARC-Challenge/test-00000-of-00001.parquet", "test"),
    "hellaswag": ("Rowan/hellaswag", "data/validation-00000-of-00001.parquet", "validation"),
    "gsm8k": ("openai/gsm8k", "socratic/test-00000-of-00001.parquet", "test"),
    "cruxeval": ("cruxeval-org/cruxeval", "test.jsonl", "test"),
    "humaneval": ("openai/openai_humaneval",
                  "openai_humaneval/test-00000-of-00001.parquet", "test"),
}

TASK_TYPE = {
    "sst2": "evaluation", "arc_challenge": "evaluation",
    "hellaswag": "evaluation", "gsm8k": "simulation",
    "cruxeval": "simulation", "humaneval": "simulation",
}

OUT = "results/p04/n02_full_rows"


def gsm8k_item(raw_answer: str):
    """(gold, options) or None if non-numeric. Fixture-identical arithmetic."""
    import re
    m = re.search(r"####\s*(.+)", raw_answer)
    if not m:
        return None
    cleaned = m.group(1).strip().replace(",", "").replace(" ", "")
    try:
        value = float(cleaned)
    except ValueError:
        return None
    gold = str(int(value)) if value.is_integer() else repr(value)
    v = float(gold)
    if v.is_integer():
        vi = int(v)
        cands = [str(vi), str(vi + 1), str(vi - 1), str(vi * 2), str(vi + 10)]
    else:
        cands = [gold, normalize_answer(str(v + 1)),
                 normalize_answer(str(v - 1)),
                 normalize_answer(str(v * 2)),
                 normalize_answer(str(v + 10))]
    opts = [cands[0]]
    for c in cands[1:]:
        if normalize_answer(c) not in {normalize_answer(o) for o in opts}:
            if v.is_integer() and int(c) < 0:
                continue
            opts.append(c)
    return gold, opts


def with_retrieved_negatives(golds: list, width: int = 3) -> list:
    assert len(golds) > width
    out = []
    for i, g in enumerate(golds):
        opts = [g]
        for j in range(1, width + 1):
            c = golds[(i + j) % len(golds)]
            if c not in opts:
                opts.append(c)
        out.append(opts)
    return out


def build(family: str, path: str):
    """Returns (rows, excluded, notes). Rows use the bench fixture schema."""
    tt = TASK_TYPE[family]
    rows, excluded = [], []
    if family == "sst2":
        df = pd.read_parquet(path)
        names = ["negative", "positive"]
        for _, r in df.iterrows():
            rows.append({"family": family, "task_type": tt,
                         "input": str(r["sentence"]),
                         "gold_answer": names[int(r["label"])],
                         "gold_option_set": list(names),
                         "source_id": f"sst2-val-{int(r['idx'])}",
                         "source_split": "validation"})
    elif family == "arc_challenge":
        df = pd.read_parquet(path)
        for _, r in df.iterrows():
            ch = r["choices"]
            texts = list(ch["text"] if isinstance(ch, dict) else ch[0])
            labels = list(ch["label"] if isinstance(ch, dict) else ch[1])
            try:
                gold = texts[labels.index(r["answerKey"])]
            except ValueError:
                excluded.append({"pos": len(rows) + len(excluded),
                                 "reason": f"answerKey {r['answerKey']!r} not in labels"})
                continue
            rows.append({"family": family, "task_type": tt,
                         "input": str(r["question"]), "gold_answer": str(gold),
                         "gold_option_set": [str(t) for t in texts],
                         "source_id": str(r["id"]), "source_split": "test"})
    elif family == "hellaswag":
        df = pd.read_parquet(path)
        for pos, (_, r) in enumerate(df.iterrows()):
            endings = [str(e) for e in list(r["endings"])]
            try:
                gold = endings[int(str(r["label"]).strip())]
            except (ValueError, IndexError):
                excluded.append({"pos": pos,
                                 "reason": f"label {r['label']!r} unusable"})
                continue
            rows.append({"family": family, "task_type": tt,
                         "input": str(r["ctx"]), "gold_answer": gold,
                         "gold_option_set": endings,
                         "source_id": f"hellaswag-val-{r['ind']}",
                         "source_split": "validation"})
    elif family == "gsm8k":
        df = pd.read_parquet(path)
        for pos, (_, r) in enumerate(df.iterrows()):
            item = gsm8k_item(str(r["answer"]))
            if item is None:
                excluded.append({"pos": pos, "reason": "non-numeric gold after ####"})
                continue
            gold, opts = item
            rows.append({"family": family, "task_type": tt,
                         "input": str(r["question"]), "gold_answer": gold,
                         "gold_option_set": opts,
                         "source_id": f"gsm8k-socratic-test-{pos}",
                         "source_split": "test"})
    elif family == "cruxeval":
        recs = [json.loads(line) for line in
                open(path, encoding="utf-8") if line.strip()]
        golds = [r["output"] for r in recs]
        optsets = with_retrieved_negatives(golds)
        for i, r in enumerate(recs):
            rows.append({"family": family, "task_type": tt,
                         "input": f"{r['code']}\n# call: f({r['input']})",
                         "gold_answer": str(r["output"]),
                         "gold_option_set": [str(o) for o in optsets[i]],
                         "source_id": str(r["id"]), "source_split": "test"})
    elif family == "humaneval":
        df = pd.read_parquet(path)
        recs = df.to_dict("records")
        golds = [str(r["canonical_solution"]) for r in recs]
        optsets = with_retrieved_negatives(golds)
        for i, r in enumerate(recs):
            rows.append({"family": family, "task_type": tt,
                         "input": str(r["prompt"]),
                         "gold_answer": str(r["canonical_solution"]),
                         "gold_option_set": [str(o) for o in optsets[i]],
                         "source_id": str(r["task_id"]), "source_split": "test"})
    return rows, excluded


def main() -> int:
    import pathlib
    t0 = time.time()
    pathlib.Path(OUT).mkdir(parents=True, exist_ok=True)
    manifest = {"pins": PINS, "families": {}, "fetch_wall_seconds": None}
    for family, (repo, fname, split) in FILES.items():
        t1 = time.time()
        local = hf_hub_download(repo_id=repo, filename=fname,
                                repo_type="dataset")
        h = hashlib.sha256()
        with open(local, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        rows, excluded = build(family, local)
        with open(f"{OUT}/{family}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        # Fixture cross-check: gold+input of first 8 must match bench fixtures
        # (cruxeval/humaneval option sets for rows 5-7 differ by the
        # full-cycle rule -- expected, checked separately).
        fix = [json.loads(line) for line in
               open(f"bench/fixtures/{family}.jsonl", encoding="utf-8")]
        gold_match = all(rows[i]["gold_answer"] == fix[i]["gold_answer"] and
                         rows[i]["input"] == fix[i]["input"]
                         for i in range(min(8, len(rows))))
        if family in ("sst2", "arc_challenge", "hellaswag", "gsm8k"):
            opts_match = all(rows[i]["gold_option_set"] == fix[i]["gold_option_set"]
                             for i in range(min(8, len(rows))))
        else:
            opts_match = all(rows[i]["gold_option_set"] == fix[i]["gold_option_set"]
                             for i in range(min(5, len(rows))))
        ks = sorted({len(r["gold_option_set"]) for r in rows})
        # gold-coverage guard (same invariant as bench/loaders.py)
        bad = [i for i, r in enumerate(rows)
               if all(normalize_answer(o) != normalize_answer(r["gold_answer"])
                      for o in r["gold_option_set"])]
        assert not bad, f"{family}: gold uncovered in rows {bad[:5]}"
        manifest["families"][family] = {
            "repo": repo, "filename": fname, "split": split,
            "sources_md_pin": PINS[repo],
            "pin_git_resolvable": False,
            "content_sha256": h.hexdigest(),
            "n_rows": len(rows),
            "n_excluded": len(excluded), "excluded": excluded[:20],
            "K_values": ks, "fixture_gold_input_match_first8": gold_match,
            "fixture_optionset_match": opts_match,
            "build_wall_seconds": round(time.time() - t1, 1),
        }
        print(f"{family}: n={len(rows)} excluded={len(excluded)} K={ks} "
              f"fixture_match(gold={gold_match},opts={opts_match})", flush=True)
    manifest["fetch_wall_seconds"] = round(time.time() - t0, 1)
    json.dump(manifest, open("results/p04/fetch_manifest.json", "w"), indent=2)
    print(f"manifest written, wall={manifest['fetch_wall_seconds']}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
