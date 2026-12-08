"""Disjoint split builders, Phase 1 P04 SHA-256 parity verification, and MBPP dedup.

Zero top-level HuggingFace/datasets imports: dataset downloads happen lazily inside
``load_family_splits`` so local CPU tests run offline in milliseconds.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np

from bench.metrics import normalize_answer
from experiments.phase2.config import FAMILY_DATASET_SPECS


def compute_rows_sha256(rows: Sequence[Dict[str, Any]]) -> str:
    """Deterministic SHA-256 over canonical (sid, input, gold, options) tuples."""
    h = hashlib.sha256()
    for r in rows:
        payload = json.dumps(
            {
                "sid": r["sid"],
                "input": r["input"],
                "gold": r["gold"],
                "options": list(r["options"]),
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        h.update(payload.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def verify_disjoint_ranges(family: str, total_split_sizes: Dict[str, int]) -> Dict[str, Any]:
    """Verify pairwise disjointness of (train_fit, oof_ver, dev, cal, eval) index ranges."""
    spec = FAMILY_DATASET_SPECS[family]
    seen_by_split: Dict[str, set[int]] = {}
    summary: Dict[str, Any] = {"family": family, "splits": {}}

    for role in ("train_fit", "oof_ver", "dev", "cal", "eval"):
        entry = spec.get(role)
        if not isinstance(entry, tuple):
            summary["splits"][role] = {"count": 0, "spec": entry}
            continue
        split_name, start, end = entry
        if split_name not in total_split_sizes:
            raise ValueError(f"{family}: missing split {split_name!r} in total_split_sizes")
        n_total = total_split_sizes[split_name]
        if not (0 <= start <= end <= n_total):
            raise ValueError(
                f"{family}.{role}: range [{start}, {end}) out of bounds for {split_name} (n={n_total})"
            )
        idx_set = set(range(start, end))
        prev = seen_by_split.setdefault(split_name, set())
        overlap = prev.intersection(idx_set)
        if overlap:
            raise AssertionError(
                f"{family}.{role}: LEAKAGE DETECTED ({len(overlap)} overlapping indices in {split_name})"
            )
        prev.update(idx_set)
        summary["splits"][role] = {
            "split": split_name,
            "start": start,
            "end": end,
            "count": len(idx_set),
        }

    eval_count = summary["splits"]["eval"]["count"]
    if eval_count != spec["expected_eval_n"]:
        raise AssertionError(
            f"{family}: eval count {eval_count} != expected P04 count {spec['expected_eval_n']}"
        )
    return summary


def verify_p04_eval_spec_parity(p04_fetch_manifest_path: Path | str) -> Dict[str, Any]:
    """Verify Phase 2 eval split counts, configs, and parquet SHAs match Phase 1 P04."""
    manifest = json.loads(Path(p04_fetch_manifest_path).read_text(encoding="utf-8"))
    report: Dict[str, Any] = {}
    for fam, spec in FAMILY_DATASET_SPECS.items():
        p04_fam = manifest["families"][fam]
        assert p04_fam["repo"] == spec["hf_id"], f"{fam} repo mismatch"
        assert p04_fam["content_sha256"] == spec["p04_parquet_sha256"], f"{fam} parquet SHA mismatch"
        # Verify exact P04 eval slice parity
        eval_split, start, end = spec["eval"]
        assert p04_fam["split"] == eval_split, f"{fam} eval split mismatch"
        if fam in ("sst2", "arc_challenge", "hellaswag", "gsm8k"):
            assert start == 8 and end == p04_fam["n_rows"], f"{fam} eval slice mismatch"
            if fam == "gsm8k":
                assert spec["config"] == "socratic", "gsm8k MUST use 'socratic' for P04 parity"
                assert "socratic/" in p04_fam["filename"], "P04 manifest gsm8k is socratic"
        elif fam == "cruxeval":
            assert (start, end) == (0, 400) and p04_fam["n_rows"] == 800
        elif fam == "humaneval":
            assert (start, end) == (0, 84) and p04_fam["n_rows"] == 164
        assert (end - start) == spec["expected_eval_n"]
        report[fam] = {
            "hf_id": spec["hf_id"],
            "config": spec["config"],
            "eval_range": [start, end],
            "eval_n": end - start,
            "p04_parquet_sha256": p04_fam["content_sha256"],
            "parity_ok": True,
        }
    return report


def stratified_hellaswag_indices(
    labels: Sequence[int],
    n_target: int = 1500,
    seed: int = 20261204,
) -> List[int]:
    """Deterministic class-stratified subsample of HellaSwag eval for K=8 open-gen."""
    y = np.asarray(labels, dtype=np.int64)
    if n_target >= len(y):
        return list(range(len(y)))
    rng = np.random.default_rng(seed)
    classes = sorted(set(int(c) for c in y))
    per_class = n_target // len(classes)
    remainder = n_target % len(classes)
    chosen: List[int] = []
    for idx_c, c in enumerate(classes):
        pool = np.flatnonzero(y == c)
        take = min(len(pool), per_class + (1 if idx_c < remainder else 0))
        picked = rng.choice(pool, size=take, replace=False)
        chosen.extend(int(i) for i in picked)
    chosen.sort()
    return chosen


# ------------------------------------------------------------------ MBPP Deduplication
def _normalize_code_tokens(code: str) -> List[str]:
    return re.findall(r"[A-Za-z_][A-Za-z0-9_]*|\d+|==|!=|<=|>=|[^\s]", code.lower())


def _ast_fingerprint(code: str) -> str:
    """Alpha-renamed AST structure hash (invariant to variable/function renames)."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return ""
    tokens: List[str] = []
    for node in ast.walk(tree):
        tokens.append(type(node).__name__)
    return hashlib.sha256(" ".join(tokens).encode("utf-8")).hexdigest()


def _char_ngrams(text: str, n: int = 13) -> set[str]:
    s = re.sub(r"\s+", " ", text.strip().lower())
    if len(s) < n:
        return {s} if s else set()
    return {s[i : i + n] for i in range(len(s) - n + 1)}


def deduplicate_mbpp_against_eval(
    mbpp_rows: Sequence[Dict[str, Any]],
    protected_texts: Sequence[str],
    ngram_size: int = 25,
    token_jaccard_threshold: float = 0.60,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Remove any MBPP row overlapping HumanEval or CRUXEval by AST, code 25-gram, or token Jaccard.

    Returns ``(clean_rows, removed_log)`` for full SHA-256 auditability.
    """
    prot_asts = {fp for t in protected_texts if (fp := _ast_fingerprint(t))}
    prot_ngrams: set[str] = set()
    prot_tok_sets: List[set[str]] = []
    for t in protected_texts:
        prot_ngrams.update(_char_ngrams(t, n=ngram_size))
        toks = set(_normalize_code_tokens(t))
        if len(toks) >= 5:
            prot_tok_sets.append(toks)

    clean: List[Dict[str, Any]] = []
    removed: List[Dict[str, Any]] = []

    for idx, row in enumerate(mbpp_rows):
        code = str(row.get("code", ""))
        reason = None

        fp = _ast_fingerprint(code)
        if fp and fp in prot_asts:
            reason = "ast_exact"
        else:
            row_ngrams = _char_ngrams(code, n=ngram_size)
            overlap_n = len(row_ngrams & prot_ngrams) if row_ngrams else 0
            if overlap_n >= 8:
                reason = f"code_ngram{ngram_size}_overlap({overlap_n})"
        if reason is None:
            rtoks = set(_normalize_code_tokens(code))
            if len(rtoks) >= 5:
                for ptoks in prot_tok_sets:
                    union = len(rtoks | ptoks)
                    if union > 0 and (len(rtoks & ptoks) / union) >= token_jaccard_threshold:
                        reason = "token_jaccard"
                        break

        if reason is not None:
            removed.append({"task_id": row.get("task_id", idx), "reason": reason})
        else:
            clean.append(dict(row))

    return clean, removed


# ------------------------------------------------------------------ Lazy HF Loaders
def gsm8k_parse_gold_and_options(raw_answer: str) -> Tuple[str, List[str]] | None:
    """Exact Phase 1 P04 gsm8k parsing (p04_n03_job.py:279-313)."""
    m = re.search(r"####\s*(.+)", raw_answer)
    if not m:
        return None
    cleaned = m.group(1).strip().replace(",", "").replace(" ", "")
    try:
        value = float(cleaned)
    except ValueError:
        return None
    gold = str(int(value)) if value.is_integer() else repr(value)
    if value.is_integer():
        v = int(value)
        cands = [str(v), str(v + 1), str(v - 1), str(v * 2), str(v + 10)]
    else:
        cands = [
            gold,
            normalize_answer(str(value + 1)),
            normalize_answer(str(value - 1)),
            normalize_answer(str(value * 2)),
            normalize_answer(str(value + 10)),
        ]
    opts = [cands[0]]
    for c in cands[1:]:
        if normalize_answer(c) not in {normalize_answer(o) for o in opts}:
            if value.is_integer() and int(c) < 0:
                continue
            opts.append(c)
    return gold, opts


def with_retrieved_negatives(golds: Sequence[str], width: int = 3) -> List[List[str]]:
    out = []
    for i, g in enumerate(golds):
        opts = [g]
        for j in range(1, width + 1):
            c = golds[(i + j) % len(golds)]
            if c not in opts:
                opts.append(c)
        out.append(opts)
    return out


def format_hf_rows(family: str, hf_rows: Sequence[Dict[str, Any]], subset: str) -> List[Dict[str, Any]]:
    """Map raw HF dataset rows to canonical CANDID dicts matching Phase 1 P04 verbatim."""
    rows: List[Dict[str, Any]] = []
    if family == "sst2":
        names = ["negative", "positive"]
        for i, r in enumerate(hf_rows):
            rows.append(
                {
                    "input": r["sentence"],
                    "gold": names[int(r["label"])],
                    "options": list(names),
                    "sid": f"sst2-{subset}-{i}",
                }
            )
    elif family == "arc_challenge":
        for r in hf_rows:
            texts, labels = r["choices"]["text"], r["choices"]["label"]
            gold = texts[labels.index(r["answerKey"])]
            rows.append(
                {
                    "input": r["question"],
                    "gold": gold,
                    "options": list(texts),
                    "sid": r["id"],
                }
            )
    elif family == "hellaswag":
        for i, r in enumerate(hf_rows):
            gold = r["endings"][int(r["label"])]
            rows.append(
                {
                    "input": r["ctx"],
                    "gold": gold,
                    "options": list(r["endings"]),
                    "label_idx": int(r["label"]),
                    "sid": f"hellaswag-{subset}-{i}",
                }
            )
    elif family == "gsm8k":
        for i, r in enumerate(hf_rows):
            parsed = gsm8k_parse_gold_and_options(r["answer"])
            if parsed is None:
                continue
            gold, opts = parsed
            rows.append(
                {
                    "input": r["question"],
                    "gold": gold,
                    "gold_rationale": r["answer"],
                    "options": opts,
                    "sid": f"gsm8k-{subset}-{i}",
                }
            )
    elif family == "cruxeval":
        golds = [r["output"] for r in hf_rows]
        optsets = with_retrieved_negatives(golds)
        for i, r in enumerate(hf_rows):
            rows.append(
                {
                    "input": f"{r['code']}\n# call: f({r['input']})",
                    "code": r["code"],
                    "call_input": r["input"],
                    "gold": r["output"],
                    "options": optsets[i],
                    "sid": r["id"],
                }
            )
    elif family == "humaneval":
        golds = [r["canonical_solution"] for r in hf_rows]
        optsets = with_retrieved_negatives(golds)
        for i, r in enumerate(hf_rows):
            rows.append(
                {
                    "input": r["prompt"],
                    "gold": r["canonical_solution"],
                    "test": r["test"],
                    "entry_point": r["entry_point"],
                    "options": optsets[i],
                    "sid": r["task_id"],
                }
            )
    else:
        raise ValueError(f"Unknown family {family!r}")
    return rows


def load_family_splits(family: str) -> Dict[str, Any]:
    """Lazily load disjoint splits for ``family`` from HuggingFace and verify bounds."""
    from datasets import load_dataset  # lazy import (zero top-level heavy deps)

    spec = FAMILY_DATASET_SPECS[family]
    ds = load_dataset(spec["hf_id"], spec["config"], trust_remote_code=False)
    sizes = {k: len(ds[k]) for k in ds.keys()}
    disjoint_info = verify_disjoint_ranges(family, sizes)

    out: Dict[str, Any] = {"family": family, "disjoint_check": disjoint_info}
    for role in ("train_fit", "oof_ver", "dev", "cal", "eval"):
        entry = spec.get(role)
        if isinstance(entry, tuple):
            split_name, start, end = entry
            raw = list(ds[split_name].select(range(start, end)))
            out[role] = format_hf_rows(family, raw, role)
        else:
            out[role] = []

    out["eval_sha256"] = compute_rows_sha256(out["eval"])
    if family == "hellaswag":
        out["eval_open_gen_indices"] = stratified_hellaswag_indices(
            [r["label_idx"] for r in out["eval"]],
            n_target=spec["open_gen_eval_subsample"],
        )
    return out
