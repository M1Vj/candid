#!/usr/bin/env python3
r"""Strict programmatic verifier for CANDID Phase 2 manuscript, figures & artifact integrity.

Core audits use the Python standard library (with NumPy for live Stage 3b probes). Reads verified JSON/JSONL/SVG artifacts under
``results/phase2/`` and ``paper/figures/`` and audits ``paper/candid_phase2.md``,
``README.md``, ``docs/novelty-claim.md``, ``journal.md``, ``CITATION.cff``, and
committed code/docs:

  1. Zero ``[PENDING_LIVE_RUN`` enforcement across manuscript/README/novelty/journal
     (strict default; optional ``--allow-pending`` for mid-run dry checks).
  2. Rollout JSONL exact ``K=8`` candidate-cardinality audit across every rollout JSONL
     carrying ``raw_candidates`` (plus matching ``correct_flags``, ``extracted``, and
     ``genrm_logits`` when present).
  3. Stage 3a completeness (36/36 cells unless ``--allow-pending``), paired-variant
     ``effective_train_cap`` and ``hyperparams.epochs`` confound audit, binary ``sst2``
     ``constant_k_donor_replacement`` audit, and honest ``stage_status`` check.
  4. Cross-document ``docs/novelty-claim.md`` contradiction gate against adjudicated
     ``phase2_final_report.json`` hypotheses (H1, H2, H3, H4_firewall_open_set).
  5. SVG figure label & axis parity audit (Fig 1/3 KILLED title qualification, Fig 4A1
     unrounded ECE callouts, Fig 5A ``vs.`` AR Bo8 qualifier & JSON delta parity,
     Fig 5B probability y-axis tick ceiling ``<= 1.0``).
  6. Exact numerical parity (within ``1e-3`` tolerance) for Stage 0-smoke, Table 2
     (Stage 0 closed-set + PhraseTable), Table 3 (Stage 3a closed-set incl. debiased ECE,
     paired bootstrap delta/CI, Holm-adj. p), Table 4 (Stage 3a open-set incl. Null-Only,
     MaxProb, Closed-CP, non-vacuous OS-LTT-1D/2D, 6-family & 5-family constant-K means),
     Table 5 (Stage 1 latency parity + vLLM ceiling), Table 6 (all measured Dream & Qwen
     rollouts), Table 7 (Stage 2a DQO/GRPO + held-out eval + Stage 2b OOF GenRM & `<15%`
     latency overhead check), Table 8 (Stage 3b/3c generative calibration + DeBERTa NLI),
     and Table 9 (dynamic m=4 Holm-Bonferroni FWER). Supports both legacy and current schemas
     (``os_ltt_1d_bonf5``/``os_ltt_1d_fst5``, ``mean_entropy_updated_steps``/``last20``).
  7. ``CITATION.cff`` ORCID & affiliation contract, mandatory AI Involvement &
     Transparency Disclosure headings, zero PII/secrets/local-paths/harness-strings
     (allowlisting canonical repo URL and author ORCID), and strict GFM/LaTeX hygiene.

Exits 0 only if 100% of checks pass; prints a crisp JSON audit receipt.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple


REPO_ROOT = Path(__file__).resolve().parents[2]
TOL = 1e-3

CANONICAL_REPO_URL = "https://github.com/M1Vj/candid"
CANONICAL_REPO_HOST_PATH = "github.com/M1Vj/candid"
CANONICAL_ORCID_URL = "https://orcid.org/0009-0003-3716-3129"
CANONICAL_FAMILY_NAME = "Mabansag"
CANONICAL_GIVEN_NAME = "Vj Formaran"
CANONICAL_ALIAS = "M1Vj"
CANONICAL_AFFILIATION = "Visayas State University, Department of Computer Science and Technology"
CANONICAL_DATE_RELEASED = "2026-12-07"
AI_DISCLOSURE_HEADING = "## AI Involvement & Transparency Disclosure"

ALL_FAMILIES: Tuple[str, ...] = (
    "sst2",
    "arc_challenge",
    "hellaswag",
    "gsm8k",
    "cruxeval",
    "humaneval",
)
STAGE3A_EXPECTED_CELLS = len(ALL_FAMILIES) * 2 * 3  # 6 families x 2 variants x 3 seeds = 36


class AuditReceipt:
    def __init__(self, *, allow_pending: bool = False) -> None:
        self.allow_pending = bool(allow_pending)
        self.checks: List[Dict[str, Any]] = []

    def record(
        self,
        category: str,
        name: str,
        passed: bool,
        expected: Any = None,
        observed: Any = None,
        detail: str = "",
    ) -> None:
        self.checks.append(
            {
                "category": category,
                "name": name,
                "passed": bool(passed),
                "expected": expected,
                "observed": observed,
                "detail": detail,
            }
        )

    def summary(self) -> Dict[str, Any]:
        total = len(self.checks)
        passed = sum(1 for c in self.checks if c["passed"])
        failed_items = [c for c in self.checks if not c["passed"]]
        by_cat: Dict[str, Dict[str, int]] = {}
        for c in self.checks:
            cat = c["category"]
            by_cat.setdefault(cat, {"passed": 0, "failed": 0})
            if c["passed"]:
                by_cat[cat]["passed"] += 1
            else:
                by_cat[cat]["failed"] += 1
        return {
            "schema_version": "candid_phase2_paper_audit_v1",
            "status": "PASS" if not failed_items else "FAIL",
            "allow_pending": self.allow_pending,
            "tolerance": TOL,
            "total_checks": total,
            "passed_checks": passed,
            "failed_checks": len(failed_items),
            "by_category": by_cat,
            "failures": failed_items,
        }


# ------------------------------------------------------------------ Pure I/O & Schema Helpers
def load_json(rel_path: str, *, repo_root: Path = REPO_ROOT) -> Dict[str, Any]:
    path = repo_root / rel_path
    if not path.is_file():
        raise FileNotFoundError(f"Required artifact missing: {rel_path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_json_optional(rel_path: str, *, repo_root: Path = REPO_ROOT) -> Optional[Dict[str, Any]]:
    path = repo_root / rel_path
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def load_jsonl(rel_path: str, *, repo_root: Path = REPO_ROOT) -> List[Dict[str, Any]]:
    path = repo_root / rel_path
    if not path.is_file():
        raise FileNotFoundError(f"Required artifact missing: {rel_path}")
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def get_ltt1d_entry(alpha_dict: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Read OS-LTT-1D dict supporting canonical ``os_ltt_1d_bonf5`` and legacy ``os_ltt_1d_fst5``."""
    if not isinstance(alpha_dict, dict):
        return {}
    for key in ("os_ltt_1d_bonf5", "os_ltt_1d_fst5"):
        val = alpha_dict.get(key)
        if isinstance(val, dict) and val:
            return val
    return {}


def get_family_ltt1d(cal_entry: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Read top-level family OS-LTT-1D alpha_0.10 dict across canonical & legacy keys."""
    if not isinstance(cal_entry, dict):
        return {}
    for key in ("os_ltt_1d_alpha_0.10", "os_ltt_1d_bonf5_alpha_0.10", "os_ltt_1d_fst5_alpha_0.10"):
        val = cal_entry.get(key)
        if isinstance(val, dict) and val:
            return val
    a10 = cal_entry.get("by_alpha", {}).get("alpha_0.10")
    return get_ltt1d_entry(a10)


def get_dqo_entropy(summary: Dict[str, Any]) -> Optional[float]:
    """Read Stage 2a RL entropy supporting ``mean_entropy_updated_steps`` & legacy keys."""
    for key in ("mean_entropy_updated_steps", "mean_entropy_last20_steps", "mean_entropy_last20"):
        val = summary.get(key)
        if val is not None:
            return float(val)
    return None


def compute_holm_bonferroni(raw_p_map: Dict[str, float]) -> Dict[str, float]:
    """Exact step-down Holm-Bonferroni adjusted p-values (pure stdlib)."""
    items = sorted(((k, float(v)) for k, v in raw_p_map.items()), key=lambda kv: (kv[1], kv[0]))
    m = len(items)
    adj: Dict[str, float] = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(items):
        cand = min(1.0, max(running_max, (m - idx) * p))
        running_max = cand
        adj[k] = cand
    return adj


def _is_nonvacuous_controller(ctrl: Any) -> bool:
    if not isinstance(ctrl, dict) or not ctrl:
        return False
    if ctrl.get("n_answered") is not None:
        return int(ctrl["n_answered"]) > 0
    if ctrl.get("vacuous") is not None:
        return not bool(ctrl["vacuous"])
    ar = ctrl.get("answer_rate")
    return ar is not None and float(ar) > 0.0


def _norm_minus(text: str) -> str:
    return text.replace("\u2212", "-").replace("\u2013", "-")


def parse_markdown_tables(text: str) -> List[Dict[str, Any]]:
    """Parse all GFM pipe tables into header + row dicts with preceding title."""
    lines = text.splitlines()
    tables: List[Dict[str, Any]] = []
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if (
            line.startswith("|")
            and line.endswith("|")
            and i + 1 < len(lines)
            and re.match(r"^\|\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|$", lines[i + 1].strip())
        ):
            title = ""
            for back in range(i - 1, max(-1, i - 6), -1):
                cand = lines[back].strip()
                if cand:
                    title = cand
                    break
            headers = [h.strip() for h in line.strip("|").split("|")]
            rows: List[List[str]] = []
            j = i + 2
            while j < len(lines):
                rline = lines[j].strip()
                if not (rline.startswith("|") and rline.endswith("|")):
                    break
                cells = [c.strip() for c in rline.strip("|").split("|")]
                rows.append(cells)
                j += 1
            tables.append({"title": title, "headers": headers, "rows": rows, "line": i + 1})
            i = j
        else:
            i += 1
    return tables


def extract_floats(cell: str) -> List[float]:
    cleaned = _norm_minus(cell).replace(",", "")
    nums: List[float] = []
    # Also parse scientific notation formatted in LaTeX like 4.76 \times 10^{-13}
    for m in re.finditer(r"([-+]?\d+(?:\.\d+)?)\s*\\times\s*10\^\{([-+]?\d+)\}", cleaned):
        try:
            nums.append(float(m.group(1)) * (10.0 ** int(m.group(2))))
        except ValueError:
            pass
    for m in re.finditer(r"[-+]?(?:\d+\.\d+|\d+)(?:[eE][-+]?\d+)?", cleaned):
        try:
            nums.append(float(m.group(0)))
        except ValueError:
            pass
    return nums


def find_table(tables: List[Dict[str, Any]], title_substr: str) -> Optional[Dict[str, Any]]:
    for t in tables:
        if title_substr in t["title"]:
            return t
    return None


def find_row(table: Dict[str, Any], pred: Callable[[List[str]], bool]) -> Optional[List[str]]:
    for row in table["rows"]:
        if pred(row):
            return row
    return None


def approx_in_cell(cell: str, target: float, tol: float = TOL) -> Tuple[bool, Optional[float]]:
    vals = extract_floats(cell)
    best: Optional[float] = None
    best_err = float("inf")
    for v in vals:
        err = abs(v - target)
        if err < best_err:
            best_err = err
            best = v
    return (best_err <= tol, best)


def approx_in_text(text: str, pattern: str, target: float, tol: float = TOL) -> Tuple[bool, Optional[float]]:
    normed = _norm_minus(text)
    best: Optional[float] = None
    best_err = float("inf")
    for m in re.finditer(pattern, normed):
        try:
            v = float(m.group(1).replace(",", ""))
        except (ValueError, IndexError):
            continue
        err = abs(v - target)
        if err < best_err:
            best_err = err
            best = v
    return (best_err <= tol, best)


def approx_sci_in_text(text: str, target: float, rel_tol: float = 0.02, abs_tol: float = 1e-4) -> Tuple[bool, Optional[float]]:
    """Match a scientific-notation or decimal p-value in text (handles e-notation & LaTeX \\times 10^{...})."""
    normed = _norm_minus(text)
    candidates: List[float] = []
    for m in re.finditer(r"([-+]?\d+(?:\.\d+)?)\s*\\times\s*10\^\{([-+]?\d+)\}", normed):
        try:
            candidates.append(float(m.group(1)) * (10.0 ** int(m.group(2))))
        except ValueError:
            pass
    for m in re.finditer(r"(?<![A-Za-z0-9_])([-+]?\d+\.\d+(?:[eE][-+]?\d+)?)(?![A-Za-z0-9_])", normed):
        try:
            candidates.append(float(m.group(1)))
        except ValueError:
            pass
    best: Optional[float] = None
    best_err = float("inf")
    eff_tol = max(abs_tol, abs(target) * rel_tol)
    if target < 1e-3:
        eff_tol = max(abs(target) * rel_tol, 1e-14)
    for v in candidates:
        err = abs(v - target)
        if err < best_err:
            best_err = err
            best = v
    return (best_err <= eff_tol, best)


# ------------------------------------------------------------------ 1. Zero [PENDING_LIVE_RUN] Audit
def verify_zero_pending_markers(
    receipt: AuditReceipt,
    *,
    repo_root: Path = REPO_ROOT,
    allow_pending: bool = False,
) -> None:
    target_docs = [
        "paper/candid_phase2.md",
        "README.md",
        "docs/novelty-claim.md",
        "journal.md",
    ]
    total_hits = 0
    offenders: List[str] = []
    for rel in target_docs:
        path = repo_root / rel
        if not path.is_file():
            receipt.record(
                "pending_markers",
                f"{rel}_exists_for_pending_scan",
                False,
                expected="file exists",
                observed="missing",
            )
            continue
        txt = path.read_text(encoding="utf-8")
        hits = re.findall(r"\[PENDING_LIVE_RUN[^\]]*\]?", txt)
        cnt = len(hits)
        total_hits += cnt
        if cnt > 0:
            offenders.append(f"{rel}:{cnt}")
        receipt.record(
            "pending_markers",
            f"{rel}_zero_pending_live_run",
            True if allow_pending else (cnt == 0),
            expected="0 (or --allow-pending)" if allow_pending else 0,
            observed=cnt,
            detail=(
                f"allowed via --allow-pending ({cnt} hits: {sorted(set(hits))[:5]})"
                if (allow_pending and cnt > 0)
                else (f"found: {sorted(set(hits))[:5]}" if cnt > 0 else "")
            ),
        )

    receipt.record(
        "pending_markers",
        "all_docs_zero_pending_live_run",
        True if allow_pending else (total_hits == 0),
        expected="0 (or --allow-pending)" if allow_pending else 0,
        observed=total_hits,
        detail=", ".join(offenders),
    )


# ------------------------------------------------------------------ 2. Rollout JSONL K=8 Cardinality Audit
_ROLLOUT_JSONL_PREFIXES = (
    "dream_",
    "qwen25_",
    "stage2_eval_",
    "genrm_scored_",
    "nli_scored_",
)


def verify_rollout_jsonl_cardinality(
    receipt: AuditReceipt,
    *,
    repo_root: Path = REPO_ROOT,
    expected_k: int = 8,
) -> None:
    results_dir = repo_root / "results/phase2"
    if not results_dir.is_dir():
        receipt.record(
            "rollout_cardinality",
            "results_phase2_dir_exists",
            False,
            expected="results/phase2 directory exists",
            observed="missing",
        )
        return

    jsonl_files = sorted(results_dir.rglob("*.jsonl"))
    checked_files = 0
    offending_files: List[str] = []

    for jp in jsonl_files:
        rel = jp.relative_to(repo_root).as_posix()
        raw_lines = [ln for ln in jp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not raw_lines:
            continue
        records: List[Dict[str, Any]] = []
        parse_errors = 0
        for ln in raw_lines:
            try:
                obj = json.loads(ln)
                if isinstance(obj, dict):
                    records.append(obj)
                else:
                    parse_errors += 1
            except json.JSONDecodeError:
                parse_errors += 1

        has_raw_candidates = any("raw_candidates" in r for r in records)
        is_named_rollout = jp.name.startswith(_ROLLOUT_JSONL_PREFIXES)
        if not has_raw_candidates and not is_named_rollout:
            # Non-rollout log (e.g. train_log_*.jsonl) cleanly skipped
            continue

        checked_files += 1
        bad_rows = 0
        observed_rc_lens: set[int] = set()
        observed_cf_lens: set[int] = set()
        observed_ex_lens: set[int] = set()
        observed_gl_lens: set[int] = set()
        missing_fields: set[str] = set()

        for r in records:
            row_ok = True
            rc = r.get("raw_candidates")
            if not isinstance(rc, list):
                missing_fields.add("raw_candidates")
                row_ok = False
            else:
                observed_rc_lens.add(len(rc))
                if len(rc) != expected_k:
                    row_ok = False

            if "correct_flags" in r:
                cf = r.get("correct_flags")
                if not isinstance(cf, list):
                    missing_fields.add("correct_flags")
                    row_ok = False
                else:
                    observed_cf_lens.add(len(cf))
                    if len(cf) != expected_k:
                        row_ok = False
            else:
                missing_fields.add("correct_flags")
                row_ok = False

            if "extracted" in r:
                ex = r.get("extracted")
                if not isinstance(ex, list):
                    missing_fields.add("extracted")
                    row_ok = False
                else:
                    observed_ex_lens.add(len(ex))
                    if len(ex) != expected_k:
                        row_ok = False
            else:
                missing_fields.add("extracted")
                row_ok = False

            if "genrm_logits" in r:
                gl = r.get("genrm_logits")
                if not isinstance(gl, list):
                    missing_fields.add("genrm_logits")
                    row_ok = False
                else:
                    observed_gl_lens.add(len(gl))
                    if len(gl) != expected_k:
                        row_ok = False

            if not row_ok:
                bad_rows += 1

        file_ok = (parse_errors == 0) and (bad_rows == 0) and (len(records) > 0)
        if not file_ok:
            offending_files.append(f"{rel} ({bad_rows}/{len(records)} bad rows)")

        detail_parts = [f"rows={len(records)}", f"raw_candidates_lens={sorted(observed_rc_lens)}"]
        if observed_cf_lens:
            detail_parts.append(f"correct_flags_lens={sorted(observed_cf_lens)}")
        if observed_ex_lens:
            detail_parts.append(f"extracted_lens={sorted(observed_ex_lens)}")
        if observed_gl_lens:
            detail_parts.append(f"genrm_logits_lens={sorted(observed_gl_lens)}")
        if missing_fields:
            detail_parts.append(f"missing={sorted(missing_fields)}")
        if parse_errors:
            detail_parts.append(f"parse_errors={parse_errors}")

        receipt.record(
            "rollout_cardinality",
            f"k{expected_k}_cardinality_{rel}",
            file_ok,
            expected=f"exact K={expected_k} on all {len(records)} rows",
            observed=f"{len(records) - bad_rows}/{len(records)} rows at K={expected_k}",
            detail="; ".join(detail_parts),
        )

    receipt.record(
        "rollout_cardinality",
        f"all_rollout_jsonls_exact_k{expected_k}",
        checked_files > 0 and len(offending_files) == 0,
        expected=f">=1 rollout JSONL checked, 0 violations at K={expected_k}",
        observed=f"checked={checked_files}, offending={len(offending_files)}",
        detail="; ".join(offending_files[:10]),
    )


# ------------------------------------------------------------------ 3. Stage 3a Completeness, Confound & Constant-K Audit
def verify_stage3a_integrity(
    receipt: AuditReceipt,
    *,
    repo_root: Path = REPO_ROOT,
    allow_pending: bool = False,
    report: Optional[Dict[str, Any]] = None,
) -> None:
    s3dir = repo_root / "results/phase2/stage3/stage3a_firewall"
    if not s3dir.is_dir():
        receipt.record(
            "stage3a_integrity",
            "stage3a_dir_exists",
            False,
            expected="results/phase2/stage3/stage3a_firewall exists",
            observed="missing",
        )
        return

    cell_paths = sorted(
        p for p in s3dir.glob("stage3a_*.json") if p.name != "stage3a_summary.json"
    )
    cells_by_key: Dict[Tuple[str, str, int], Tuple[Path, Dict[str, Any]]] = {}
    for cp in cell_paths:
        data = json.loads(cp.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or "family" not in data or "variant" not in data:
            continue
        key = (str(data["family"]), str(data["variant"]), int(data.get("seed", 0)))
        cells_by_key[key] = (cp, data)

    n_cells = len(cells_by_key)
    receipt.record(
        "stage3a_integrity",
        "stage3a_36_cells_complete",
        (n_cells > 0) if allow_pending else (n_cells == STAGE3A_EXPECTED_CELLS),
        expected=f"{STAGE3A_EXPECTED_CELLS} (or >0 with --allow-pending)" if allow_pending else STAGE3A_EXPECTED_CELLS,
        observed=n_cells,
        detail=(
            f"allowed via --allow-pending ({n_cells}/{STAGE3A_EXPECTED_CELLS} cells)"
            if (allow_pending and n_cells < STAGE3A_EXPECTED_CELLS)
            else ""
        ),
    )

    # Paired-variant parity: candid_firewall vs wo_stop_grad per (family, seed)
    fam_seeds = sorted({(fam, seed) for fam, _, seed in cells_by_key.keys()})
    confounds: List[str] = []
    paired_checked = 0
    for fam, seed in fam_seeds:
        fw_pair = cells_by_key.get((fam, "candid_firewall", seed))
        wo_pair = cells_by_key.get((fam, "wo_stop_grad", seed))
        if fw_pair is None or wo_pair is None:
            continue
        paired_checked += 1
        _, fw = fw_pair
        _, wo = wo_pair
        cap_fw = fw.get("effective_train_cap")
        cap_wo = wo.get("effective_train_cap")
        ep_fw = (fw.get("hyperparams") or {}).get("epochs")
        ep_wo = (wo.get("hyperparams") or {}).get("epochs")
        if cap_fw != cap_wo:
            confounds.append(
                f"{fam}_s{seed}: effective_train_cap candid_firewall={cap_fw} != wo_stop_grad={cap_wo}"
            )
        if ep_fw != ep_wo:
            confounds.append(
                f"{fam}_s{seed}: hyperparams.epochs candid_firewall={ep_fw} != wo_stop_grad={ep_wo}"
            )

    receipt.record(
        "stage3a_integrity",
        "stage3a_paired_variant_cap_and_epochs_parity",
        paired_checked > 0 and len(confounds) == 0,
        expected=f"0 confounds across {paired_checked} paired (family, seed) cells",
        observed=f"{len(confounds)} confounds",
        detail="; ".join(confounds[:10]),
    )

    # Report-level paired_variant_confounds check (if present in report)
    rep = report if report is not None else load_json_optional("results/phase2/phase2_final_report.json", repo_root=repo_root)
    if isinstance(rep, dict):
        s3a_rep = rep.get("stage3a_firewall") or {}
        if "paired_variant_confounds" in s3a_rep:
            rep_conf = s3a_rep.get("paired_variant_confounds")
            receipt.record(
                "stage3a_integrity",
                "report_stage3a_paired_variant_confounds_empty",
                isinstance(rep_conf, list) and len(rep_conf) == 0,
                expected=[],
                observed=rep_conf,
            )
        st_s3a = (rep.get("stage_status") or {}).get("stage3a_firewall")
        if st_s3a == "COMPLETE":
            receipt.record(
                "stage3a_integrity",
                "report_stage3a_complete_status_honest",
                n_cells >= STAGE3A_EXPECTED_CELLS and bool(s3a_rep.get("complete")) is True,
                expected=f"n_cells>={STAGE3A_EXPECTED_CELLS} & complete=True",
                observed=f"n_cells={n_cells}, complete={s3a_rep.get('complete')}",
            )

    # Binary sst2 constant-K miss_injection_mode check
    sst2_cells = [
        (cp.name, data)
        for (fam, _, _), (cp, data) in sorted(cells_by_key.items())
        if fam == "sst2"
    ]
    bad_sst2: List[str] = []
    for fname, data in sst2_cells:
        mode = (data.get("open_set") or {}).get("miss_injection_mode")
        if mode != "constant_k_donor_replacement":
            bad_sst2.append(f"{fname}: miss_injection_mode={mode!r}")

    receipt.record(
        "stage3a_integrity",
        "stage3a_sst2_constant_k_donor_replacement",
        len(sst2_cells) > 0 and len(bad_sst2) == 0,
        expected="constant_k_donor_replacement on all sst2 cells",
        observed=f"{len(sst2_cells) - len(bad_sst2)}/{len(sst2_cells)} compliant",
        detail="; ".join(bad_sst2[:10]),
    )


# ------------------------------------------------------------------ 4. docs/novelty-claim.md Contradiction Gate
_KILL_QUALIFIER_RE = re.compile(
    r"\b(?:killed|falsified|breach(?:ed|es)?|fail(?:ed|s)?|did not|does not|"
    r"not validated|not pass|below|missed|violat(?:ed|es|ion)|reject(?:ed)?|"
    r"fell short|degrad(?:ed|es|ation)|short of|underperformed|broken|break)\b",
    re.IGNORECASE,
)


def _split_claim_units(text: str) -> List[str]:
    """Split markdown into bullet/sentence units for scoped contradiction checks."""
    units: List[str] = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        # Split long paragraphs into sentences while keeping decimal numbers intact
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z`(])", s)
        for p in parts:
            p = p.strip()
            if p:
                units.append(p)
    return units


def verify_novelty_claim_consistency(
    receipt: AuditReceipt,
    *,
    repo_root: Path = REPO_ROOT,
    report: Optional[Dict[str, Any]] = None,
) -> None:
    nc_path = repo_root / "docs/novelty-claim.md"
    if not nc_path.is_file():
        receipt.record(
            "novelty_claim",
            "novelty_claim_file_exists",
            False,
            expected="docs/novelty-claim.md exists",
            observed="missing",
        )
        return

    rep = report if report is not None else load_json("results/phase2/phase2_final_report.json", repo_root=repo_root)
    hyps = rep.get("hypotheses") or {}
    txt = nc_path.read_text(encoding="utf-8")

    # Focus on Phase 2 section if present; otherwise audit entire document
    p2_match = re.search(r"(?m)^##\s+Phase 2\b.*$", txt)
    p2_txt = txt[p2_match.start() :] if p2_match else txt
    units = _split_claim_units(p2_txt)

    h1_status = str((hyps.get("H1") or {}).get("status", ""))
    h2_status = str((hyps.get("H2") or {}).get("status", ""))
    h4_fw_status = str((hyps.get("H4_firewall_open_set") or {}).get("status", ""))

    # H1 = KILLED gate
    if h1_status == "KILLED":
        h1_violations: List[str] = []
        h1_claim_pats = [
            re.compile(r"without degrading\s+top-?1\s+accuracy", re.IGNORECASE),
            re.compile(r"resolves\s+phase\s*1'?s\s+recall-vs-alignment\s+paradox\s+without\s+degrading", re.IGNORECASE),
            re.compile(r"\bH1\b[^.\n]{0,80}\b(?:passed|pass\b|validated|confirmed)\b", re.IGNORECASE),
        ]
        for u in units:
            if any(p.search(u) for p in h1_claim_pats) and not _KILL_QUALIFIER_RE.search(u):
                h1_violations.append(u[:140])
        receipt.record(
            "novelty_claim",
            "novelty_claim_no_h1_contradiction",
            len(h1_violations) == 0,
            expected="0 unqualified H1 pass/no-degradation claims when H1=KILLED",
            observed=len(h1_violations),
            detail="; ".join(h1_violations[:3]),
        )

    # H2 = KILLED gate
    if h2_status == "KILLED":
        h2_violations: List[str] = []
        h2_claim_pats = [
            re.compile(
                r"dream[^\n.]{0,120}(?:>=|≥|at least|achiev(?:ed|es)|reach(?:ed|es)|deliver(?:ed|s)|beat(?:s)?)\s*2(?:\.0)?\s*[x×]",
                re.IGNORECASE,
            ),
            re.compile(
                r"(?:>=|≥)\s*2(?:\.0)?\s*[x×][^\n.]{0,80}(?:speedup|faster)[^\n.]{0,80}qwen",
                re.IGNORECASE,
            ),
            re.compile(r"\bH2\b[^.\n]{0,80}\b(?:passed|pass\b|validated|confirmed)\b", re.IGNORECASE),
        ]
        for u in units:
            if any(p.search(u) for p in h2_claim_pats) and not _KILL_QUALIFIER_RE.search(u):
                h2_violations.append(u[:140])
        receipt.record(
            "novelty_claim",
            "novelty_claim_no_h2_contradiction",
            len(h2_violations) == 0,
            expected="0 unqualified Dream >=2x speedup or H2 pass claims when H2=KILLED",
            observed=len(h2_violations),
            detail="; ".join(h2_violations[:3]),
        )

    # H4_firewall_open_set = KILLED gate
    if h4_fw_status == "KILLED":
        h4_violations: List[str] = []
        h4_claim_pats = [
            re.compile(
                r"marginal_selective_risk\s*<=?\s*alpha[^\n.]{0,60}across\s+all\s+6(?:/6)?\s+families",
                re.IGNORECASE,
            ),
            re.compile(
                r"firewall[^\n.]{0,100}(?:passed|passes|certified|holds|preserved)[^\n.]{0,80}hellaswag[^\n.]{0,60}shift",
                re.IGNORECASE,
            ),
            re.compile(
                r"\bH4_firewall_open_set\b[^.\n]{0,80}\b(?:passed|pass\b|validated|confirmed)\b",
                re.IGNORECASE,
            ),
        ]
        for u in units:
            if any(p.search(u) for p in h4_claim_pats) and not _KILL_QUALIFIER_RE.search(u):
                h4_violations.append(u[:140])
        receipt.record(
            "novelty_claim",
            "novelty_claim_no_h4_firewall_contradiction",
            len(h4_violations) == 0,
            expected="0 unqualified all-6-family or HellaSwag-shift pass claims when H4_firewall_open_set=KILLED",
            observed=len(h4_violations),
            detail="; ".join(h4_violations[:3]),
        )

    # Adjudication status consistency gate
    killed_ids = [
        hid
        for hid in ("H1", "H2", "H3", "H4_firewall_open_set")
        if str((hyps.get(hid) or {}).get("status", "")) == "KILLED"
    ]
    missing_refs: List[str] = []
    if killed_ids:
        if "KILLED" not in p2_txt and "killed" not in p2_txt.lower():
            missing_refs.append("KILLED status keyword")
        for hid in killed_ids:
            if hid == "H4_firewall_open_set":
                if ("H4_firewall_open_set" not in p2_txt) and ("H4" not in p2_txt):
                    missing_refs.append("H4_firewall_open_set")
            elif hid not in p2_txt:
                missing_refs.append(hid)
    receipt.record(
        "novelty_claim",
        "novelty_claim_references_phase2_adjudication",
        len(missing_refs) == 0,
        expected=f"Phase 2 adjudication references for killed gates {killed_ids}",
        observed="consistent" if not missing_refs else f"missing: {missing_refs}",
    )


# ------------------------------------------------------------------ 5. SVG Figure Label & Axis Parity Audit
def extract_svg_text_nodes(svg_path: Path) -> Dict[str, Any]:
    """Extract text nodes, grouped annotation blocks, axis ticks, and path-mode comments from SVG."""
    raw = svg_path.read_text(encoding="utf-8")
    tree = ET.fromstring(raw)

    all_texts: List[str] = []
    grouped_texts: List[Tuple[List[str], str]] = []
    text_block_map: Dict[str, List[str]] = {}
    text_block_axes: Dict[str, Optional[str]] = {}
    axes_texts: Dict[str, List[str]] = {}
    axis_groups: Dict[str, Dict[str, Any]] = {}

    def _walk(el: ET.Element, g_chain: List[str]) -> None:
        tag = el.tag.split("}")[-1]
        cur_chain = g_chain
        if tag == "g" and "id" in el.attrib:
            cur_chain = g_chain + [el.attrib["id"]]

        if tag == "text":
            txt = " ".join("".join(el.itertext()).split()).strip()
            if txt:
                all_texts.append(txt)
                grouped_texts.append((cur_chain, txt))

                # Track parent axes_N group
                axes_id = next((g for g in reversed(cur_chain) if g.startswith("axes_")), None)
                if axes_id is not None:
                    axes_texts.setdefault(axes_id, []).append(txt)

                # Group multi-line matplotlib text blocks under <g id="text_N">
                text_gid = next((g for g in reversed(cur_chain) if g.startswith("text_")), None)
                if text_gid is not None:
                    text_block_map.setdefault(text_gid, []).append(txt)
                    text_block_axes.setdefault(text_gid, axes_id)

                # Track matplotlib.axis_N ticks and axis labels
                axis_gid = next((g for g in reversed(cur_chain) if g.startswith("matplotlib.axis_")), None)
                if axis_gid is not None:
                    entry = axis_groups.setdefault(
                        axis_gid, {"axes_id": axes_id, "yticks": [], "xticks": [], "labels": []}
                    )
                    if any(g.startswith("ytick_") for g in cur_chain):
                        entry["yticks"].append(txt)
                    elif any(g.startswith("xtick_") for g in cur_chain):
                        entry["xticks"].append(txt)
                    else:
                        entry["labels"].append(txt)

        for child in el:
            _walk(child, cur_chain)

    _walk(tree, [])

    # Fallback: parse <!-- ... --> comments emitted by matplotlib when svg.fonttype == 'path'
    comments: List[str] = []
    for m in re.finditer(r"<!--\s*(.*?)\s*-->", raw, flags=re.DOTALL):
        c = " ".join(m.group(1).split()).strip()
        if not c or c.startswith("Created with matplotlib"):
            continue
        comments.append(c)

    if not all_texts and comments:
        all_texts = list(comments)

    text_blocks = ["\n".join(lines) for lines in text_block_map.values()]
    if not text_blocks and all_texts:
        text_blocks = list(all_texts)

    axes_blocks: Dict[str, List[str]] = {}
    for gid, lines in text_block_map.items():
        aid = text_block_axes.get(gid) or "figure"
        axes_blocks.setdefault(aid, []).append("\n".join(lines))

    return {
        "all_texts": all_texts,
        "grouped_texts": grouped_texts,
        "text_blocks": text_blocks,
        "axes_texts": axes_texts,
        "axes_blocks": axes_blocks,
        "axis_groups": axis_groups,
        "comments": comments,
    }


def _resolve_fig_svg(fig_dir: Path, fig_num: int, canonical_name: str) -> Optional[Path]:
    cand = fig_dir / canonical_name
    if cand.is_file():
        return cand
    matches = sorted(fig_dir.glob(f"fig{fig_num}*.svg"))
    return matches[0] if matches else None


def verify_svg_figures(
    receipt: AuditReceipt,
    *,
    repo_root: Path = REPO_ROOT,
    fig_dir: Optional[Path] = None,
    report: Optional[Dict[str, Any]] = None,
) -> None:
    if fig_dir is None:
        paper_figs = repo_root / "paper/figures"
        res_figs = repo_root / "results/phase2/figures"
        if paper_figs.is_dir() and any(paper_figs.glob("fig*.svg")):
            fig_dir = paper_figs
        elif res_figs.is_dir() and any(res_figs.glob("fig*.svg")):
            fig_dir = res_figs
        else:
            fig_dir = paper_figs

    rep = report if report is not None else load_json_optional("results/phase2/phase2_final_report.json", repo_root=repo_root)
    hyps = (rep or {}).get("hypotheses") or {}

    fig_specs = [
        (1, "fig1_h1_paradox_resolution.svg"),
        (2, "fig2_h2_latency_parity.svg"),
        (3, "fig3_h4_open_set_calibration.svg"),
        (4, "fig4_stage3a_firewall_ablation.svg"),
        (5, "fig5_h2_h3_rollouts_and_dqo.svg"),
    ]
    svgs: Dict[int, Optional[Path]] = {
        n: _resolve_fig_svg(fig_dir, n, cname) for n, cname in fig_specs
    }

    # Fig 1: Title must qualify KILLED when H1 == KILLED
    h1_status = str((hyps.get("H1") or {}).get("status", ""))
    if svgs[1] is not None:
        d1 = extract_svg_text_nodes(svgs[1])
        joined1 = " ".join(d1["all_texts"])
        if h1_status == "KILLED":
            ok1 = "KILLED" in joined1.upper()
            receipt.record(
                "svg_figures",
                "fig1_title_qualifies_h1_killed",
                ok1,
                expected="KILLED in Fig 1 title when H1=KILLED",
                observed="present" if ok1 else f"missing (last texts: {d1['all_texts'][-3:]})",
            )
    else:
        receipt.record("svg_figures", "fig1_svg_present", False, expected="fig1*.svg", observed="missing")

    # Fig 3: Title must qualify KILLED when H4_firewall_open_set == KILLED (and Stage 3a plotted or H4 == KILLED)
    h4_fw_status = str((hyps.get("H4_firewall_open_set") or {}).get("status", ""))
    h4_status = str((hyps.get("H4") or {}).get("status", ""))
    cal_by_fam = (rep or {}).get("calibration_by_family") or {}
    cal_sources = {
        str(v.get("source", "stage3b_generative"))
        for v in cal_by_fam.values()
        if isinstance(v, dict)
    }
    fig3_needs_killed = (h4_fw_status == "KILLED" and (not cal_sources or cal_sources == {"stage3a_firewall"})) or (
        h4_status == "KILLED"
    )
    if svgs[3] is not None:
        d3 = extract_svg_text_nodes(svgs[3])
        joined3 = " ".join(d3["all_texts"])
        if fig3_needs_killed:
            ok3 = "KILLED" in joined3.upper()
            receipt.record(
                "svg_figures",
                "fig3_title_qualifies_h4_killed",
                ok3,
                expected="KILLED in Fig 3 title when H4_firewall_open_set=KILLED",
                observed="present" if ok3 else f"missing (last texts: {d3['all_texts'][-3:]})",
            )
    else:
        receipt.record("svg_figures", "fig3_svg_present", False, expected="fig3*.svg", observed="missing")

    # Fig 4 Panel A1: Unrounded mean_top1_ece parity directly from Stage 3a JSON cells (no double-rounding drift)
    if svgs[4] is not None:
        d4 = extract_svg_text_nodes(svgs[4])
        s3dir = repo_root / "results/phase2/stage3/stage3a_firewall"
        expected_ece_by_fv: Dict[Tuple[str, str], float] = {}
        if s3dir.is_dir():
            raw_ece: Dict[Tuple[str, str], List[float]] = {}
            for cp in sorted(s3dir.glob("stage3a_*.json")):
                if cp.name == "stage3a_summary.json":
                    continue
                c = json.loads(cp.read_text(encoding="utf-8"))
                if not isinstance(c, dict) or "family" not in c or "variant" not in c:
                    continue
                val = (c.get("closed_set") or {}).get("top1_ece")
                if val is not None:
                    raw_ece.setdefault((str(c["family"]), str(c["variant"])), []).append(float(val))
            for fv, vals in raw_ece.items():
                expected_ece_by_fv[fv] = statistics.mean(vals)
        elif isinstance(rep, dict):
            for mr in (rep.get("stage3a_firewall") or {}).get("matrix_rows", []):
                if mr.get("mean_top1_ece") is not None:
                    expected_ece_by_fv[(str(mr["family"]), str(mr["variant"]))] = float(mr["mean_top1_ece"])

        if expected_ece_by_fv:
            # Extract Panel A1 bar value labels (3-decimal floats inside axes_1, excluding axis ticks)
            a1_labels: List[str] = []
            for g_chain, txt in d4["grouped_texts"]:
                if any(g.startswith("ytick_") or g.startswith("xtick_") for g in g_chain):
                    continue
                if "axes_1" in g_chain and re.fullmatch(r"\d+\.\d{3}", txt):
                    a1_labels.append(txt)
            if not a1_labels:
                # Fallback for simplified SVGs without matplotlib axes_1 group IDs
                a1_labels = [t for t in d4["all_texts"] if re.fullmatch(r"\d+\.\d{3}", t)]

            ordered_fams = [
                f for f in ALL_FAMILIES if (f, "candid_firewall") in expected_ece_by_fv or (f, "wo_stop_grad") in expected_ece_by_fv
            ]
            expected_slots: List[Tuple[str, str, str]] = []
            for var in ("candid_firewall", "wo_stop_grad"):
                for fam in ordered_fams:
                    if (fam, var) in expected_ece_by_fv:
                        expected_slots.append((fam, var, f"{expected_ece_by_fv[(fam, var)]:.3f}"))

            mismatches: List[str] = []
            if len(a1_labels) == len(expected_slots):
                for (fam, var, exp_str), obs_str in zip(expected_slots, a1_labels):
                    if obs_str != exp_str:
                        mismatches.append(f"{fam}/{var}: expected {exp_str} got {obs_str}")
            else:
                remaining = list(a1_labels)
                for fam, var, exp_str in expected_slots:
                    if exp_str in remaining:
                        remaining.remove(exp_str)
                    else:
                        mismatches.append(f"{fam}/{var}: expected {exp_str} missing from Panel A1 {a1_labels}")

            receipt.record(
                "svg_figures",
                "fig4_panel_a1_unrounded_ece_parity",
                len(mismatches) == 0,
                expected=[s for _, _, s in expected_slots],
                observed=a1_labels,
                detail="; ".join(mismatches[:8]),
            )
    else:
        receipt.record("svg_figures", "fig4_svg_present", False, expected="fig4*.svg", observed="missing")

    # Fig 5 Panel A ("vs." AR Bo8 qualifier + JSON delta parity) & Panel B (y-axis <= 1.0)
    if svgs[5] is not None:
        d5 = extract_svg_text_nodes(svgs[5])
        a_blocks = d5["axes_blocks"].get("axes_1") or d5["text_blocks"]
        gap_blocks = [b for b in a_blocks if "H2 gap" in b or "AR Bo8" in b]

        # Check "vs." + "AR Bo8" qualifier
        has_vs_ar_bo8 = any(("vs." in b and "AR Bo8" in b) for b in gap_blocks)
        all_gaps_qualified = bool(gap_blocks) and all(
            ("vs." in b and "AR Bo8" in b) for b in gap_blocks if "H2 gap" in b
        )
        receipt.record(
            "svg_figures",
            "fig5_panel_a_vs_ar_bo8_qualifier",
            has_vs_ar_bo8 and all_gaps_qualified,
            expected="H2 gap callouts include 'vs.' and 'AR Bo8'",
            observed=gap_blocks,
        )

        # Cross-check Fig 5A H2 gap deltas against disk Dream + Qwen JSONs
        qwen_sum = load_json_optional("results/phase2/stage1_vllm/qwen25_vllm_eval_summary.json", repo_root=repo_root)
        dream_sum = load_json_optional("results/phase2/stage1/summary_dream_base_s0.json", repo_root=repo_root)
        expected_gaps: Dict[str, Dict[str, float]] = {}
        for fam in ("humaneval", "cruxeval"):
            # Dream T=8 R@8 from JSONL (preferred) or summary
            d_r8: Optional[float] = None
            d_jp = repo_root / f"results/phase2/stage1/dream_base_{fam}_eval_T8_d5p4_s0.jsonl"
            if d_jp.is_file():
                d_rows = [json.loads(ln) for ln in d_jp.read_text(encoding="utf-8").splitlines() if ln.strip()]
                if d_rows:
                    d_r8 = sum(int(bool(r.get("hit_at_8"))) for r in d_rows) / len(d_rows)
            elif dream_sum and isinstance(dream_sum.get("rollouts"), dict):
                dr = dream_sum["rollouts"].get(f"{fam}_T8_d5p4_s0")
                if isinstance(dr, dict) and dr.get("R@8") is not None:
                    d_r8 = float(dr["R@8"])

            # Qwen multi-seed mean and s0 R@8
            q_mean: Optional[float] = None
            q_s0: Optional[float] = None
            if qwen_sum and isinstance(qwen_sum.get("rollouts"), dict):
                q_recs = [
                    r for r in qwen_sum["rollouts"].values()
                    if isinstance(r, dict) and r.get("family") == fam and r.get("R@8") is not None
                ]
                if q_recs:
                    q_mean = statistics.mean(float(r["R@8"]) for r in q_recs)
                s0_rec = qwen_sum["rollouts"].get(f"{fam}_s0")
                if isinstance(s0_rec, dict) and s0_rec.get("R@8") is not None:
                    q_s0 = float(s0_rec["R@8"])

            if d_r8 is not None and (q_mean is not None or q_s0 is not None):
                expected_gaps[fam] = {}
                if q_mean is not None:
                    expected_gaps[fam]["multi_seed"] = 100.0 * (d_r8 - q_mean)
                if q_s0 is not None:
                    expected_gaps[fam]["s0"] = 100.0 * (d_r8 - q_s0)

        h2_gap_blocks = [b for b in gap_blocks if "H2 gap" in b]
        if expected_gaps and h2_gap_blocks:
            gap_mismatches: List[str] = []
            for blk in h2_gap_blocks:
                m_val = re.search(r"H2 gap:\s*([-+\u2212]?\d+(?:\.\d+)?)\s*pp", blk)
                if not m_val:
                    gap_mismatches.append(f"unparseable gap callout: {blk!r}")
                    continue
                obs_pp = float(_norm_minus(m_val.group(1)))
                uses_multiseed = bool(re.search(r"\b\d+s\s+AR\s+Bo8\b", blk))
                mode = "multi_seed" if uses_multiseed else "s0"
                # Match against closest expected family delta under the stated comparison mode
                cand_deltas = [
                    (fam, dmap[mode]) for fam, dmap in expected_gaps.items() if mode in dmap
                ]
                if not cand_deltas:
                    cand_deltas = [
                        (fam, next(iter(dmap.values()))) for fam, dmap in expected_gaps.items() if dmap
                    ]
                best_fam, best_exp = min(cand_deltas, key=lambda kv: abs(kv[1] - obs_pp))
                if abs(obs_pp - best_exp) > 0.06:
                    gap_mismatches.append(
                        f"{blk!r} -> obs={obs_pp:+.2f}pp vs {best_fam}({mode})={best_exp:+.2f}pp"
                    )
            receipt.record(
                "svg_figures",
                "fig5_panel_a_h2_gap_matches_json",
                len(gap_mismatches) == 0,
                expected={k: {m: round(v, 2) for m, v in dm.items()} for k, dm in expected_gaps.items()},
                observed=h2_gap_blocks,
                detail="; ".join(gap_mismatches),
            )

        # Fig 5 Panel B: probability y-axis must contain NO tick > 1.0
        bad_prob_ticks: List[str] = []
        prob_axes_checked = 0
        for axis_gid, info in sorted(d5["axis_groups"].items()):
            yticks = info.get("yticks") or []
            if not yticks:
                continue
            lbl = " ".join(info.get("labels") or []).lower()
            # Skip right-hand entropy axis (nats can validly exceed 1.0)
            if "entropy" in lbl or "nats" in lbl:
                continue
            # Check Panel B probability axis (or any non-entropy y-axis on axes_2 or Rolling/R@8/pass@1)
            if info.get("axes_id") == "axes_2" or any(k in lbl for k in ("rolling", "r@8", "pass@1", "metric")):
                prob_axes_checked += 1
                for t in yticks:
                    vals = extract_floats(t)
                    for v in vals:
                        if v > 1.0 + 1e-9:
                            bad_prob_ticks.append(f"{axis_gid}:{t}")
        # Fallback if a minimal test SVG uses generic <g id="ytick_*"> without matplotlib.axis_* wrappers
        if prob_axes_checked == 0:
            generic_yticks = [
                txt
                for g_chain, txt in d5["grouped_texts"]
                if any(g.startswith("ytick_") for g in g_chain)
                and not any("entropy" in g.lower() for g in g_chain)
            ]
            if generic_yticks:
                prob_axes_checked = 1
                for t in generic_yticks:
                    for v in extract_floats(t):
                        if v > 1.0 + 1e-9:
                            bad_prob_ticks.append(f"ytick:{t}")

        receipt.record(
            "svg_figures",
            "fig5_panel_b_prob_yaxis_le_1",
            prob_axes_checked > 0 and len(bad_prob_ticks) == 0,
            expected="all Panel B probability y-ticks <= 1.0",
            observed=f"axes_checked={prob_axes_checked}, violations={bad_prob_ticks}",
        )
    else:
        receipt.record("svg_figures", "fig5_svg_present", False, expected="fig5*.svg", observed="missing")


# ------------------------------------------------------------------ 6. Stage 0..3 Numerical Parity Audits
def verify_stage0_smoke(
    receipt: AuditReceipt,
    paper_txt: str,
    readme_txt: str,
    *,
    repo_root: Path = REPO_ROOT,
) -> None:
    smoke = load_json("results/phase2/stage0/smoke/stage0_smoke_report.json", repo_root=repo_root)
    manifest = load_json("results/phase2/stage0/smoke/manifest.json", repo_root=repo_root)
    checks = smoke["checks"]

    expected_passed = bool(smoke["smoke_passed"])
    receipt.record(
        "stage0_smoke",
        "smoke_passed_true_on_disk",
        expected_passed is True,
        expected=True,
        observed=expected_passed,
    )

    wall_s = float(manifest["wall_seconds"])
    for doc_name, txt in [("paper", paper_txt), ("readme", readme_txt)]:
        ok, obs = approx_in_text(txt, r"(\d+\.\d+)s", wall_s, tol=0.1)
        receipt.record(
            "stage0_smoke",
            f"{doc_name}_smoke_wall_seconds",
            ok,
            expected=round(wall_s, 1),
            observed=obs,
        )

    raw_n = int(checks["mbpp_dedup"]["raw_total"])
    clean_n = int(checks["mbpp_dedup"]["clean_total"])
    rem_n = int(checks["mbpp_dedup"]["removed_total"])
    for doc_name, txt in [("paper", paper_txt), ("readme", readme_txt)]:
        ok = (f"{raw_n} -> {clean_n}" in txt) and (str(rem_n) in txt)
        receipt.record(
            "stage0_smoke",
            f"{doc_name}_mbpp_dedup_counts",
            ok,
            expected=f"{raw_n} -> {clean_n} ({rem_n} removed)",
            observed="present" if ok else "missing",
        )

    dream_params = int(checks["dream_p0_1_multibatch"]["params"])
    qwen_params = int(checks["qwen25_7b_parity"]["params"])
    receipt.record(
        "stage0_smoke",
        "dream_qwen_exact_param_parity",
        dream_params == qwen_params and bool(checks["qwen25_7b_parity"]["exact_param_match_to_dream"]),
        expected=dream_params,
        observed=qwen_params,
    )
    param_str = f"{dream_params:,}"
    for doc_name, txt in [("paper", paper_txt), ("readme", readme_txt)]:
        ok = param_str in txt
        receipt.record(
            "stage0_smoke",
            f"{doc_name}_exact_7b_param_count",
            ok,
            expected=param_str,
            observed="present" if ok else "missing",
        )

    lora_vram = float(checks["dream_lora_vram"]["peak_vram_gb"])
    for doc_name, txt in [("paper", paper_txt), ("readme", readme_txt)]:
        ok, obs = approx_in_text(txt, r"(\d+\.\d+)\s*GB", lora_vram, tol=0.01)
        receipt.record(
            "stage0_smoke",
            f"{doc_name}_dream_lora_peak_vram_gb",
            ok,
            expected=lora_vram,
            observed=obs,
        )

    mb_params = int(checks["modernbert_large"]["params"])
    deb_params = int(checks["deberta_nli"]["params"])
    for label, pval in [("modernbert_large", mb_params), ("deberta_nli", deb_params)]:
        s = f"{pval:,}"
        for doc_name, txt in [("paper", paper_txt), ("readme", readme_txt)]:
            ok = s in txt
            receipt.record(
                "stage0_smoke",
                f"{doc_name}_{label}_params",
                ok,
                expected=s,
                observed="present" if ok else "missing",
            )


def verify_stage0_firewall(
    receipt: AuditReceipt,
    paper_txt: str,
    paper_tables: List[Dict[str, Any]],
    readme_txt: str,
    *,
    repo_root: Path = REPO_ROOT,
) -> None:
    s0 = load_json("results/phase2/stage0/firewall/stage0_firewall_summary.json", repo_root=repo_root)
    pt = load_json("results/phase2/stage0/firewall/phrasetable_sst2_s0.json", repo_root=repo_root)
    rep = load_json("results/phase2/phase2_final_report.json", repo_root=repo_root)

    t2 = find_table(paper_tables, "Table 2:")
    receipt.record("stage0_firewall", "paper_table2_found", t2 is not None, expected="Table 2", observed=bool(t2))
    if t2 is None:
        return

    # Verify all closed_results rows in Table 2 (including OS-LTT-1D column)
    for item in s0["closed_results"]:
        fam = item["family"]
        var = item["variant"]
        row = find_row(t2, lambda r, f=fam, v=var: ("0-Closed" in r[0]) and (f in r[0]) and (f"`{v}`" in r[1]))
        receipt.record("stage0_firewall", f"table2_closed_{fam}_{var}_row", row is not None)
        if row is None:
            continue
        metric_checks = [
            ("acc", 5, float(item["accuracy"])),
            ("ece", 6, float(item["ece"])),
            ("brier", 7, float(item["brier"])),
            ("crc10_risk", 8, float(item["os_crc_1d"]["alpha_0.10"]["marginal_selective_risk"])),
            ("crc10_ans", 8, float(item["os_crc_1d"]["alpha_0.10"]["answer_rate"])),
        ]
        if isinstance(item.get("accuracy_ci95"), list) and len(item["accuracy_ci95"]) == 2:
            metric_checks.append(("acc_ci_lo", 5, float(item["accuracy_ci95"][0])))
            metric_checks.append(("acc_ci_hi", 5, float(item["accuracy_ci95"][1])))
        for metric_name, col_idx, val in metric_checks:
            ok, obs = approx_in_cell(row[col_idx], val)
            receipt.record(
                "stage0_firewall",
                f"table2_closed_{fam}_{var}_{metric_name}",
                ok,
                expected=round(val, 4),
                observed=obs,
            )
        # OS-LTT-1D column (col 9) supporting both canonical & legacy keys
        ltt_map = item.get("os_ltt_1d") or item.get("os_ltt_1d_bonf5") or item.get("os_ltt_1d_fst5") or {}
        ltt10 = ltt_map.get("alpha_0.10") if isinstance(ltt_map, dict) else None
        if isinstance(ltt10, dict) and len(row) > 9:
            if _is_nonvacuous_controller(ltt10):
                for mname, k in [("ltt1d_cond_risk", "conditional_selective_risk"), ("ltt1d_ans", "answer_rate")]:
                    if ltt10.get(k) is not None:
                        ok, obs = approx_in_cell(row[9], float(ltt10[k]))
                        receipt.record("stage0_firewall", f"table2_closed_{fam}_{var}_{mname}", ok, expected=round(float(ltt10[k]), 4), observed=obs)
            else:
                ok_vac = ("Vacuous" in row[9]) or ("0.0000" in row[9])
                receipt.record("stage0_firewall", f"table2_closed_{fam}_{var}_ltt1d_vacuous", ok_vac, expected="Vacuous/0.0000", observed=row[9])

    # Verify all PhraseTable sst2 variants in Table 2
    for var, vdata in pt["variants"].items():
        row = find_row(t2, lambda r, v=var: ("0-PhraseTable" in r[0]) and (f"`{v}`" in r[1]))
        receipt.record("stage0_firewall", f"table2_pt_{var}_row", row is not None)
        if row is None:
            continue
        for metric_name, col_idx, val in [
            ("recall", 3, float(vdata["recall"])),
            ("unique", 4, float(vdata["mean_unique_options"])),
            ("acc", 5, float(vdata["accuracy"])),
            ("crc10_risk", 8, float(vdata["os_crc_1d_alpha_0.10"]["marginal_selective_risk"])),
            ("crc10_ans", 8, float(vdata["os_crc_1d_alpha_0.10"]["answer_rate"])),
        ]:
            ok, obs = approx_in_cell(row[col_idx], val)
            receipt.record(
                "stage0_firewall",
                f"table2_pt_{var}_{metric_name}",
                ok,
                expected=round(val, 4),
                observed=obs,
            )

    # Check H1 key deltas & status in both paper and README
    pt_fw = float(pt["variants"]["candid_firewall_k8"]["accuracy"])
    pt_p1d = float(pt["variants"]["phase1_diverse"]["accuracy"])
    pt_k1 = float(pt["variants"]["candid_firewall_k1"]["accuracy"])
    lift_pp = (pt_fw - pt_p1d) * 100.0
    drop_vs_k1 = pt_fw - pt_k1

    arc_fw = next(x["accuracy"] for x in s0["closed_results"] if x["family"] == "arc_challenge" and x["variant"] == "candid_firewall")
    arc_k1 = next(x["accuracy"] for x in s0["closed_results"] if x["family"] == "arc_challenge" and x["variant"] == "k1_baseline")
    arc_lift_pp = (arc_fw - arc_k1) * 100.0

    h1 = rep["hypotheses"]["H1"]
    h1_raw_p = float(h1["raw_p"])
    h1_status = str(h1["status"])

    for doc_name, txt in [("paper", paper_txt), ("readme", readme_txt)]:
        ok_lift, obs_lift = approx_in_text(txt, r"\+(\d+\.\d+)\s*pp", lift_pp, tol=0.05)
        receipt.record("stage0_firewall", f"{doc_name}_pt_lift_over_p1_diverse_pp", ok_lift, expected=round(lift_pp, 2), observed=obs_lift)

        ok_arc, obs_arc = approx_in_text(txt, r"\+(\d+\.\d+)\s*pp", arc_lift_pp, tol=0.05)
        receipt.record("stage0_firewall", f"{doc_name}_arc_closed_lift_pp", ok_arc, expected=round(arc_lift_pp, 2), observed=obs_arc)

        ok_drop, obs_drop = approx_in_text(txt, r"(-0\.\d+)", drop_vs_k1, tol=1e-3)
        receipt.record("stage0_firewall", f"{doc_name}_h1_pt_acc_delta_vs_k1", ok_drop, expected=round(drop_vs_k1, 4), observed=obs_drop)

        ok_p, obs_p = approx_sci_in_text(txt, h1_raw_p)
        ok_status = (h1_status in txt) and ok_p
        receipt.record("stage0_firewall", f"{doc_name}_h1_status_and_raw_p", ok_status, expected=f"{h1_status} & {h1_raw_p:.4e}", observed=f"status_present={h1_status in txt}, obs_p={obs_p}")


_DREAM_ROLLOUT_RE = re.compile(
    r"^(?P<tag>.+)_(?P<fam>sst2|arc_challenge|hellaswag|gsm8k|cruxeval|humaneval)_eval_T(?P<T>\d+)_(?P<d5>d5p4|nod5p4)_s(?P<seed>\d+)\.jsonl$"
)


def verify_stage1(
    receipt: AuditReceipt,
    paper_txt: str,
    paper_tables: List[Dict[str, Any]],
    readme_txt: str,
    *,
    repo_root: Path = REPO_ROOT,
) -> None:
    lat_pt = load_json("results/phase2/stage1/latency_parity_pytorch.json", repo_root=repo_root)
    lat_vl = load_json("results/phase2/stage1_vllm/latency_ceiling_vllm.json", repo_root=repo_root)
    qwen_sum = load_json("results/phase2/stage1_vllm/qwen25_vllm_eval_summary.json", repo_root=repo_root)
    dream_sum_full = load_json("results/phase2/stage1/summary_dream_base_s0.json", repo_root=repo_root)
    dream_sum = dream_sum_full["rollouts"]
    rep = load_json("results/phase2/phase2_final_report.json", repo_root=repo_root)

    t5 = find_table(paper_tables, "Table 5:")
    receipt.record("stage1_h2", "paper_table5_found", t5 is not None)
    if t5 is not None:
        for tok in (64, 256):
            for steps in (4, 8, 16):
                key = f"tok{tok}_T{steps}"
                d = lat_pt["dream_fast_dllm_d5p4"][key]
                spd = float(lat_pt["speedup_vs_pytorch_sdpa_ar"][key]["bs1_speedup_vs_pytorch_ar"])
                row = find_row(
                    t5,
                    lambda r, tk=tok, st=steps: r[0].strip("`") == str(tk)
                    and "Dream-7B" in r[1]
                    and r[3].startswith(f"`{st}`"),
                )
                receipt.record("stage1_h2", f"table5_dream_{key}_row", row is not None)
                if row is None:
                    continue
                for mname, col, val in [
                    ("p50", 4, float(d["bs1_bo8_p50_ms"])),
                    ("p95", 5, float(d["bs1_bo8_p95_ms"])),
                    ("bs32", 6, float(d["bs32_per_query_bo8_ms"])),
                    ("speedup", 7, spd),
                ]:
                    ok, obs = approx_in_cell(row[col], val)
                    receipt.record("stage1_h2", f"table5_dream_{key}_{mname}", ok, expected=val, observed=obs)

            qd = lat_pt["qwen25_pytorch_sdpa_ar"][f"tok{tok}"]
            qrow = find_row(
                t5,
                lambda r, tk=tok: r[0].strip("`") == str(tk)
                and "Qwen2.5-7B" in r[1]
                and "PyTorch-SDPA" in r[2],
            )
            receipt.record("stage1_h2", f"table5_qwen_sdpa_tok{tok}_row", qrow is not None)
            if qrow is not None:
                for mname, col, val in [
                    ("p50", 4, float(qd["bs1_bo8_p50_ms"])),
                    ("p95", 5, float(qd["bs1_bo8_p95_ms"])),
                    ("bs32", 6, float(qd["bs32_per_query_bo8_ms"])),
                ]:
                    ok, obs = approx_in_cell(qrow[col], val)
                    receipt.record("stage1_h2", f"table5_qwen_sdpa_tok{tok}_{mname}", ok, expected=val, observed=obs)

            vd = lat_vl[f"tok{tok}"]
            vrow = find_row(
                t5,
                lambda r, tk=tok: r[0].strip("`") == str(tk)
                and "Qwen2.5-7B" in r[1]
                and "vLLM" in r[2],
            )
            receipt.record("stage1_h2", f"table5_qwen_vllm_tok{tok}_row", vrow is not None)
            if vrow is not None:
                for mname, col, val in [
                    ("p50", 4, float(vd["bs1_bo8_p50_ms"])),
                    ("p95", 5, float(vd["bs1_bo8_p95_ms"])),
                    ("bs32", 6, float(vd["bs32_per_query_bo8_ms"])),
                ]:
                    ok, obs = approx_in_cell(vrow[col], val)
                    receipt.record("stage1_h2", f"table5_qwen_vllm_tok{tok}_{mname}", ok, expected=val, observed=obs)
                # Ensure no bogus cross-SKU speedup ratio appears in col 7
                no_cross_sku = len(extract_floats(vrow[7])) == 0
                receipt.record("stage1_h2", f"table5_qwen_vllm_tok{tok}_no_cross_sku_ratio", no_cross_sku, expected="no numeric cross-SKU ratio", observed=vrow[7])

    # Dynamically discover all Dream eval JSONLs on disk
    s1_dir = repo_root / "results/phase2/stage1"
    dream_specs: List[Tuple[str, int, str, int, str, Optional[str]]] = []
    for jp in sorted(s1_dir.glob("*.jsonl")):
        m = _DREAM_ROLLOUT_RE.match(jp.name)
        if not m:
            continue
        fam = m.group("fam")
        steps = int(m.group("T"))
        d5 = m.group("d5")
        seed = int(m.group("seed"))
        sum_key = f"{fam}_T{steps}_{d5}_s{seed}"
        dream_specs.append((fam, steps, d5, seed, f"results/phase2/stage1/{jp.name}", sum_key if sum_key in dream_sum else None))

    dream_metrics: Dict[Tuple[str, int, str, int], Dict[str, float]] = {}
    for fam, steps, d5, seed, rel_jp, sum_key in dream_specs:
        recs = load_jsonl(rel_jp, repo_root=repo_root)
        n = len(recs)
        r8 = sum(int(bool(r.get("hit_at_8"))) for r in recs) / n
        c1 = sum(int(bool(r.get("hit_at_1_conf"))) for r in recs) / n
        m1 = sum(int(bool(r.get("hit_at_1_maj"))) for r in recs) / n
        uniq = sum(float(r.get("unique_extracted", 1)) for r in recs) / n
        dream_metrics[(fam, steps, d5, seed)] = {"n": float(n), "r8": r8, "c1": c1, "m1": m1, "uniq": uniq}
        if sum_key is not None:
            sd = dream_sum[sum_key]
            receipt.record(
                "stage1_h2",
                f"dream_jsonl_matches_summary_{sum_key}",
                abs(r8 - float(sd["R@8"])) <= TOL and n == int(sd["n_completed"]),
                expected=f"n={sd['n_completed']}, R@8={sd['R@8']}",
                observed=f"n={n}, R@8={r8:.4f}",
            )

    t6 = find_table(paper_tables, "Table 6:")
    receipt.record("stage1_h2", "paper_table6_found", t6 is not None)
    rollouts = qwen_sum["rollouts"]

    if t6 is not None:
        expected_total_rows = len(dream_specs) + len(rollouts)
        receipt.record(
            "stage1_h2",
            "table6_row_count_matches_measured_rollouts",
            len(t6["rows"]) == expected_total_rows,
            expected=expected_total_rows,
            observed=len(t6["rows"]),
        )
        for fam, steps, d5, seed, _, sum_key in dream_specs:
            dm = dream_metrics[(fam, steps, d5, seed)]
            row = find_row(
                t6,
                lambda r, f=fam, st=steps, s=seed: f"`{f}`" in r[0]
                and "dream_" in r[1]
                and f"`T={st}`" in r[2]
                and r[3].strip("`") == str(seed),
            )
            receipt.record("stage1_h2", f"table6_dream_{fam}_T{steps}_s{seed}_row", row is not None)
            if row is None:
                continue
            checks_list = [
                ("n", 4, dm["n"]),
                ("R@8", 5, dm["r8"]),
                ("top1_conf", 6, dm["c1"]),
                ("top1_maj", 7, dm["m1"]),
                ("mean_unique", 8, dm["uniq"]),
            ]
            if sum_key is not None and isinstance(dream_sum[sum_key].get("R@8_ci95"), list):
                ci = dream_sum[sum_key]["R@8_ci95"]
                checks_list.append(("ci_low", 5, float(ci[0])))
                checks_list.append(("ci_high", 5, float(ci[1])))
            for mname, col, val in checks_list:
                ok, obs = approx_in_cell(row[col], val)
                receipt.record("stage1_h2", f"table6_dream_{fam}_T{steps}_s{seed}_{mname}", ok, expected=round(val, 4), observed=obs)

        receipt.record(
            "stage1_h2",
            "qwen_summary_has_18_rollouts",
            len(rollouts) == 18,
            expected=18,
            observed=len(rollouts),
        )
        for rkey, rdata in sorted(rollouts.items()):
            fam = str(rdata["family"])
            seed = int(rdata["seed"])
            row = find_row(
                t6,
                lambda r, f=fam, s=seed: f"`{f}`" in r[0]
                and "qwen25_vllm_ar_bo8" in r[1]
                and r[3].strip("`") == str(seed),
            )
            receipt.record("stage1_h2", f"table6_qwen_{rkey}_row", row is not None)
            if row is None:
                continue
            for mname, col, val in [
                ("n", 4, float(rdata["n"])),
                ("R@8", 5, float(rdata["R@8"])),
                ("ci_low", 5, float(rdata["R@8_ci95"][0])),
                ("ci_high", 5, float(rdata["R@8_ci95"][1])),
                ("top1_conf", 6, float(rdata["top1_conf"])),
                ("top1_maj", 7, float(rdata["top1_maj"])),
                ("mean_unique", 8, float(rdata["mean_unique"])),
            ]:
                ok, obs = approx_in_cell(row[col], val)
                receipt.record("stage1_h2", f"table6_qwen_{rkey}_{mname}", ok, expected=round(val, 4), observed=obs)

    # Verify H2 status, raw_p, matched R@8 gap, and Dream T8 vs T4 lift dynamically
    h2_rep = rep["hypotheses"]["H2"]
    h2_status = str(h2_rep["status"])
    h2_raw_p = float(h2_rep["raw_p"])
    receipt.record(
        "stage1_h2",
        "report_h2_killed_and_raw_p_1",
        h2_status == "KILLED" and abs(h2_raw_p - 1.0) <= TOL,
        expected="KILLED & raw_p=1.0",
        observed=f"{h2_status} & raw_p={h2_raw_p}",
    )
    h2_gap = float(rep["stage1_bakeoff_and_latency"]["bootstrap_dream_r8_vs_ar_r8"]["delta"])
    he_t8 = dream_metrics.get(("humaneval", 8, "d5p4", 0))
    he_t4 = dream_metrics.get(("humaneval", 4, "d5p4", 0))
    t8_vs_t4_pp = ((he_t8["r8"] - he_t4["r8"]) * 100.0) if (he_t8 and he_t4) else None

    for doc_name, txt in [("paper", paper_txt), ("readme", readme_txt)]:
        ok_killed = ("H2" in txt) and ("KILLED" in txt) and ("1.0" in txt)
        receipt.record("stage1_h2", f"{doc_name}_h2_killed_status", ok_killed, expected="H2 KILLED raw_p=1.0", observed="present" if ok_killed else "missing")
        ok_gap, obs_gap = approx_in_text(txt, r"(-0\.\d{3,4})", h2_gap)
        receipt.record("stage1_h2", f"{doc_name}_h2_matched_r8_gap", ok_gap, expected=round(h2_gap, 4), observed=obs_gap)
        if t8_vs_t4_pp is not None:
            ok_lift, obs_lift = approx_in_text(txt, r"([+-]?\d+\.\d+)\s*pp", t8_vs_t4_pp, tol=0.05)
            receipt.record("stage1_h2", f"{doc_name}_dream_he_t8_vs_t4_lift_pp", ok_lift, expected=round(t8_vs_t4_pp, 2), observed=obs_lift)

    # README Stage 1 parity + Dream + Qwen checks
    readme_targets: List[Tuple[str, float]] = [
        ("tok256_T4_p50", float(lat_pt["dream_fast_dllm_d5p4"]["tok256_T4"]["bs1_bo8_p50_ms"])),
        ("tok256_qwen_p50", float(lat_pt["qwen25_pytorch_sdpa_ar"]["tok256"]["bs1_bo8_p50_ms"])),
        ("tok256_T4_speedup", float(lat_pt["speedup_vs_pytorch_sdpa_ar"]["tok256_T4"]["bs1_speedup_vs_pytorch_ar"])),
        ("tok64_T4_p50", float(lat_pt["dream_fast_dllm_d5p4"]["tok64_T4"]["bs1_bo8_p50_ms"])),
        ("tok64_qwen_p50", float(lat_pt["qwen25_pytorch_sdpa_ar"]["tok64"]["bs1_bo8_p50_ms"])),
        ("tok64_T4_speedup", float(lat_pt["speedup_vs_pytorch_sdpa_ar"]["tok64_T4"]["bs1_speedup_vs_pytorch_ar"])),
        ("vllm_tok64_p50", float(lat_vl["tok64"]["bs1_bo8_p50_ms"])),
        ("vllm_tok256_p50", float(lat_vl["tok256"]["bs1_bo8_p50_ms"])),
    ]
    if he_t4:
        readme_targets.append(("dream_he_T4_r8", he_t4["r8"]))
    if he_t8:
        readme_targets.append(("dream_he_T8_r8", he_t8["r8"]))
    cx_t8 = dream_metrics.get(("cruxeval", 8, "d5p4", 0))
    if cx_t8:
        readme_targets.append(("dream_crux_T8_r8", cx_t8["r8"]))
    for rk in (
        "sst2_s0", "sst2_s1", "sst2_s2",
        "arc_challenge_s0", "arc_challenge_s2",
        "gsm8k_s0", "gsm8k_s1", "gsm8k_s2",
        "humaneval_s0", "humaneval_s1",
        "cruxeval_s0", "cruxeval_s1", "cruxeval_s2",
    ):
        if rk in rollouts:
            readme_targets.append((f"qwen_{rk}_r8", float(rollouts[rk]["R@8"])))
    if "gsm8k_s0" in rollouts:
        readme_targets.append(("qwen_gsm8k_s0_maj1", float(rollouts["gsm8k_s0"]["top1_maj"])))

    for label, target in readme_targets:
        ok, obs = approx_in_text(readme_txt, r"(\d+\.\d+)", target)
        receipt.record("stage1_h2", f"readme_{label}", ok, expected=round(target, 4), observed=obs)


def verify_stage2_dqo(
    receipt: AuditReceipt,
    paper_txt: str,
    paper_tables: List[Dict[str, Any]],
    readme_txt: str,
    *,
    repo_root: Path = REPO_ROOT,
) -> None:
    dqo = load_json("results/phase2/stage2/stage2_dqo_reward_masked_dqo_s0_summary.json", repo_root=repo_root)
    man = load_json("results/phase2/stage2/manifest.json", repo_root=repo_root)
    tlog = load_jsonl("results/phase2/stage2/train_log_reward_masked_dqo_s0.jsonl", repo_root=repo_root)
    rep = load_json("results/phase2/phase2_final_report.json", repo_root=repo_root)

    dqo_ent = get_dqo_entropy(dqo)
    r8s = [float(r["R@8"]) for r in tlog]
    peak_roll20 = max(sum(r8s[i : i + 20]) / 20.0 for i in range(len(r8s) - 19))
    receipt.record(
        "stage2_h3",
        "dqo_train_log_matches_summary",
        len(tlog) == int(dqo["steps_completed"])
        and abs(sum(r8s[:20]) / 20.0 - float(dqo["mean_R@8_first20"])) <= TOL
        and abs(sum(r8s[-20:]) / 20.0 - float(dqo["mean_R@8_last20"])) <= TOL,
        expected=f"steps={dqo['steps_completed']}, first20={dqo['mean_R@8_first20']}, last20={dqo['mean_R@8_last20']}",
        observed=f"steps={len(tlog)}, first20={sum(r8s[:20])/20.0:.4f}, last20={sum(r8s[-20:])/20.0:.4f}",
    )
    receipt.record(
        "stage2_h3",
        "dqo_zero_humaneval_leak_and_no_collapse",
        int(dqo["pool_meta"]["humaneval_rl_rows"]) == 0 and bool(dqo["entropy_collapsed"]) is False,
        expected="humaneval_rl_rows=0, entropy_collapsed=False",
        observed=f"humaneval_rl_rows={dqo['pool_meta']['humaneval_rl_rows']}, entropy_collapsed={dqo['entropy_collapsed']}",
    )
    h3_status = str(rep["hypotheses"]["H3"]["status"])
    receipt.record(
        "stage2_h3",
        "report_h3_status_valid",
        h3_status in ("PARTIAL", "PASS", "KILLED"),
        expected="PARTIAL | PASS | KILLED",
        observed=h3_status,
    )

    t7 = find_table(paper_tables, "Table 7:")
    receipt.record("stage2_h3", "paper_table7_found", t7 is not None)
    if t7 is not None:
        row = find_row(t7, lambda r: "reward_masked_dqo" in r[0])
        receipt.record("stage2_h3", "table7_reward_masked_dqo_row", row is not None)
        if row is not None:
            dqo_t7_checks = [
                ("mbpp_rl", 1, float(dqo["pool_meta"]["mbpp_rl"])),
                ("mbpp_removed_dedup", 1, float(dqo["pool_meta"]["mbpp_removed_dedup"])),
                ("steps", 2, float(dqo["steps_completed"])),
                ("wall_s", 2, float(man["wall_seconds"])),
                ("peak_vram_gb", 2, float(dqo["peak_vram_gb"])),
                ("r8_first20", 3, float(dqo["mean_R@8_first20"])),
                ("r8_last20", 3, float(dqo["mean_R@8_last20"])),
                ("r8_peak_roll20", 3, peak_roll20),
                ("pass1_first20", 4, float(dqo["mean_pass1_first20"])),
                ("pass1_last20", 4, float(dqo["mean_pass1_last20"])),
            ]
            if dqo_ent is not None:
                dqo_t7_checks.append(("entropy", 5, dqo_ent))
            for mname, col, val in dqo_t7_checks:
                ok, obs = approx_in_cell(row[col], val)
                receipt.record("stage2_h3", f"table7_dqo_{mname}", ok, expected=round(val, 4), observed=obs)

    for doc_name, txt in [("paper", paper_txt), ("readme", readme_txt)]:
        dqo_doc_checks = [
            ("dqo_wall_s", r"(\d+\.\d+)s", float(man["wall_seconds"]), 0.05),
            ("dqo_peak_vram_gb", r"(\d+\.\d+)\s*GB", float(dqo["peak_vram_gb"]), 0.01),
            ("dqo_r8_first20", r"(\d+\.\d{4})", float(dqo["mean_R@8_first20"]), TOL),
            ("dqo_r8_last20", r"(\d+\.\d{4})", float(dqo["mean_R@8_last20"]), TOL),
            ("dqo_r8_peak", r"(\d+\.\d{4})", peak_roll20, TOL),
            ("dqo_pass1_first20", r"(\d+\.\d{4})", float(dqo["mean_pass1_first20"]), TOL),
            ("dqo_pass1_last20", r"(\d+\.\d{4})", float(dqo["mean_pass1_last20"]), TOL),
        ]
        if dqo_ent is not None:
            dqo_doc_checks.append(("dqo_entropy", r"(\d+\.\d{4})", dqo_ent, TOL))
        for label, pat, target, tol in dqo_doc_checks:
            ok, obs = approx_in_text(txt, pat, target, tol=tol)
            receipt.record("stage2_h3", f"{doc_name}_{label}", ok, expected=round(target, 4), observed=obs)
        ok_pool = (
            f"mbpp_rl = {dqo['pool_meta']['mbpp_rl']}" in txt
            or f"mbpp_rl={dqo['pool_meta']['mbpp_rl']}" in txt
        ) and (
            f"mbpp_oof_ver = {dqo['pool_meta']['mbpp_oof_ver']}" in txt
            or f"mbpp_oof_ver={dqo['pool_meta']['mbpp_oof_ver']}" in txt
        ) and (
            f"mbpp_removed_dedup = {dqo['pool_meta']['mbpp_removed_dedup']}" in txt
            or f"mbpp_removed_dedup={dqo['pool_meta']['mbpp_removed_dedup']}" in txt
        ) and (
            "humaneval_rl_rows = 0" in txt or "humaneval_rl_rows=0" in txt
        )
        receipt.record("stage2_h3", f"{doc_name}_dqo_pool_meta", ok_pool, expected="mbpp_rl=707, oof=200, dedup=67, he=0", observed="present" if ok_pool else "missing")

    # Stage 2a matched unmasked_grpo control
    grpo = load_json("results/phase2/stage2_grpo/stage2_dqo_unmasked_grpo_s0_summary.json", repo_root=repo_root)
    grpo_man = load_json("results/phase2/stage2_grpo/manifest.json", repo_root=repo_root)
    grpo_log = load_jsonl("results/phase2/stage2_grpo/train_log_unmasked_grpo_s0.jsonl", repo_root=repo_root)
    grpo_ent = get_dqo_entropy(grpo)
    grpo_r8s = [float(r["R@8"]) for r in grpo_log]
    grpo_p1s = [float(r["pass@1_mean"]) for r in grpo_log]
    receipt.record(
        "stage2_h3",
        "grpo_train_log_matches_summary",
        len(grpo_log) == int(grpo["steps_completed"])
        and abs(sum(grpo_r8s[:20]) / 20.0 - float(grpo["mean_R@8_first20"])) <= TOL
        and abs(sum(grpo_r8s[-20:]) / 20.0 - float(grpo["mean_R@8_last20"])) <= TOL
        and abs(sum(grpo_p1s[:20]) / 20.0 - float(grpo["mean_pass1_first20"])) <= TOL
        and abs(sum(grpo_p1s[-20:]) / 20.0 - float(grpo["mean_pass1_last20"])) <= TOL,
        expected=f"steps={grpo['steps_completed']}, R@8={grpo['mean_R@8_first20']}->{grpo['mean_R@8_last20']}, pass1={grpo['mean_pass1_first20']}->{grpo['mean_pass1_last20']}",
        observed=f"steps={len(grpo_log)}, R@8={sum(grpo_r8s[:20])/20.0:.4f}->{sum(grpo_r8s[-20:])/20.0:.4f}, pass1={sum(grpo_p1s[:20])/20.0:.4f}->{sum(grpo_p1s[-20:])/20.0:.4f}",
    )
    receipt.record(
        "stage2_h3",
        "grpo_zero_humaneval_leak_and_no_collapse",
        int(grpo["pool_meta"]["humaneval_rl_rows"]) == 0 and bool(grpo["entropy_collapsed"]) is False,
        expected="humaneval_rl_rows=0, entropy_collapsed=False",
        observed=f"humaneval_rl_rows={grpo['pool_meta']['humaneval_rl_rows']}, entropy_collapsed={grpo['entropy_collapsed']}",
    )

    if t7 is not None:
        grow = find_row(t7, lambda r: "unmasked_grpo" in r[0])
        receipt.record("stage2_h3", "table7_unmasked_grpo_row", grow is not None)
        if grow is not None:
            grpo_t7_checks = [
                ("mbpp_rl", 1, float(grpo["pool_meta"]["mbpp_rl"])),
                ("mbpp_removed_dedup", 1, float(grpo["pool_meta"]["mbpp_removed_dedup"])),
                ("steps", 2, float(grpo["steps_completed"])),
                ("wall_s", 2, float(grpo_man["wall_seconds"])),
                ("peak_vram_gb", 2, float(grpo["peak_vram_gb"])),
                ("r8_first20", 3, float(grpo["mean_R@8_first20"])),
                ("r8_last20", 3, float(grpo["mean_R@8_last20"])),
                ("pass1_first20", 4, float(grpo["mean_pass1_first20"])),
                ("pass1_last20", 4, float(grpo["mean_pass1_last20"])),
            ]
            if grpo_ent is not None:
                grpo_t7_checks.append(("entropy", 5, grpo_ent))
            for mname, col, val in grpo_t7_checks:
                ok, obs = approx_in_cell(grow[col], val)
                receipt.record("stage2_h3", f"table7_grpo_{mname}", ok, expected=round(val, 4), observed=obs)

    for doc_name, txt in [("paper", paper_txt), ("readme", readme_txt)]:
        grpo_doc_checks = [
            ("grpo_wall_s", r"(\d+\.\d+)s", float(grpo_man["wall_seconds"]), 0.05),
            ("grpo_peak_vram_gb", r"(\d+\.\d+)\s*GB", float(grpo["peak_vram_gb"]), 0.01),
            ("grpo_r8_first20", r"(\d+\.\d{4})", float(grpo["mean_R@8_first20"]), TOL),
            ("grpo_r8_last20", r"(\d+\.\d{4})", float(grpo["mean_R@8_last20"]), TOL),
            ("grpo_pass1_first20", r"(\d+\.\d{4})", float(grpo["mean_pass1_first20"]), TOL),
            ("grpo_pass1_last20", r"(\d+\.\d{4})", float(grpo["mean_pass1_last20"]), TOL),
        ]
        if grpo_ent is not None:
            grpo_doc_checks.append(("grpo_entropy", r"(\d+\.\d{4})", grpo_ent, TOL))
        for label, pat, target, tol in grpo_doc_checks:
            ok, obs = approx_in_text(txt, pat, target, tol=tol)
            receipt.record("stage2_h3", f"{doc_name}_{label}", ok, expected=round(target, 4), observed=obs)

    # Stage 2a held-out eval parity when present in report (stage2_eval / dqo_eval_summaries)
    s2_rep = rep["stage2_dqo_and_genrm"]
    dqo_eval_summaries = s2_rep.get("dqo_eval_summaries") or rep.get("stage2_eval") or []
    if isinstance(dqo_eval_summaries, dict):
        dqo_eval_summaries = [dqo_eval_summaries]
    for idx, ev_s in enumerate(dqo_eval_summaries):
        if not isinstance(ev_s, dict):
            continue
        eval_map = ev_s.get("eval_results") or ev_s.get("rollouts")
        entries: List[Tuple[str, Dict[str, Any]]] = (
            [(str(k), v) for k, v in sorted(eval_map.items()) if isinstance(v, dict)]
            if isinstance(eval_map, dict)
            else [(str(ev_s.get("variant", f"eval_{idx}")), ev_s)]
        )
        for ev_name, ev in entries:
            r8_ev = ev.get("R@8", ev.get("r_at_8"))
            if r8_ev is not None:
                ok_ev, obs_ev = approx_in_text(paper_txt, r"(\d+\.\d{4})", float(r8_ev))
                receipt.record("stage2_h3", f"paper_stage2_heldout_{ev_name}_r8", ok_ev, expected=round(float(r8_ev), 4), observed=obs_ev)

    # Stage 2b strictly OOF 1-token GenRM (supports stage2_genrm and stage2_genrm_eval)
    genrm = load_json("results/phase2/stage2_genrm/stage2_oof_genrm_s0_summary.json", repo_root=repo_root)
    genrm_man = load_json("results/phase2/stage2_genrm/manifest.json", repo_root=repo_root)
    oof_rows = load_jsonl("results/phase2/stage2_genrm/oof_rollouts_s0.jsonl", repo_root=repo_root)

    # Check all genrm_scored JSONLs across stage2_genrm & stage2_genrm_eval against eval_scores
    genrm_eval_scores: Dict[str, Dict[str, Any]] = dict(genrm.get("eval_scores") or {})
    genrm_eval_extra = load_json_optional("results/phase2/stage2_genrm_eval/stage2_oof_genrm_s0_summary.json", repo_root=repo_root)
    if genrm_eval_extra and isinstance(genrm_eval_extra.get("eval_scores"), dict):
        genrm_eval_scores.update(genrm_eval_extra["eval_scores"])

    oof_miss_emp = sum(1 for r in oof_rows if not bool(r.get("hit_at_8"))) / len(oof_rows)
    he_key = "dream_base_humaneval_eval_T8_d5p4_s0.jsonl"
    he_eval = genrm_eval_scores.get(he_key) or next(iter(genrm_eval_scores.values()))

    scored_candidates = [
        repo_root / "results/phase2/stage2_genrm_eval" / f"genrm_scored_{he_key}",
        repo_root / "results/phase2/stage2_genrm" / f"genrm_scored_{he_key}",
    ]
    g_scored_path = next((p for p in scored_candidates if p.is_file()), None)
    if g_scored_path is not None:
        g_scored = [json.loads(ln) for ln in g_scored_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        g_n = len(g_scored)
        g_top1 = sum(int(bool(r["hit_at_1_genrm"])) for r in g_scored) / g_n
        g_maj = sum(int(bool(r["hit_at_1_maj"])) for r in g_scored) / g_n
        g_conf = sum(int(bool(r["hit_at_1_conf"])) for r in g_scored) / g_n
        receipt.record(
            "stage2_h3",
            "genrm_oof_and_eval_jsonls_match_summary",
            len(oof_rows) == int(genrm["n_oof_prompts"])
            and abs(oof_miss_emp - float(genrm["natural_oof_miss_rate"])) <= TOL
            and g_n == int(he_eval["n"])
            and abs(g_top1 - float(he_eval["top1_genrm"])) <= TOL
            and abs(g_maj - float(he_eval["top1_maj"])) <= TOL
            and abs(g_conf - float(he_eval["top1_conf"])) <= TOL,
            expected=f"oof={genrm['n_oof_prompts']} (miss={genrm['natural_oof_miss_rate']}), n={he_eval['n']}, top1={he_eval['top1_genrm']}/{he_eval['top1_maj']}/{he_eval['top1_conf']}",
            observed=f"oof={len(oof_rows)} (miss={oof_miss_emp:.4f}), n={g_n}, top1={g_top1:.4f}/{g_maj:.4f}/{g_conf:.4f}",
        )

    h3_raw_p = float(rep["hypotheses"]["H3"]["raw_p"])
    h3_adj_p = float(rep["hypotheses"]["H3"]["holm"]["adjusted_p"])
    conf_p = float(s2_rep["bootstrap_genrm_vs_conf"]["p_value"])
    genrm_ci_lo, genrm_ci_hi = float(s2_rep["genrm_top1_ci95"][0]), float(s2_rep["genrm_top1_ci95"][1])
    genrm_vram = float(genrm_man["hardware"]["peak_vram_allocated_gb"])
    delta_maj_pp = float(he_eval["delta_genrm_vs_maj"]) * 100.0
    delta_conf_pp = float(s2_rep["bootstrap_genrm_vs_conf"]["delta"]) * 100.0

    # Stage 2b GenRM latency overhead % vs pre-registered < 15% bar
    lat_pt = load_json_optional("results/phase2/stage1/latency_parity_pytorch.json", repo_root=repo_root)
    genrm_ms = float(genrm["genrm_k8_batch_p50_ms"])
    tok64_ms: Optional[float] = None
    if lat_pt:
        t64 = (lat_pt.get("dream_fast_dllm_d5p4") or {}).get("tok64_T8") or {}
        if t64.get("bs1_bo8_p50_ms"):
            tok64_ms = float(t64["bs1_bo8_p50_ms"])
    ov_rep = s2_rep.get("genrm_latency_overhead")
    if isinstance(ov_rep, dict) and ov_rep.get("primary_overhead_pct") is not None:
        ov_pct = float(ov_rep["primary_overhead_pct"])
        expected_bar_ok = ov_pct < 15.0
        arith_ok = True
        if tok64_ms is not None and ov_rep.get("overhead_pct_vs_tok64_T8") is not None:
            arith_ok = abs(float(ov_rep["overhead_pct_vs_tok64_T8"]) - round(100.0 * genrm_ms / tok64_ms, 2)) <= 0.05
        receipt.record(
            "stage2_h3",
            "genrm_latency_overhead_vs_15pct_bar_consistent",
            arith_ok and (bool(ov_rep.get("meets_lt_15pct_bar")) == expected_bar_ok),
            expected=f"overhead_pct={ov_pct:.2f}%, meets_lt_15pct_bar={expected_bar_ok}",
            observed=f"overhead_pct={ov_rep.get('primary_overhead_pct')}, meets={ov_rep.get('meets_lt_15pct_bar')}",
        )
        if not expected_bar_ok:
            false_claim = bool(
                re.search(
                    r"(?:genrm|a100\s+bf16)[^\n.]{0,90}(?:met|meets|satisfies|passed|passes|below)\s+(?:the\s+)?(?:at\s+\d+\.\d+%|<\s*15%)",
                    paper_txt + "\n" + readme_txt,
                    re.IGNORECASE,
                )
            )
            receipt.record(
                "stage2_h3",
                "paper_no_false_genrm_lt_15pct_claim",
                not false_claim,
                expected="no claim that GenRM (or A100 BF16) met/passed <15% overhead when matched overhead >= 15%",
                observed="clean" if not false_claim else "contradictory claim present",
            )

    if t7 is not None:
        vrow = find_row(t7, lambda r: "GenRM" in r[0])
        receipt.record("stage2_h3", "table7_genrm_row", vrow is not None)
        if vrow is not None:
            for mname, col, val, tol in [
                ("n_oof_prompts", 1, float(genrm["n_oof_prompts"]), TOL),
                ("n_balanced_pairs", 1, float(genrm["n_balanced_genrm_pairs"]), TOL),
                ("wall_s", 2, float(genrm_man["wall_seconds"]), 0.05),
                ("peak_vram_gb", 2, genrm_vram, 0.01),
                ("k8_batch_p50_ms", 2, genrm_ms, 0.05),
                ("natural_oof_miss_rate", 6, float(genrm["natural_oof_miss_rate"]), TOL),
                ("eval_n", 6, float(he_eval["n"]), TOL),
                ("top1_genrm", 6, float(he_eval["top1_genrm"]), TOL),
                ("ci_low", 6, genrm_ci_lo, TOL),
                ("ci_high", 6, genrm_ci_hi, TOL),
                ("top1_maj", 6, float(he_eval["top1_maj"]), TOL),
                ("top1_conf", 6, float(he_eval["top1_conf"]), TOL),
                ("delta_maj_pp", 6, delta_maj_pp, 0.05),
                ("raw_p", 6, h3_raw_p, TOL),
                ("adj_p", 6, h3_adj_p, TOL),
                ("conf_p", 6, conf_p, TOL),
            ]:
                ok, obs = approx_in_cell(vrow[col], val, tol=tol)
                receipt.record("stage2_h3", f"table7_genrm_{mname}", ok, expected=round(val, 4), observed=obs)

    for doc_name, txt in [("paper", paper_txt), ("readme", readme_txt)]:
        for label, pat, target, tol in [
            ("genrm_wall_s", r"(\d+\.\d+)s", float(genrm_man["wall_seconds"]), 0.05),
            ("genrm_peak_vram_gb", r"(\d+\.\d+)\s*GB", genrm_vram, 0.01),
            ("genrm_n_oof_prompts", r"`?(\d+)`?\s+(?:strictly\s+)?OOF", float(genrm["n_oof_prompts"]), TOL),
            ("genrm_natural_oof_miss_rate", r"(\d+\.\d{4})", float(genrm["natural_oof_miss_rate"]), TOL),
            ("genrm_n_balanced_pairs", r"`?(\d+)`?\s+balanced\s+OOF", float(genrm["n_balanced_genrm_pairs"]), TOL),
            ("genrm_k8_batch_p50_ms", r"(\d+\.\d+)\s*ms", genrm_ms, 0.05),
            ("genrm_eval_n", r"n\s*=\s*(\d+)", float(he_eval["n"]), TOL),
            ("genrm_top1", r"(\d+\.\d{4})", float(he_eval["top1_genrm"]), TOL),
            ("genrm_top1_ci_lo", r"(\d+\.\d{4})", genrm_ci_lo, TOL),
            ("genrm_top1_ci_hi", r"(\d+\.\d{4})", genrm_ci_hi, TOL),
            ("genrm_top1_maj", r"(\d+\.\d{4})", float(he_eval["top1_maj"]), TOL),
            ("genrm_top1_conf", r"(\d+\.\d{4})", float(he_eval["top1_conf"]), TOL),
            ("genrm_delta_maj_pp", r"([+-]?\d+\.\d+)\s*pp", delta_maj_pp, 0.05),
            ("genrm_delta_conf_pp", r"([+-]?\d+\.\d+)\s*pp", delta_conf_pp, 0.05),
            ("genrm_raw_p", r"(\d+\.\d{4})", h3_raw_p, TOL),
            ("genrm_adj_p", r"(\d+\.\d{4})", h3_adj_p, TOL),
            ("genrm_conf_p", r"(\d+\.\d{4})", conf_p, TOL),
        ]:
            ok, obs = approx_in_text(txt, pat, target, tol=tol)
            receipt.record("stage2_h3", f"{doc_name}_{label}", ok, expected=round(target, 4), observed=obs)


def verify_stage3a_and_h4(
    receipt: AuditReceipt,
    paper_txt: str,
    paper_tables: List[Dict[str, Any]],
    readme_txt: str,
    *,
    repo_root: Path = REPO_ROOT,
    allow_pending: bool = False,
) -> None:
    rep = load_json("results/phase2/phase2_final_report.json", repo_root=repo_root)
    s3a = rep["stage3a_firewall"]
    s3dir = repo_root / "results/phase2/stage3/stage3a_firewall"
    cells = sorted(p for p in s3dir.glob("stage3a_*_s*.json") if p.name != "stage3a_summary.json")

    by_fv: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for cp in cells:
        c = json.loads(cp.read_text(encoding="utf-8"))
        by_fv.setdefault((c["family"], c["variant"]), []).append(c)

    # Recompute Top-1 ECE win rate directly from per-cell JSONs
    ece_wins = 0
    for fam in ALL_FAMILIES:
        if (fam, "candid_firewall") in by_fv and (fam, "wo_stop_grad") in by_fv:
            fw_ece = statistics.mean(c["closed_set"]["top1_ece"] for c in by_fv[(fam, "candid_firewall")])
            wo_ece = statistics.mean(c["closed_set"]["top1_ece"] for c in by_fv[(fam, "wo_stop_grad")])
            if fw_ece < wo_ece:
                ece_wins += 1
    expected_ece_wins = int(s3a.get("firewall_lower_ece_families", 5))
    receipt.record("stage3a_h4", "candid_firewall_top1_ece_wins_parity", ece_wins == expected_ece_wins and ece_wins == 5, expected=expected_ece_wins, observed=ece_wins)

    # Check hellaswag s2 optimization variance exact value if present
    hs_s2_path = s3dir / "stage3a_hellaswag_candid_firewall_s2.json"
    if hs_s2_path.is_file():
        hs_s2 = json.loads(hs_s2_path.read_text(encoding="utf-8"))
        hs_s2_acc = float(hs_s2["closed_set"]["accuracy"])
        for doc_name, txt in [("paper", paper_txt), ("readme", readme_txt)]:
            ok, obs = approx_in_text(txt, r"(0\.\d{4})", hs_s2_acc)
            receipt.record("stage3a_h4", f"{doc_name}_hellaswag_s2_acc", ok, expected=round(hs_s2_acc, 4), observed=obs)

    # Expanded Table 3 verification: Acc, Brier, Top-1 ECE, Debiased ECE, Paired Bootstrap Delta/CI, Holm-adj p
    paired_boot = s3a.get("paired_closed_accuracy_bootstrap") or {}
    paired_holm = s3a.get("paired_closed_holm_bonferroni") or {}
    t3 = find_table(paper_tables, "Table 3:")
    receipt.record("stage3a_h4", "paper_table3_found", t3 is not None)
    if t3 is not None:
        for mrow in s3a["matrix_rows"]:
            fam = mrow["family"]
            var = mrow["variant"]
            row = find_row(t3, lambda r, f=fam, v=var: f"`{f}`" in r[0] and f"`{v}`" in r[1])
            receipt.record("stage3a_h4", f"table3_{fam}_{var}_row", row is not None)
            if row is None:
                continue
            t3_checks: List[Tuple[str, int, float]] = [
                ("mean_acc", 2, float(mrow["mean_acc"])),
                ("mean_brier", 3, float(mrow["mean_brier"])),
                ("mean_top1_ece", 4, float(mrow["mean_top1_ece"])),
            ]
            # Recompute debiased_ece directly from per-cell JSONs
            fv_cells = by_fv.get((fam, var), [])
            deb_vals = [float(c["closed_set"]["debiased_ece"]) for c in fv_cells if c.get("closed_set", {}).get("debiased_ece") is not None]
            if deb_vals and len(row) > 5:
                t3_checks.append(("mean_debiased_ece", 5, statistics.mean(deb_vals)))

            if var == "candid_firewall":
                bkey = f"{fam}__candid_firewall_vs_wo_stop_grad"
                bt = paired_boot.get(bkey)
                if isinstance(bt, dict) and len(row) > 6:
                    if bt.get("delta") is not None:
                        t3_checks.append(("boot_delta", 6, float(bt["delta"])))
                    if isinstance(bt.get("ci95"), list) and len(bt["ci95"]) == 2:
                        t3_checks.append(("boot_ci_lo", 6, float(bt["ci95"][0])))
                        t3_checks.append(("boot_ci_hi", 6, float(bt["ci95"][1])))
                hl = paired_holm.get(bkey)
                if isinstance(hl, dict) and hl.get("adjusted_p") is not None and len(row) > 7:
                    t3_checks.append(("holm_adj_p", 7, float(hl["adjusted_p"])))

            for mname, col, val in t3_checks:
                ok, obs = approx_in_cell(row[col], val)
                receipt.record("stage3a_h4", f"table3_{fam}_{var}_{mname}", ok, expected=round(val, 4), observed=obs)

    # Expanded Table 4 verification: AUROC, OS-CRC-1D Full, Null-Only, 1D MaxProb, Closed-CP, OS-LTT-1D/2D & Mean Row
    t4 = find_table(paper_tables, "Table 4:")
    receipt.record("stage3a_h4", "paper_table4_found", t4 is not None)
    if t4 is not None:
        null_risks_all: List[float] = []
        null_ans_all: List[float] = []
        mp_risks_all: List[float] = []
        mp_ans_all: List[float] = []
        cp_risks_all: List[float] = []
        cp_ans_all: List[float] = []

        for mrow in s3a["matrix_rows"]:
            if mrow["variant"] != "candid_firewall":
                continue
            fam = mrow["family"]
            row = find_row(
                t4,
                lambda r, f=fam: r[0].startswith(f"`{f}`") and "wo_stop_grad" not in r[0],
            )
            receipt.record("stage3a_h4", f"table4_{fam}_row", row is not None)
            if row is None:
                continue

            fw_cells = by_fv.get((fam, "candid_firewall"), [])
            a10s = [c["open_set"]["by_alpha"]["alpha_0.10"] for c in fw_cells if "open_set" in c]

            t4_checks: List[Tuple[str, int, float]] = [
                ("os_auroc_full", 1, float(mrow["mean_os_auroc_full"])),
                ("os_auroc_null", 1, float(mrow["mean_os_auroc_null"])),
                ("crc10_risk", 2, float(mrow["crc10_risk"])),
                ("crc10_ans", 2, float(mrow["crc10_ans"])),
                ("closed_cp10_risk", 5, float(mrow["closed_cp10_risk"])),
            ]
            if a10s:
                null_r = statistics.mean(float(a["os_crc_1d_null_only"]["marginal_selective_risk"]) for a in a10s)
                null_a = statistics.mean(float(a["os_crc_1d_null_only"]["answer_rate"]) for a in a10s)
                mp_r = statistics.mean(float(a["baseline_1d_maxprob"]["marginal_selective_risk"]) for a in a10s)
                mp_a = statistics.mean(float(a["baseline_1d_maxprob"]["answer_rate"]) for a in a10s)
                cp_r = statistics.mean(float(a["legacy_closed_split_cp"]["marginal_selective_risk"]) for a in a10s)
                cp_a = statistics.mean(float(a["legacy_closed_split_cp"]["answer_rate"]) for a in a10s)
                null_risks_all.append(null_r)
                null_ans_all.append(null_a)
                mp_risks_all.append(mp_r)
                mp_ans_all.append(mp_a)
                cp_risks_all.append(cp_r)
                cp_ans_all.append(cp_a)

                if len(row) > 3:
                    t4_checks.extend([("null_only_risk", 3, null_r), ("null_only_ans", 3, null_a)])
                if len(row) > 4:
                    t4_checks.extend([("maxprob_risk", 4, mp_r), ("maxprob_ans", 4, mp_a)])
                if len(row) > 5:
                    t4_checks.append(("closed_cp10_ans", 5, cp_a))

                # OS-LTT-1D (Bonf-5 / FST-5) and OS-LTT-2D (non-vacuous conditional risk mean)
                for ltt_name, col_idx, extractor in [
                    ("ltt1d", 6, lambda a: get_ltt1d_entry(a)),
                    ("ltt2d", 7, lambda a: a.get("os_ltt_2d_bonf25") or {}),
                ]:
                    if len(row) <= col_idx:
                        continue
                    ctrls = [extractor(a) for a in a10s]
                    nv_crs = [
                        float(d["conditional_selective_risk"])
                        for d in ctrls
                        if _is_nonvacuous_controller(d) and d.get("conditional_selective_risk") is not None
                    ]
                    ans_vals = [float(d["answer_rate"]) for d in ctrls if d.get("answer_rate") is not None]
                    if nv_crs:
                        t4_checks.append((f"{ltt_name}_cond_risk", col_idx, statistics.mean(nv_crs)))
                        if ans_vals:
                            t4_checks.append((f"{ltt_name}_ans", col_idx, statistics.mean(ans_vals)))
                    else:
                        ok_vac = ("Vacuous" in row[col_idx]) or ("0.0000" in row[col_idx])
                        receipt.record("stage3a_h4", f"table4_{fam}_{ltt_name}_vacuous", ok_vac, expected="Vacuous", observed=row[col_idx])

            for mname, col, val in t4_checks:
                ok, obs = approx_in_cell(row[col], val)
                receipt.record("stage3a_h4", f"table4_{fam}_{mname}", ok, expected=round(val, 4), observed=obs)

        # Also verify any wo_stop_grad comparison rows present in Table 4 (catching vacuous 0/0 averaging)
        for mrow in s3a["matrix_rows"]:
            if mrow["variant"] != "wo_stop_grad":
                continue
            fam = mrow["family"]
            wrow = find_row(
                t4,
                lambda r, f=fam: r[0].startswith(f"`{f}`") and "wo_stop_grad" in r[0],
            )
            if wrow is None:
                continue
            wo_cells = by_fv.get((fam, "wo_stop_grad"), [])
            a10s_wo = [c["open_set"]["by_alpha"]["alpha_0.10"] for c in wo_cells if "open_set" in c]
            w_checks: List[Tuple[str, int, float]] = [
                ("os_auroc_full", 1, float(mrow["mean_os_auroc_full"])),
                ("os_auroc_null", 1, float(mrow["mean_os_auroc_null"])),
                ("crc10_risk", 2, float(mrow["crc10_risk"])),
                ("crc10_ans", 2, float(mrow["crc10_ans"])),
                ("closed_cp10_risk", 5, float(mrow["closed_cp10_risk"])),
            ]
            if a10s_wo:
                for ltt_name, col_idx, extractor in [
                    ("ltt1d", 6, lambda a: get_ltt1d_entry(a)),
                    ("ltt2d", 7, lambda a: a.get("os_ltt_2d_bonf25") or {}),
                ]:
                    if len(wrow) <= col_idx:
                        continue
                    ctrls = [extractor(a) for a in a10s_wo]
                    nv_crs = [
                        float(d["conditional_selective_risk"])
                        for d in ctrls
                        if _is_nonvacuous_controller(d) and d.get("conditional_selective_risk") is not None
                    ]
                    ans_vals = [float(d["answer_rate"]) for d in ctrls if d.get("answer_rate") is not None]
                    if nv_crs:
                        w_checks.append((f"{ltt_name}_nonvac_cond_risk", col_idx, statistics.mean(nv_crs)))
                        if ans_vals:
                            w_checks.append((f"{ltt_name}_ans", col_idx, statistics.mean(ans_vals)))
                    else:
                        ok_vac = ("Vacuous" in wrow[col_idx]) or ("0.0000" in wrow[col_idx])
                        receipt.record("stage3a_h4", f"table4_{fam}_wo_stop_grad_{ltt_name}_vacuous", ok_vac, expected="Vacuous", observed=wrow[col_idx])
            for mname, col, val in w_checks:
                ok, obs = approx_in_cell(wrow[col], val)
                receipt.record("stage3a_h4", f"table4_{fam}_wo_stop_grad_{mname}", ok, expected=round(val, 4), observed=obs)

        # Verify 6-Family Mean summary row in Table 4
        mean_row = find_row(t4, lambda r: "6-Family Mean" in r[0])
        receipt.record("stage3a_h4", "table4_6family_mean_row", mean_row is not None)
        if mean_row is not None:
            mean_checks: List[Tuple[str, int, float, float]] = [
                ("mean_crc10_risk", 2, float(s3a["mean_os_crc_marg_risk_0.10"]), TOL),
                ("mean_ans_gain_pp", 2, float(s3a["mean_answer_rate_gain_vs_maxprob"]) * 100.0, 0.05),
            ]
            if null_risks_all and len(mean_row) > 3:
                mean_checks.extend([
                    ("mean_null_risk", 3, statistics.mean(null_risks_all), TOL),
                    ("mean_null_ans", 3, statistics.mean(null_ans_all), TOL),
                ])
            if mp_risks_all and len(mean_row) > 4:
                mean_checks.extend([
                    ("mean_mp_risk", 4, statistics.mean(mp_risks_all), TOL),
                    ("mean_mp_ans", 4, statistics.mean(mp_ans_all), TOL),
                ])
            if cp_risks_all and len(mean_row) > 5:
                mean_checks.extend([
                    ("mean_cp_risk", 5, statistics.mean(cp_risks_all), TOL),
                    ("mean_cp_ans", 5, statistics.mean(cp_ans_all), TOL),
                ])
            for mname, col, val, tol in mean_checks:
                ok, obs = approx_in_cell(mean_row[col], val, tol=tol)
                receipt.record("stage3a_h4", f"table4_mean_{mname}", ok, expected=round(val, 4), observed=obs)

    # Verify H4_firewall_open_set aggregates (including 5-family constant-K mean when present in report)
    h4_fw = rep["hypotheses"]["H4_firewall_open_set"]
    mean_risk = float(s3a["mean_os_crc_marg_risk_0.10"])
    mean_gain_pp = float(s3a["mean_answer_rate_gain_vs_maxprob"]) * 100.0
    const_k_gain = s3a.get("mean_answer_rate_gain_vs_maxprob_constant_k_5fam")
    holm_rej = int(h4_fw["n_families_holm_rejected"])
    fisher_p = float(h4_fw["raw_p"])

    hs_row = next((m for m in s3a["matrix_rows"] if m["family"] == "hellaswag" and m["variant"] == "candid_firewall"), None)
    hs_crc_risk = float(hs_row["crc10_risk"]) if hs_row and hs_row.get("crc10_risk") is not None else None

    for doc_name, txt in [("paper", paper_txt), ("readme", readme_txt)]:
        ok_r, obs_r = approx_in_text(txt, r"(0\.\d{4})", mean_risk)
        receipt.record("stage3a_h4", f"{doc_name}_h4_mean_marg_risk", ok_r, expected=mean_risk, observed=obs_r)

        ok_g, obs_g = approx_in_text(txt, r"\+(\d+\.\d+)\s*pp", mean_gain_pp, tol=0.05)
        receipt.record("stage3a_h4", f"{doc_name}_h4_mean_ans_gain_pp", ok_g, expected=round(mean_gain_pp, 2), observed=obs_g)

        if const_k_gain is not None and doc_name == "paper":
            ok_ck, obs_ck = approx_in_text(txt, r"\+(\d+\.\d+)\s*pp", float(const_k_gain) * 100.0, tol=0.05)
            receipt.record("stage3a_h4", "paper_h4_constant_k_5fam_gain_pp", ok_ck, expected=round(float(const_k_gain) * 100.0, 2), observed=obs_ck)

        ok_h = f"{holm_rej}/6" in txt
        receipt.record("stage3a_h4", f"{doc_name}_h4_holm_rejected", ok_h, expected=f"{holm_rej}/6", observed="present" if ok_h else "missing")

        ok_p, obs_p = approx_sci_in_text(txt, fisher_p)
        receipt.record("stage3a_h4", f"{doc_name}_h4_fisher_p", ok_p, expected=f"{fisher_p:.2e}", observed=obs_p)

        if hs_crc_risk is not None:
            ok_hs_val, _ = approx_in_text(txt, r"(0\.\d{4})", hs_crc_risk)
            ok_shift = ("train[4500:5000]" in txt) and ("val[8:10042]" in txt) and ok_hs_val
            receipt.record(
                "stage3a_h4",
                f"{doc_name}_h4_hellaswag_non_exchangeable_disclosure",
                ok_shift,
                expected=f"hellaswag train[4500:5000] vs val[8:10042] & {hs_crc_risk:.4f} disclosed",
                observed="present" if ok_shift else "missing",
            )

    h4_status = str(h4_fw.get("status", ""))
    large_cal_viols = h4_fw.get("large_cal_2se_violations")
    receipt.record(
        "stage3a_h4",
        "report_h4_firewall_status_valid",
        h4_status in ("KILLED", "PARTIAL", "PASS"),
        expected="KILLED | PARTIAL | PASS",
        observed=f"{h4_status} (large_cal_2se_violations={large_cal_viols})",
    )

    # Dynamic 4-hypothesis (m=4) Holm-Bonferroni check (recomputed from report raw_p values)
    holm = rep["holm_bonferroni_fwer"]
    receipt.record(
        "holm_m4",
        "report_has_all_4_hypotheses_m4",
        set(holm.keys()) == {"H1", "H2", "H3", "H4"},
        expected=["H1", "H2", "H3", "H4"],
        observed=sorted(holm.keys()),
    )
    raw_p_map = {
        h: float(holm[h]["raw_p"])
        for h in ("H1", "H2", "H3", "H4")
        if holm.get(h, {}).get("raw_p") is not None
    }
    expected_adj = compute_holm_bonferroni(raw_p_map)
    adj_matches = all(
        abs(float(holm[h]["adjusted_p"]) - expected_adj[h]) <= max(1e-12, expected_adj[h] * 1e-6)
        for h in raw_p_map
    )
    receipt.record(
        "holm_m4",
        "report_m4_adjusted_p_values_exact",
        adj_matches and len(raw_p_map) == 4,
        expected={h: round(v, 6) if v >= 1e-3 else f"{v:.3e}" for h, v in expected_adj.items()},
        observed={h: round(float(holm[h]["adjusted_p"]), 6) if float(holm[h]["adjusted_p"]) >= 1e-3 else f"{float(holm[h]['adjusted_p']):.3e}" for h in raw_p_map},
    )

    t9 = find_table(paper_tables, "Table 9:")
    receipt.record("holm_m4", "paper_table9_found", t9 is not None)
    if t9 is not None:
        for hid in ("H1", "H2", "H3", "H4"):
            if hid not in raw_p_map:
                continue
            exp_raw = raw_p_map[hid]
            exp_adj = float(holm[hid]["adjusted_p"])
            tol_raw = max(1e-13, exp_raw * 0.02) if exp_raw < 1e-3 else TOL
            tol_adj = max(1e-13, exp_adj * 0.02) if exp_adj < 1e-3 else TOL
            if hid == "H4":
                t9_row = find_row(t9, lambda r: "**H4" in r[0] and "H4_generative_open_set" not in r[0])
                # If Stage 3b is now primary H4, prefer row matching evidence_source
                if rep["hypotheses"]["H4"].get("evidence_source") == "stage3b_generative":
                    gen_row = find_row(t9, lambda r: "**H4" in r[0] and "H4_generative_open_set" in r[0])
                    if gen_row is not None:
                        t9_row = gen_row
            else:
                t9_row = find_row(t9, lambda r, h=hid: f"**{h}**" in r[0])
            receipt.record("holm_m4", f"table9_{hid}_row", t9_row is not None)
            if t9_row is not None:
                ok_raw, obs_raw = approx_in_cell(t9_row[4], exp_raw, tol=tol_raw)
                ok_adj, obs_adj = approx_in_cell(t9_row[5], exp_adj, tol=tol_adj)
                receipt.record("holm_m4", f"table9_{hid}_raw_p", ok_raw, expected=exp_raw, observed=obs_raw)
                receipt.record("holm_m4", f"table9_{hid}_adj_p", ok_adj, expected=exp_adj, observed=obs_adj)

    journal_path = repo_root / "journal.md"
    journal_txt = journal_path.read_text(encoding="utf-8") if journal_path.is_file() else ""
    for doc_name, txt in [("paper", paper_txt), ("readme", readme_txt), ("journal", journal_txt)]:
        if not txt:
            continue
        for hid in ("H1", "H2", "H3", "H4"):
            if hid not in raw_p_map:
                continue
            exp_adj = float(holm[hid]["adjusted_p"])
            ok_adj, obs_adj = approx_sci_in_text(txt, exp_adj)
            receipt.record("holm_m4", f"{doc_name}_{hid.lower()}_adj_p", ok_adj, expected=exp_adj, observed=obs_adj)


def verify_stage3bc_and_table8(
    receipt: AuditReceipt,
    paper_txt: str,
    paper_tables: List[Dict[str, Any]],
    *,
    repo_root: Path = REPO_ROOT,
    report: Optional[Dict[str, Any]] = None,
) -> None:
    rep = report if report is not None else load_json("results/phase2/phase2_final_report.json", repo_root=repo_root)
    qwen_sum = load_json_optional("results/phase2/stage1_vllm/qwen25_vllm_eval_summary.json", repo_root=repo_root)
    t8 = find_table(paper_tables, "Table 8:")
    receipt.record("stage3bc_table8", "paper_table8_found", t8 is not None)
    if t8 is None:
        return

    # 1. Verify Qwen 3-seed means in Table 8 across all 6 families
    if qwen_sum and isinstance(qwen_sum.get("rollouts"), dict):
        by_fam: Dict[str, List[Dict[str, Any]]] = {}
        for r in qwen_sum["rollouts"].values():
            if isinstance(r, dict) and "family" in r:
                by_fam.setdefault(str(r["family"]), []).append(r)
        for fam in ALL_FAMILIES:
            recs = by_fam.get(fam, [])
            if not recs:
                continue
            row = find_row(t8, lambda r, f=fam: f"`{f}`" in r[0])
            receipt.record("stage3bc_table8", f"table8_{fam}_row", row is not None)
            if row is None:
                continue
            for mname, key in [("qwen_r8_mean", "R@8"), ("qwen_maj1_mean", "top1_maj"), ("qwen_conf1_mean", "top1_conf")]:
                vals = [float(r[key]) for r in recs if r.get(key) is not None]
                if vals:
                    exp = statistics.mean(vals)
                    ok, obs = approx_in_cell(row[1], exp)
                    receipt.record("stage3bc_table8", f"table8_{fam}_{mname}", ok, expected=round(exp, 4), observed=obs)

    # 2. Verify Stage 3c DeBERTa NLI metrics when present in report
    nli_res = rep.get("stage3_nli") or {}
    if isinstance(nli_res, dict) and nli_res:
        by_fam_sem: Dict[str, List[float]] = {}
        for _, entry in sorted(nli_res.items()):
            if isinstance(entry, dict) and entry.get("R@8_sem") is not None:
                fam = str(entry.get("family", ""))
                by_fam_sem.setdefault(fam, []).append(float(entry["R@8_sem"]))
        for fam, vals in sorted(by_fam_sem.items()):
            mean_sem = statistics.mean(vals)
            row = find_row(t8, lambda r, f=fam: f"`{f}`" in r[0])
            if row is not None and len(row) > 4:
                ok_tbl, obs_tbl = approx_in_cell(row[4], mean_sem)
                ok_txt, obs_txt = approx_in_text(paper_txt, r"(\d+\.\d{4})", mean_sem)
                receipt.record(
                    "stage3bc_table8",
                    f"table8_stage3c_nli_{fam}_r8_sem",
                    ok_tbl or ok_txt,
                    expected=round(mean_sem, 4),
                    observed=obs_tbl if ok_tbl else obs_txt,
                )

    nli_audits = rep.get("stage3_nli_audits") or {}
    if isinstance(nli_audits, dict) and nli_audits:
        total_audit_items = sum(int(v.get("n_items", 0)) for v in nli_audits.values() if isinstance(v, dict))
        receipt.record(
            "stage3bc_table8",
            "stage3c_nli_audit_items_nonzero",
            total_audit_items > 0,
            expected=">0 NLI audit items",
            observed=total_audit_items,
        )

    # 3. Verify Stage 3b generative open-set calibration when measured
    s3_cal = rep.get("stage3_calibration") or rep.get("calibration_by_family") or {}
    s3b_entries = {
        fam: entry
        for fam, entry in s3_cal.items()
        if isinstance(entry, dict) and str(entry.get("source", "")) == "stage3b_generative"
    }
    if s3b_entries:
        for fam, entry in sorted(s3b_entries.items()):
            row = find_row(t8, lambda r, f=fam: f"`{f}`" in r[0])
            crc10 = entry.get("os_crc_1d_alpha_0.10") or {}
            ltt10 = get_family_ltt1d(entry)
            if row is not None and len(row) > 3:
                for mname, src, key in [
                    ("s3b_crc10_risk", crc10, "marginal_selective_risk"),
                    ("s3b_crc10_cond_risk", crc10, "conditional_selective_risk"),
                    ("s3b_crc10_ans", crc10, "answer_rate"),
                    ("s3b_miss_auroc", crc10, "miss_detection_auroc"),
                ]:
                    if src.get(key) is not None:
                        val = float(src[key])
                        ok, obs = approx_in_cell(row[3], val)
                        if not ok:
                            ok, obs = approx_in_text(paper_txt, r"(\d+\.\d{4})", val)
                        receipt.record("stage3bc_table8", f"table8_{fam}_{mname}", ok, expected=round(val, 4), observed=obs)
                if _is_nonvacuous_controller(ltt10) and ltt10.get("conditional_selective_risk") is not None:
                    val = float(ltt10["conditional_selective_risk"])
                    ok, obs = approx_in_cell(row[3], val)
                    if not ok:
                        ok, obs = approx_in_text(paper_txt, r"(\d+\.\d{4})", val)
                    receipt.record("stage3bc_table8", f"table8_{fam}_s3b_ltt1d_cond_risk", ok, expected=round(val, 4), observed=obs)
                ltt20 = entry.get("os_ltt_2d_alpha_0.10") or entry.get("os_ltt_2d_bonf25_alpha_0.10") or {}
                if _is_nonvacuous_controller(ltt20) and ltt20.get("conditional_selective_risk") is not None:
                    val = float(ltt20["conditional_selective_risk"])
                    ok, obs = approx_in_cell(row[3], val)
                    if not ok:
                        ok, obs = approx_in_text(paper_txt, r"(\d+\.\d{4})", val)
                    receipt.record("stage3bc_table8", f"table8_{fam}_s3b_ltt2d_cond_risk", ok, expected=round(val, 4), observed=obs)


# ------------------------------------------------------------------ 6b. Calibration, Provenance & Schema Guards
_CPU_EXEMPT_MANIFEST_RELS = {
    "results/phase2/manifest.json",
    "results/phase2/stage3/manifest.json",
}


def verify_calibration_and_provenance_guards(
    receipt: AuditReceipt,
    paper_txt: str,
    readme_txt: str,
    *,
    repo_root: Path = REPO_ROOT,
) -> None:
    """Automated calibration, provenance, and schema guards:
    1. Reject cross-SKU GenRM overhead percentages (3.98% / 3.43%) and false A100 pass flags.
    2. Reject Stage 3b consensus-probability inversion or high-accuracy Brier/ECE collapse.
    3. Reject null/unknown DQO held-out eval rows, n_eval_pooled header drift, or 0.0000
       vacuous LTT conditional risk cells in generated tables.
    4. Enforce Stage 3a paired effective-batch-size parity and paper prose parity (arc_challenge 36/33).
    5. Reject gpu_name == 'cpu' or cuda_available == False in all GPU-stage manifests.
    6. Enforce strict [0.0, 1.0] Theorem 1 unit-interval bounds (zero ev_mp > 1.0 overflow at lam_mp == 1.0).
    7. Enforce Stage 3b r_geo equivalence-class alignment and strict permutation invariance.
    8. Enforce Stage 3b symmetric 1D baseline input parity (unanimous items retain mean_log_conf resolution).
    9. Enforce sku_matched_for_overhead == True iff genrm_eval_sku == ref_gen_sku.
    """
    # Guard 1: Cross-SKU GenRM overhead ban in docs & GenRM summaries
    cross_sku_pat = re.compile(r"\b(?:3\.98|3\.43)\s*%")
    doc_hits: List[str] = []
    for rel in ("paper/candid_phase2.md", "README.md", "docs/novelty-claim.md", "journal.md"):
        p = repo_root / rel
        if p.is_file():
            txt = p.read_text(encoding="utf-8")
            hits = cross_sku_pat.findall(txt)
            if hits:
                doc_hits.append(f"{rel}:{hits}")
    receipt.record(
        "calibration_and_provenance_guards",
        "no_cross_sku_genrm_overhead_in_docs",
        len(doc_hits) == 0,
        expected="0 cross-SKU 3.98%/3.43% GenRM overhead claims in docs",
        observed=len(doc_hits),
        detail="; ".join(doc_hits),
    )

    bad_genrm_summaries: List[str] = []
    sku_match_issues: List[str] = []
    for rel in (
        "results/phase2/stage2_genrm_eval/stage2_oof_genrm_eval_s0_summary.json",
        "results/phase2/stage2_genrm/stage2_oof_genrm_s0_summary.json",
    ):
        gdata = load_json_optional(rel, repo_root=repo_root)
        if not isinstance(gdata, dict):
            continue
        if gdata.get("passes_15pct_overhead_gate_a100_bf16") is True:
            bad_genrm_summaries.append(f"{rel}:passes_15pct_overhead_gate_a100_bf16=True")
        if gdata.get("genrm_overhead_pct_vs_dream_t8_a100") is not None:
            bad_genrm_summaries.append(f"{rel}:genrm_overhead_pct_vs_dream_t8_a100!=None")
        if gdata.get("genrm_overhead_pct_vs_cruxeval_t8_a100") is not None:
            bad_genrm_summaries.append(f"{rel}:genrm_overhead_pct_vs_cruxeval_t8_a100!=None")
        eval_sku = str(gdata.get("genrm_eval_sku") or "").strip()
        eval_scores = gdata.get("eval_scores") if isinstance(gdata.get("eval_scores"), dict) else {}
        for fname, ev in eval_scores.items():
            if not isinstance(ev, dict):
                continue
            if ev.get("sku_matched_for_overhead") is True:
                ref_sku = str(ev.get("ref_gen_sku") or "").strip()
                if (not eval_sku) or (not ref_sku) or (eval_sku != ref_sku):
                    sku_match_issues.append(
                        f"{rel}:{fname}:sku_matched_for_overhead=True with eval_sku={eval_sku!r} != ref_gen_sku={ref_sku!r}"
                    )
    receipt.record(
        "calibration_and_provenance_guards",
        "no_cross_sku_genrm_overhead_in_summaries",
        len(bad_genrm_summaries) == 0,
        expected="0 cross-SKU A100-vs-T4 GenRM overhead ratios in summaries",
        observed=len(bad_genrm_summaries),
        detail="; ".join(bad_genrm_summaries),
    )
    receipt.record(
        "calibration_and_provenance_guards",
        "genrm_sku_matched_flag_strict_sku_equality",
        len(sku_match_issues) == 0,
        expected="sku_matched_for_overhead == True only when genrm_eval_sku == ref_gen_sku",
        observed=len(sku_match_issues),
        detail="; ".join(sku_match_issues),
    )

    # Guard 2, 6, 7, 8: Stage 3b deduplicated probability calibration, unit-interval clamp,
    # r_geo alignment / permutation invariance, and symmetric 1D baseline parity
    s3_dir = repo_root / "results/phase2/stage3"
    cal_files = sorted(p for p in s3_dir.glob("calibration_*.json") if "_s" not in p.stem) if s3_dir.is_dir() else []
    cal_issues: List[str] = []
    unit_interval_issues: List[str] = []
    r_geo_issues: List[str] = []
    sym_baseline_issues: List[str] = []
    for cp in cal_files:
        cdata = json.loads(cp.read_text(encoding="utf-8"))
        fam = str(cdata.get("family", cp.stem))
        mode = cdata.get("prob_aggregation_mode")
        if mode != "normalized_equivalence_class_sum":
            cal_issues.append(f"{fam}:prob_aggregation_mode={mode!r}")
        cm = cdata.get("calibration_metrics") or {}
        corr = cm.get("baseline_maxprob_correct_corr")
        fused_corr = cm.get("fused_score_correct_corr")
        if corr is None or float(corr) < -0.05:
            cal_issues.append(f"{fam}:baseline_maxprob_correct_corr={corr}<-0.05")
        if fused_corr is not None and float(fused_corr) <= 0.0:
            cal_issues.append(f"{fam}:fused_score_correct_corr={fused_corr}<=0")
        a10 = (cdata.get("by_alpha") or {}).get("alpha_0.10") or {}
        acc = (a10.get("os_crc_1d_full") or {}).get("top1_accuracy")
        brier = cm.get("top1_brier")
        ece = cm.get("top1_ece")
        if acc is not None and float(acc) >= 0.75:
            if brier is None or float(brier) > 0.50:
                cal_issues.append(f"{fam}:high_acc({acc:.4f})_brier={brier}>0.50")
            if ece is None or float(ece) > 0.15:
                cal_issues.append(f"{fam}:high_acc({acc:.4f})_ece={ece}>0.15")

        # Guard 6: strict [0.0, 1.0] Theorem 1 unit-interval bound & zero overflow at lam_mp == 1.0
        max_base = cm.get("max_baseline_score_eval")
        if max_base is None or not (0.0 <= float(max_base) <= 1.0):
            unit_interval_issues.append(f"{fam}:max_baseline_score_eval={max_base!r}")
        for ak, aval in (cdata.get("by_alpha") or {}).items():
            mp_d = (aval or {}).get("baseline_1d_maxprob") or {}
            lam_mp = mp_d.get("lambda_hat")
            ans_mp = mp_d.get("answer_rate")
            if lam_mp is not None and float(lam_mp) >= 1.0 and ans_mp is not None and float(ans_mp) > 0.0:
                unit_interval_issues.append(f"{fam}:{ak}:ans_mp={ans_mp}>0_at_lam_mp={lam_mp}")

        # Guard 7: r_geo equivalence-class alignment metadata
        r_geo_mode = cdata.get("r_geo_alignment_mode") or cm.get("r_geo_alignment_mode")
        if r_geo_mode != "equivalence_class_aligned":
            r_geo_issues.append(f"{fam}:r_geo_alignment_mode={r_geo_mode!r}")

        # Guard 8: symmetric 1D baseline metadata when heuristic proxy (has_genrm_logits is False)
        b1d_mode = cdata.get("baseline_1d_mode") or cm.get("baseline_1d_mode")
        if cdata.get("has_genrm_logits") is False and b1d_mode != "symmetric_freq_exp_mean_log_conf":
            sym_baseline_issues.append(f"{fam}:has_genrm_logits=False_with_baseline_1d_mode={b1d_mode!r}")

    # Direct programmatic probes for Guards 6, 7, 8 on live Stage 3b functions
    try:
        _repo_root_path = Path(__file__).resolve().parents[2]
        for _p in (str(_repo_root_path / "src"), str(_repo_root_path)):
            if _p not in sys.path:
                sys.path.insert(0, _p)
        import numpy as _np
        from experiments.phase2.stage3_nli_and_calibration import (
            aggregate_equivalence_class_probs as _agg_eq,
            extract_stage3b_query_features as _ext_q,
        )

        # Probe 6: IEEE-754 unanimous 8-slot scores must strictly satisfy 0.0 <= max_rp <= 1.0
        _u_scores = _np.array([-0.1234567, -0.1234567, -0.1234567, -0.1234567, -0.1234567, -0.1234567, -0.1234567, -0.1234567])
        _p_u, _mrp_u, _ = _agg_eq(["same"] * 8, _u_scores, -2.0, [True] * 8)
        if not (0.0 <= _mrp_u <= 1.0) or float(_np.max(_p_u)) > 1.0:
            unit_interval_issues.append(f"probe:max_rp={_mrp_u!r},max_p={float(_np.max(_p_u))!r}")

        # Probe 7: r_geo & ver_probs permutation invariance ([A,A,A,A,B,B,B,B] vs [A,B,A,B,A,B,A,B])
        _e1 = ["alpha answer"] * 4 + ["beta reply"] * 4
        _e2 = ["alpha answer", "beta reply"] * 4
        _c1 = [-0.20] * 4 + [-0.20] * 4
        _f1 = [True] * 4 + [False] * 4
        _f2 = [True, False] * 4
        _p1, _, _rg1, _b1, _ = _ext_q(_e1, _c1, _f1)
        _p2, _, _rg2, _b2, _ = _ext_q(_e2, _c1, _f2)
        if abs(_rg1 - _rg2) > 1e-12 or not _np.allclose(_p1, _p2, atol=1e-12) or _rg1 >= 0.999:
            r_geo_issues.append(f"probe:perm_mismatch(rg1={_rg1:.6f},rg2={_rg2:.6f})")

        # Probe 8: unanimous 8/8 queries with distinct mean_log_conf retain resolution in symmetric 1D baseline
        _, _, _, _s_hi, _ = _ext_q(["42"] * 8, [-0.05] * 8, [True] * 8)
        _, _, _, _s_lo, _ = _ext_q(["42"] * 8, [-1.20] * 8, [False] * 8)
        if not (0.0 <= _s_lo < _s_hi <= 1.0 and (_s_hi - _s_lo) > 0.30):
            sym_baseline_issues.append(f"probe:unanimous_tie_collapse(s_hi={_s_hi:.4f},s_lo={_s_lo:.4f})")
    except Exception as exc:  # pragma: no cover - defensive
        unit_interval_issues.append(f"probe_import_error:{exc}")

    receipt.record(
        "calibration_and_provenance_guards",
        "stage3b_no_consensus_inversion_or_brier_collapse",
        len(cal_files) > 0 and len(cal_issues) == 0,
        expected=">=1 Stage 3b calibration JSON, fused_corr>0 & baseline_corr>=-0.05, Brier<=0.50 & ECE<=0.15 when acc>=0.75",
        observed=f"checked={len(cal_files)}, issues={len(cal_issues)}",
        detail="; ".join(cal_issues),
    )
    receipt.record(
        "calibration_and_provenance_guards",
        "stage3b_strict_unit_interval_no_lam1_overflow",
        len(cal_files) > 0 and len(unit_interval_issues) == 0,
        expected="0.0 <= max_baseline_score <= 1.0 strictly & 0 answers when lam_mp >= 1.0",
        observed=f"checked={len(cal_files)}, issues={len(unit_interval_issues)}",
        detail="; ".join(unit_interval_issues),
    )
    receipt.record(
        "calibration_and_provenance_guards",
        "stage3b_r_geo_permutation_invariance",
        len(cal_files) > 0 and len(r_geo_issues) == 0,
        expected="equivalence_class_aligned r_geo metadata & exact permutation invariance probe",
        observed=f"checked={len(cal_files)}, issues={len(r_geo_issues)}",
        detail="; ".join(r_geo_issues),
    )
    receipt.record(
        "calibration_and_provenance_guards",
        "stage3b_symmetric_1d_baseline_unanimous_parity",
        len(cal_files) > 0 and len(sym_baseline_issues) == 0,
        expected="symmetric_freq_exp_mean_log_conf on heuristic proxy & unanimous mean_log_conf resolution",
        observed=f"checked={len(cal_files)}, issues={len(sym_baseline_issues)}",
        detail="; ".join(sym_baseline_issues),
    )

    # Guard 3: Generated Markdown table integrity (DQO held-out rows, Stage 3a header, Stage 3b vacuous LTT nulls)
    tbl_dir = repo_root / "results/phase2/tables"
    tbl_issues: List[str] = []
    s2_tbl_p = tbl_dir / "stage2_h3_dqo_genrm.md"
    if s2_tbl_p.is_file():
        s2_txt = s2_tbl_p.read_text(encoding="utf-8")
        if "| null |" in s2_txt or "family=unknown" in s2_txt:
            tbl_issues.append("stage2_h3_dqo_genrm.md contains null/family=unknown")
        if "dqo_heldout_eval" not in s2_txt or "| 168 |" not in s2_txt:
            tbl_issues.append("stage2_h3_dqo_genrm.md missing n=168 dqo_heldout_eval rows")
    s3a_tbl_p = tbl_dir / "stage3a_open_set_calibration.md"
    if s3a_tbl_p.is_file():
        s3a_txt = s3a_tbl_p.read_text(encoding="utf-8")
        if "n_eval_pooled" in s3a_txt:
            tbl_issues.append("stage3a_open_set_calibration.md still contains n_eval_pooled")
        if "| n_eval |" not in s3a_txt:
            tbl_issues.append("stage3a_open_set_calibration.md missing n_eval column")
    s3b_tbl_p = tbl_dir / "stage3_h4_calibration.md"
    if s3b_tbl_p.is_file():
        s3b_txt = s3b_tbl_p.read_text(encoding="utf-8")
        if "os_crc_cond_risk_0.10" not in s3b_txt:
            tbl_issues.append("stage3_h4_calibration.md missing os_crc_cond_risk_0.10 column")
        for tbl in parse_markdown_tables(s3b_txt):
            hdr = tbl["headers"]
            for cr_col, vac_col in [
                ("os_ltt1d_cond_risk_0.10", "os_ltt1d_vacuous"),
                ("os_ltt2d_cond_risk_0.10", "os_ltt2d_vacuous"),
            ]:
                if cr_col in hdr and vac_col in hdr:
                    i_cr, i_vac = hdr.index(cr_col), hdr.index(vac_col)
                    for row in tbl["rows"]:
                        if row[i_vac].strip().lower() == "true" and row[i_cr].strip().lower() != "null":
                            tbl_issues.append(f"stage3_h4_calibration.md:{row[0]}:{cr_col}={row[i_cr]}_when_vacuous")
    receipt.record(
        "calibration_and_provenance_guards",
        "generated_tables_schema_integrity",
        len(tbl_issues) == 0,
        expected="0 null/unknown DQO rows, n_eval header, os_crc_cond_risk_0.10 & null vacuous LTT",
        observed=len(tbl_issues),
        detail="; ".join(tbl_issues),
    )

    # Guard 4: Stage 3a effective batch size (micro_bs * grad_accum) parity & paper prose accuracy
    s3a_dir = repo_root / "results/phase2/stage3/stage3a_firewall"
    ebs_issues: List[str] = []
    if s3a_dir.is_dir():
        by_fs: Dict[Tuple[str, int], Dict[str, int]] = {}
        for cp in sorted(s3a_dir.glob("stage3a_*_s*.json")):
            if cp.name == "stage3a_summary.json":
                continue
            c = json.loads(cp.read_text(encoding="utf-8"))
            hp = c.get("hyperparams") or {}
            mbs = int(hp.get("micro_bs", hp.get("batch_size", 0)))
            ga = int(hp.get("grad_accum", 1))
            by_fs.setdefault((str(c["family"]), int(c.get("seed", 0))), {})[str(c["variant"])] = mbs * ga
        for (fam, seed), vmap in sorted(by_fs.items()):
            if "candid_firewall" in vmap and "wo_stop_grad" in vmap and vmap["candid_firewall"] != vmap["wo_stop_grad"]:
                ebs_issues.append(f"{fam}_s{seed}:ebs_mismatch({vmap})")
        arc_ebs = sorted({v for (f, _), vm in by_fs.items() if f == "arc_challenge" for v in vm.values()})
        if arc_ebs and arc_ebs != [32]:
            if re.search(r"32\s+for\s+the\s+other\s+5\s+families", paper_txt, re.IGNORECASE):
                ebs_issues.append("paper falsely claims '32 for the other 5 families'")
            if not all(str(v) in paper_txt for v in arc_ebs):
                ebs_issues.append(f"paper missing arc_challenge effective batch sizes {arc_ebs}")
    receipt.record(
        "calibration_and_provenance_guards",
        "stage3a_effective_batch_size_prose_parity",
        len(ebs_issues) == 0,
        expected="paired Stage 3a effective_batch_size parity & accurate arc_challenge 36/33 prose",
        observed=len(ebs_issues),
        detail="; ".join(ebs_issues),
    )

    # Guard 5: All GPU-stage manifests carry genuine non-CPU GPU provenance
    res_dir = repo_root / "results/phase2"
    gpu_man_issues: List[str] = []
    gpu_manifests_checked = 0
    if res_dir.is_dir():
        for mp in sorted(res_dir.rglob("manifest.json")):
            rel = mp.relative_to(repo_root).as_posix()
            if rel in _CPU_EXEMPT_MANIFEST_RELS:
                continue
            gpu_manifests_checked += 1
            mdata = json.loads(mp.read_text(encoding="utf-8"))
            hw = mdata.get("hardware") if isinstance(mdata.get("hardware"), dict) else {}
            gname = str(hw.get("gpu_name") or "").strip().lower()
            cuda_ok = hw.get("cuda_available") is True
            if (not cuda_ok) or (gname in ("", "cpu", "none", "unknown")):
                gpu_man_issues.append(f"{rel}:cuda_available={hw.get('cuda_available')},gpu_name={hw.get('gpu_name')!r}")
    receipt.record(
        "calibration_and_provenance_guards",
        "gpu_stage_manifests_non_cpu_provenance",
        gpu_manifests_checked > 0 and len(gpu_man_issues) == 0,
        expected=">=1 GPU-stage manifest checked, 0 CPU/non-CUDA provenance records",
        observed=f"checked={gpu_manifests_checked}, issues={len(gpu_man_issues)}",
        detail="; ".join(gpu_man_issues),
    )


# ------------------------------------------------------------------ 7. References, CITATION.cff ORCID, AI Disclosure & Privacy/Hygiene
def verify_references(receipt: AuditReceipt, paper_txt: str) -> None:
    for arid in ["2611.30406", "2610.34329", "2606.02955", "2611.22576"]:
        ok = arid in paper_txt
        receipt.record("references", f"late2026_arxiv_{arid}", ok, expected=arid, observed="present" if ok else "missing")
    missing_e = [f"E{k}" for k in range(1, 25) if f"[E{k}]" not in paper_txt]
    receipt.record(
        "references",
        "frontier_register_E1_to_E24",
        len(missing_e) == 0,
        expected="E1..E24 all present",
        observed="all present" if not missing_e else f"missing: {missing_e}",
    )


def verify_citation_and_disclosure(
    receipt: AuditReceipt,
    *,
    repo_root: Path = REPO_ROOT,
) -> None:
    cit_path = repo_root / "CITATION.cff"
    if not cit_path.is_file():
        receipt.record("citation_disclosure", "citation_cff_exists", False, expected="CITATION.cff exists", observed="missing")
    else:
        cit_txt = cit_path.read_text(encoding="utf-8")
        exact_fields = [
            ("family_names", r'(?m)^\s*-?\s*family-names:\s*"([^"]+)"', CANONICAL_FAMILY_NAME),
            ("given_names", r'(?m)^\s*given-names:\s*"([^"]+)"', CANONICAL_GIVEN_NAME),
            ("alias", r'(?m)^\s*alias:\s*"([^"]+)"', CANONICAL_ALIAS),
            ("orcid", r'(?m)^\s*orcid:\s*"([^"]+)"', CANONICAL_ORCID_URL),
            ("affiliation", r'(?m)^\s*affiliation:\s*"([^"]+)"', CANONICAL_AFFILIATION),
            ("date_released", r'(?m)^date-released:\s*"([^"]+)"', CANONICAL_DATE_RELEASED),
            ("repository_code", r'(?m)^repository-code:\s*"([^"]+)"', CANONICAL_REPO_URL),
        ]
        for fname, pat, exp_val in exact_fields:
            m = re.search(pat, cit_txt)
            obs_val = m.group(1) if m else None
            receipt.record(
                "citation_disclosure",
                f"citation_cff_{fname}",
                obs_val == exp_val,
                expected=exp_val,
                observed=obs_val,
            )

        pyproj_path = repo_root / "pyproject.toml"
        if pyproj_path.is_file():
            pyproj_txt = pyproj_path.read_text(encoding="utf-8")
            m_py = re.search(r'(?m)^version\s*=\s*"([^"]+)"', pyproj_txt)
            m_cit = re.search(r'(?m)^version:\s*"([^"]+)"', cit_txt)
            py_ver = m_py.group(1) if m_py else None
            cit_ver = m_cit.group(1) if m_cit else None
            receipt.record(
                "citation_disclosure",
                "citation_cff_version_matches_pyproject",
                py_ver is not None and py_ver == cit_ver,
                expected=py_ver,
                observed=cit_ver,
            )

    for rel in ("paper/candid_phase2.md", "README.md"):
        p = repo_root / rel
        has_disc = p.is_file() and (AI_DISCLOSURE_HEADING in p.read_text(encoding="utf-8"))
        receipt.record(
            "citation_disclosure",
            f"{rel}_ai_involvement_disclosure_present",
            has_disc,
            expected=AI_DISCLOSURE_HEADING,
            observed="present" if has_disc else "missing",
        )


def verify_pii_and_hygiene(
    receipt: AuditReceipt,
    *,
    repo_root: Path = REPO_ROOT,
) -> None:
    pii_target_files = [
        "paper/candid_phase2.md",
        "README.md",
        "journal.md",
        "PREREGISTRATION.md",
        "REPRODUCE.md",
        "CITATION.cff",
        "docs/novelty-claim.md",
        "docs/prior-art.md",
        "experiments/phase2/verify_paper_numbers.py",
    ]
    gfm_md_files = [
        "paper/candid_phase2.md",
        "README.md",
        "journal.md",
        "PREREGISTRATION.md",
        "docs/prior-art.md",
        "docs/novelty-claim.md",
    ]

    # Build forbidden regexes via concatenation so this script never embeds forbidden literals
    user_path_re = re.compile(
        r"/" + "Us" + r"ers/|/" + "ho" + r"me/|/" + "var/" + r"folders/"
    )
    harness_re = re.compile(
        r"\." + "co" + r"dex/|colab_" + "lease" + r"\.py|bounded_worker_" + r"report_v1"
    )
    email_re = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
    github_user_re = re.compile(r"git" + r"hub\.com/[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)?")
    token_re = re.compile(
        r"(?:gh" + r"p|gh" + r"o|github_" + r"pat|h" + r"f)_[A-Za-z0-9_]{12,}"
        r"|(?:s" + r"k-)[A-Za-z0-9]{16,}"
        r"|(?:AI" + r"za)[A-Za-z0-9_-]{20,}"
        r"|(?:AK" + r"IA)[0-9A-Z]{16}"
    )

    allowlisted_github = {CANONICAL_REPO_HOST_PATH, CANONICAL_REPO_URL}

    for rel in pii_target_files:
        p = repo_root / rel
        if not p.is_file():
            continue
        txt = p.read_text(encoding="utf-8")
        # Strip allowlisted canonical ORCID URL before scanning (kept explicitly clean)
        scan_txt = txt.replace(CANONICAL_ORCID_URL, "")
        patterns: List[Tuple[str, re.Pattern[str]]] = [
            ("local_user_path", user_path_re),
            ("harness_token", harness_re),
            ("email_address", email_re),
            ("secret_token", token_re),
        ]
        # docs/prior-art.md legitimately cites external third-party GitHub repos
        if rel != "docs/prior-art.md":
            patterns.append(("github_user_url", github_user_re))
        for pname, pat in patterns:
            hits = pat.findall(scan_txt)
            if pname == "github_user_url":
                hits = [h for h in hits if h not in allowlisted_github]
            receipt.record(
                "pii_security",
                f"{rel}_{pname}",
                len(hits) == 0,
                expected=0,
                observed=len(hits),
                detail=str(hits[:5]) if hits else "",
            )

    # All 5 publication figures must exist and be non-empty on disk
    required_figs = [
        "paper/figures/fig1_h1_paradox_resolution.png",
        "paper/figures/fig2_h2_latency_parity.png",
        "paper/figures/fig3_h4_open_set_calibration.png",
        "paper/figures/fig4_stage3a_firewall_ablation.png",
        "paper/figures/fig5_h2_h3_rollouts_and_dqo.png",
    ]
    missing_req_figs = [
        f for f in required_figs
        if not (repo_root / f).is_file() or (repo_root / f).stat().st_size == 0
    ]
    receipt.record(
        "gfm_latex_hygiene",
        "all_5_required_figures_on_disk",
        len(missing_req_figs) == 0,
        expected=5,
        observed=5 - len(missing_req_figs),
        detail=", ".join(missing_req_figs),
    )

    # Static gh-free GFM & LaTeX hygiene across all 6 Markdown docs
    for rel in gfm_md_files:
        p = repo_root / rel
        if not p.is_file():
            continue
        txt = p.read_text(encoding="utf-8")
        lines = txt.splitlines()

        # 1. ZERO $$ display math blocks; require fenced ```math ... ``` blocks instead (GitHub Chromium MathJax P0)
        display_delims = 0
        fenced_math_blocks = 0
        unpadded_fenced_math: List[str] = []
        in_code = False
        in_math_fence = False
        for idx, ln in enumerate(lines):
            s = ln.strip()
            if s.startswith("```"):
                if not in_code:
                    in_code = True
                    if s == "```math" or s.startswith("```math "):
                        in_math_fence = True
                        fenced_math_blocks += 1
                        if idx > 0 and lines[idx - 1].strip() != "":
                            unpadded_fenced_math.append(f"L{idx + 1}:missing_blank_before")
                else:
                    if in_math_fence:
                        if idx + 1 < len(lines) and lines[idx + 1].strip() != "":
                            unpadded_fenced_math.append(f"L{idx + 1}:missing_blank_after")
                        in_math_fence = False
                    in_code = False
                continue
            if not in_code and s == "$$":
                display_delims += 1
        receipt.record(
            "gfm_latex_hygiene",
            f"{rel}_zero_dollar_display_math",
            display_delims == 0 and (not in_math_fence) and len(unpadded_fenced_math) == 0,
            expected="0 $$ display delimiters and balanced/padded ```math blocks",
            observed=f"$$_delims={display_delims}, fenced_math={fenced_math_blocks}, unpadded={len(unpadded_fenced_math)}",
            detail="; ".join(unpadded_fenced_math[:5]),
        )

        # 1b. ZERO \operatorname{...} anywhere (blocked by GitHub MathJax security policy; use \mathrm{...})
        operatorname_hits = re.findall(r"\\operatorname\b", txt)
        receipt.record(
            "gfm_latex_hygiene",
            f"{rel}_zero_operatorname_macro",
            len(operatorname_hits) == 0,
            expected=0,
            observed=len(operatorname_hits),
        )

        # 1c. Strict <= 600 <math-renderer> spans per Markdown file (GitHub Chromium MathJax crash ceiling)
        fenced_math_contents = re.findall(r"(?m)^```math[^\n]*\n(.*?)\n```$", txt, flags=re.DOTALL)
        no_any_code_fence = re.sub(r"```.*?```", "", txt, flags=re.DOTALL)
        bt_math_spans = re.findall(r"\$`[^`\n]+`\$", no_any_code_fence)
        tmp_no_bt = re.sub(r"\$`[^`\n]+`\$", "", no_any_code_fence)
        tmp_no_inline_code = re.sub(r"`[^`\n]+`", "", tmp_no_bt)
        plain_inline_spans = re.findall(r"(?<!\$)\$(?!\$)([^$\n]+?)(?<!\$)\$(?!\$)", tmp_no_inline_code)
        total_math_renderers = len(fenced_math_contents) + len(bt_math_spans) + len(plain_inline_spans) + (display_delims // 2)
        receipt.record(
            "gfm_latex_hygiene",
            f"{rel}_math_renderer_budget_le_600",
            total_math_renderers <= 600,
            expected="<= 600 <math-renderer> spans",
            observed=total_math_renderers,
            detail=f"fenced={len(fenced_math_contents)}, bt_inline={len(bt_math_spans)}, inline={len(plain_inline_spans)}, $$_blocks={display_delims // 2}",
        )

        # 2. No hyphen-prefixed word-$ inline math spans
        hyphen_math: List[str] = []
        in_code = False
        in_display = False
        for idx, ln in enumerate(lines, 1):
            s = ln.strip()
            if s.startswith("```"):
                in_code = not in_code
                continue
            if not in_code and s == "$$":
                in_display = not in_display
                continue
            if in_code or in_display:
                continue
            cleaned = re.sub(r"(?<!\$)`[^`\n]+`(?!\$)", "", ln)
            for m in re.finditer(r"[A-Za-z0-9]+-\$(?:`[^`\n]+`|[^$\n]+)\$", cleaned):
                hyphen_math.append(f"L{idx}:{m.group(0)}")
        receipt.record(
            "gfm_latex_hygiene",
            f"{rel}_no_hyphen_prefixed_math",
            len(hyphen_math) == 0,
            expected=0,
            observed=len(hyphen_math),
            detail="; ".join(hyphen_math[:5]),
        )

        # 3. Unescaped | inside Markdown tables
        bad_pipes: List[str] = []
        for idx, ln in enumerate(lines, 1):
            s = ln.strip()
            if s.startswith("|") and s.endswith("|"):
                for m in re.finditer(r"\$`[^`\n]+`\$|\$[^$\n]+\$", s):
                    inner = m.group(0)
                    if re.search(r"(?<!\\)\|", inner):
                        bad_pipes.append(f"L{idx}:{inner}")
        for tbl in parse_markdown_tables(txt):
            ncols = len(tbl["headers"])
            for r_idx, row in enumerate(tbl["rows"], 1):
                if len(row) != ncols:
                    bad_pipes.append(f"L{tbl['line']}+r{r_idx}:cols={len(row)}!=hdr={ncols}")
        receipt.record(
            "gfm_latex_hygiene",
            f"{rel}_no_unescaped_table_pipes",
            len(bad_pipes) == 0,
            expected=0,
            observed=len(bad_pipes),
            detail="; ".join(bad_pipes[:5]),
        )

        # 4. No % or \% inside math blocks (including fenced ```math blocks)
        pct_in_math: List[str] = []
        for blk in fenced_math_contents:
            if "%" in blk:
                pct_in_math.append(blk.strip()[:60])
        no_code = re.sub(r"```.*?```", "", txt, flags=re.DOTALL)
        for m in re.finditer(r"(?m)^\$\$\n(.*?)\n\$\$$", no_code, flags=re.DOTALL):
            if "%" in m.group(1):
                pct_in_math.append(m.group(1).strip()[:60])
        no_disp = re.sub(r"(?m)^\$\$\n.*?\n\$\$$", "", no_code, flags=re.DOTALL)
        for m in re.finditer(r"\$`([^`\n]+)`\$", no_disp):
            if "%" in m.group(1):
                pct_in_math.append(m.group(0)[:60])
        no_bt_math = re.sub(r"\$`[^`\n]+`\$", "", no_disp)
        no_inline_code = re.sub(r"`[^`\n]+`", "", no_bt_math)
        for m in re.finditer(r"(?<!\$)\$(?!\$)([^$\n]+)\$(?!\$)", no_inline_code):
            if "%" in m.group(1):
                pct_in_math.append(m.group(0)[:60])
        receipt.record(
            "gfm_latex_hygiene",
            f"{rel}_no_percent_in_math",
            len(pct_in_math) == 0,
            expected=0,
            observed=len(pct_in_math),
            detail="; ".join(pct_in_math[:5]),
        )

        # 5. No stray currency $ outside math blocks
        no_math = re.sub(r"(?<!\$)\$(?!\$)[^$\n]+\$(?!\$)", "", no_inline_code)
        stray_dollars = re.findall(r"\$\d+", no_math)
        receipt.record(
            "gfm_latex_hygiene",
            f"{rel}_no_stray_currency_dollars",
            len(stray_dollars) == 0,
            expected=0,
            observed=len(stray_dollars),
            detail=str(stray_dollars[:5]),
        )

        # 6. All local figure image paths & relative markdown links resolve on disk
        base_dir = p.parent
        missing_refs: List[str] = []
        for m in re.finditer(r"!?\[[^\]]*\]\(([^)#]+)(?:#[^)]*)?\)", no_code):
            ref = m.group(1).strip()
            if ref.startswith(("http://", "https://", "mailto:")):
                continue
            target = (base_dir / ref).resolve()
            if not target.exists():
                missing_refs.append(ref)
            elif target.is_file() and target.stat().st_size == 0:
                missing_refs.append(f"{ref}:empty")
        receipt.record(
            "gfm_latex_hygiene",
            f"{rel}_relative_links_and_figures_exist",
            len(missing_refs) == 0,
            expected=0,
            observed=len(missing_refs),
            detail=", ".join(missing_refs[:5]),
        )


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Strict programmatic verifier for CANDID Phase 2 manuscript, figures & artifact integrity."
    )
    ap.add_argument(
        "--allow-pending",
        action="store_true",
        help="Allow [PENDING_LIVE_RUN markers and <36 Stage 3a cells during partial dry runs.",
    )
    ap.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_ROOT,
        help="Repository root directory (default: auto-detected).",
    )
    args = ap.parse_args(argv)
    root = args.repo_root.resolve()

    receipt = AuditReceipt(allow_pending=args.allow_pending)
    paper_txt = (root / "paper/candid_phase2.md").read_text(encoding="utf-8")
    readme_txt = (root / "README.md").read_text(encoding="utf-8")
    paper_tables = parse_markdown_tables(paper_txt)
    report = load_json("results/phase2/phase2_final_report.json", repo_root=root)

    verify_zero_pending_markers(receipt, repo_root=root, allow_pending=args.allow_pending)
    verify_rollout_jsonl_cardinality(receipt, repo_root=root, expected_k=8)
    verify_stage3a_integrity(receipt, repo_root=root, allow_pending=args.allow_pending, report=report)
    verify_novelty_claim_consistency(receipt, repo_root=root, report=report)
    verify_svg_figures(receipt, repo_root=root, report=report)

    verify_stage0_smoke(receipt, paper_txt, readme_txt, repo_root=root)
    verify_stage0_firewall(receipt, paper_txt, paper_tables, readme_txt, repo_root=root)
    verify_stage1(receipt, paper_txt, paper_tables, readme_txt, repo_root=root)
    verify_stage2_dqo(receipt, paper_txt, paper_tables, readme_txt, repo_root=root)
    verify_stage3a_and_h4(receipt, paper_txt, paper_tables, readme_txt, repo_root=root, allow_pending=args.allow_pending)
    verify_stage3bc_and_table8(receipt, paper_txt, paper_tables, repo_root=root, report=report)
    verify_calibration_and_provenance_guards(receipt, paper_txt, readme_txt, repo_root=root)
    verify_references(receipt, paper_txt)
    verify_citation_and_disclosure(receipt, repo_root=root)
    verify_pii_and_hygiene(receipt, repo_root=root)

    out = receipt.summary()
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0 if out["failed_checks"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
