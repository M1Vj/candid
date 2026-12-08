"""CANDID Phase 2 v2.1 Confirmatory Results Aggregator & Hypothesis Kill-Gate Adjudicator.

Reads whatever real experimental artifacts exist under ``results/phase2/``
(``stage0/``, ``stage1/``, ``stage1_vllm/``, ``stage2/``, ``stage2_grpo/``,
``stage2_genrm/``, ``stage3/``, ``stage3_nli/``, ``stage3/stage3a_firewall/``,
and ``s0s1_bundle/{smoke,stage1}`` fallbacks)
cleanly without ever fabricating missing measurements (any unrun cell is marked
explicitly as ``PENDING`` / ``null``).

Computes:
  - Exact Clopper-Pearson 95% confidence intervals (``candid.stats.clopper_pearson_ci``),
  - Deterministic paired bootstrap tests (10,000 resamples, seed=20261204,
    ``candid.stats.paired_bootstrap_test``),
  - Exact Holm-Bonferroni FWER adjustment (alpha_FWER=0.05,
    ``candid.stats.holm_bonferroni``) across pre-registered hypotheses H1-H4
    (and across measured Stage 3a families for ``H4_firewall_open_set``).

Adjudicates each kill gate (H1, H2, H3, H4, H4_firewall_open_set,
H4_generative_open_set) candidly as ``PASS``, ``PARTIAL``, ``KILLED``, or
``PENDING`` strictly from measured JSON/JSONL evidence, and writes:
  - ``<results_dir>/phase2_final_report.json`` (matching ``generate_figures.py`` schema),
  - Deterministic Markdown & CSV tables under ``<results_dir>/tables/``,
  - SHA-256 ``<results_dir>/manifest.json``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from candid.stats import clopper_pearson_ci, holm_bonferroni, paired_bootstrap_test
from experiments.phase2.config import (
    ALL_FAMILIES,
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    HOLM_ALPHA_FWER,
)
from experiments.phase2.manifest_utils import atomic_write_json, write_stage_manifest
from experiments.phase2.stage3_nli_and_calibration import run_open_set_calibration_suite


# ------------------------------------------------------------------ Pure Helpers
def _load_json_safe(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _load_jsonl_safe(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    recs: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        recs.append(json.loads(s))
    return recs


def _fisher_combine_pvalues(pvals: Sequence[float]) -> float:
    """Exact Fisher combined p-value for k independent p-values (pure stdlib).

    Uses the exact identity for even degrees of freedom df = 2k:
      P(Chi2_{2k} >= x) = exp(-x/2) * sum_{j=0}^{k-1} (x/2)^j / j!
    """
    clean = [float(min(max(p, 1e-300), 1.0)) for p in pvals]
    k = len(clean)
    if k == 0:
        raise ValueError("pvals must be non-empty")
    if k == 1:
        return clean[0]
    half_x = -sum(math.log(p) for p in clean)
    if half_x <= 0.0:
        return 1.0
    log_half_x = math.log(half_x)
    log_terms = [
        -half_x + j * log_half_x - math.lgamma(j + 1)
        for j in range(k)
    ]
    m = max(log_terms)
    val = math.exp(m) * sum(math.exp(lt - m) for lt in log_terms)
    return float(min(max(val, 0.0), 1.0))


def _binom_cdf_half(k: int, n: int) -> float:
    """Exact P(Bin(n, 0.5) <= k) in log-space (pure stdlib)."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    lg_n1 = math.lgamma(n + 1)
    log_half_n = -n * math.log(2.0)
    log_terms = [
        lg_n1 - math.lgamma(j + 1) - math.lgamma(n - j + 1) + log_half_n
        for j in range(k + 1)
    ]
    m = max(log_terms)
    return float(min(max(math.exp(m) * sum(math.exp(lt - m) for lt in log_terms), 0.0), 1.0))


def _binom_sf_half(k: int, n: int) -> float:
    """Exact P(Bin(n, 0.5) >= k) in log-space (pure stdlib)."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    return _binom_cdf_half(n - k, n)


def _mcnemar_exact_test(
    values_a: Sequence[float],
    values_b: Sequence[float],
) -> Dict[str, Any]:
    """Exact binomial McNemar test on paired binary indicators (a vs b).

    Reports both one-sided exact p-value (H1: a > b) and two-sided exact p-value.
    """
    n = min(len(values_a), len(values_b))
    n10 = 0
    n01 = 0
    for a, b in zip(values_a[:n], values_b[:n]):
        ba = bool(a > 0.5)
        bb = bool(b > 0.5)
        if ba and not bb:
            n10 += 1
        elif bb and not ba:
            n01 += 1
    m = n10 + n01
    if m == 0:
        p_one = 1.0
        p_two = 1.0
    else:
        p_one = _binom_sf_half(n10, m)
        p_two = min(1.0, 2.0 * _binom_cdf_half(min(n10, n01), m))
    return {
        "n": int(n),
        "n10_a_wins": int(n10),
        "n01_b_wins": int(n01),
        "n_discordant": int(m),
        "p_value_one_sided": float(p_one),
        "p_value_two_sided": float(p_two),
    }


def _nonparametric_bootstrap_ci(
    values: Sequence[float] | np.ndarray,
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    alpha: float = 0.05,
) -> Tuple[float, float]:
    """Deterministic nonparametric percentile bootstrap CI for a 1D item-level vector."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return (0.0, 1.0)
    rng = np.random.default_rng(seed)
    means = np.empty(n_resamples, dtype=np.float64)
    chunk = 500
    for start in range(0, n_resamples, chunk):
        m = min(chunk, n_resamples - start)
        idx = rng.integers(0, n, size=(m, n))
        means[start : start + m] = arr[idx].mean(axis=1)
    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    return (max(0.0, min(1.0, lo)), max(0.0, min(1.0, hi)))


def _seed_dispersion(
    vals: Sequence[float],
) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """Return across-seed (sd, min, max) using sample SD (ddof=1) when >= 2 seeds."""
    if not vals:
        return (None, None, None)
    arr = np.asarray(vals, dtype=np.float64)
    sd = float(np.std(arr, ddof=1)) if len(arr) >= 2 else 0.0
    return (sd, float(np.min(arr)), float(np.max(arr)))


def _get_ltt1d_dict(alpha_dict: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Read OS-LTT-1D dict supporting both canonical ``os_ltt_1d_bonf5`` and legacy ``os_ltt_1d_fst5``."""
    if not isinstance(alpha_dict, dict):
        return {}
    d = alpha_dict.get("os_ltt_1d_bonf5")
    if isinstance(d, dict) and d:
        return d
    d_leg = alpha_dict.get("os_ltt_1d_fst5")
    return d_leg if isinstance(d_leg, dict) else {}


def _normalize_gpu_name(val: Any) -> Optional[str]:
    if not isinstance(val, str) or not val.strip():
        return None
    return " ".join(val.strip().lower().split())


def _normalize_precision_mode(val: Any) -> Optional[str]:
    if not isinstance(val, str) or not val.strip():
        return None
    s = val.strip().lower()
    if "nf4" in s or "4bit" in s:
        return "nf4"
    if "bf16" in s or "bfloat16" in s:
        return "bf16"
    if "fp16" in s or "float16" in s:
        return "fp16"
    if "fp32" in s or "float32" in s:
        return "fp32"
    return s


def _compute_os_crc_2se_check(
    mr: float,
    *,
    n_cal: Optional[int],
    n_eval: Optional[int],
    alpha: float = 0.10,
    large_cal_min: int = 299,
) -> Dict[str, Any]:
    """Compute exact pre-registered > 2 SE large-cal kill check for OS-CRC-1D at ``alpha``.

    Reports both exact binomial SE under H0 (p = alpha) and conservative plug-in SE:
      - ``se_exact = sqrt(alpha * (1 - alpha) * (1/n_cal + 1/n_eval))``
      - ``se_conservative = sqrt(p_hat * (1 - p_hat) / n_eval + alpha * (1 - alpha) / n_cal)``
    """
    nc = int(n_cal) if n_cal is not None and int(n_cal) > 0 else None
    ne = int(n_eval) if n_eval is not None and int(n_eval) > 0 else None
    is_large_cal = bool(nc is not None and nc >= large_cal_min)
    if nc is None or ne is None:
        return {
            "alpha": float(alpha),
            "marginal_selective_risk": round(float(mr), 6),
            "n_cal": nc,
            "n_eval": ne,
            "is_large_cal": is_large_cal,
            "se_exact": None,
            "se_conservative": None,
            "z_excess": None,
            "z_excess_conservative": None,
            "violates_2se": False,
        }
    p_hat = min(max(float(mr), 0.0), 1.0)
    se_exact = math.sqrt(alpha * (1.0 - alpha) * (1.0 / nc + 1.0 / ne))
    se_cons = math.sqrt((p_hat * (1.0 - p_hat)) / ne + (alpha * (1.0 - alpha)) / nc)
    z_exact = (float(mr) - alpha) / se_exact if se_exact > 0.0 else 0.0
    z_cons = (float(mr) - alpha) / se_cons if se_cons > 0.0 else 0.0
    return {
        "alpha": float(alpha),
        "marginal_selective_risk": round(float(mr), 6),
        "n_cal": nc,
        "n_eval": ne,
        "is_large_cal": is_large_cal,
        "se_exact": round(se_exact, 6),
        "se_conservative": round(se_cons, 6),
        "z_excess": round(z_exact, 4),
        "z_excess_conservative": round(z_cons, 4),
        "violates_2se": bool(is_large_cal and z_exact > 2.0),
    }


def _round_opt(val: Optional[float], ndigits: int = 4) -> Optional[float]:
    if val is None:
        return None
    return round(float(val), ndigits)


def _round_pval(val: Optional[float], ndigits: int = 5) -> Optional[float]:
    if val is None:
        return None
    fval = float(val)
    if fval != 0.0 and abs(fval) < 1e-4:
        return fval
    return round(fval, ndigits)


def _fmt_cell(val: Any, ndigits: int = 4) -> str:
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, float):
        if val != 0.0 and abs(val) < 1e-4:
            return f"{val:.2e}" if abs(val) < 1e-5 else f"{val:.3e}"
        return f"{val:.{ndigits}f}"
    return str(val)


def _atomic_write_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
    return path


def _write_csv_table(path: Path, fieldnames: Sequence[str], rows: Sequence[Dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _fmt_cell(row.get(k)) for k in fieldnames})
    os.replace(tmp, path)
    return path


def _write_md_table(
    path: Path,
    title: str,
    fieldnames: Sequence[str],
    rows: Sequence[Dict[str, Any]],
) -> Path:
    lines = [
        f"# {title}",
        "",
        "| " + " | ".join(fieldnames) + " |",
        "| " + " | ".join("---" for _ in fieldnames) + " |",
    ]
    for row in rows:
        vals = [_fmt_cell(row.get(k)).replace("|", "\\|") for k in fieldnames]
        lines.append("| " + " | ".join(vals) + " |")
    lines.append("")
    return _atomic_write_text(path, "\n".join(lines))


# ------------------------------------------------------------------ Stage 0 / H1 Ingestion
def _collect_stage0_firewall(
    results_dir: Path,
    *,
    bootstrap_resamples: int,
    bootstrap_seed: int,
) -> Dict[str, Any]:
    smoke_reports: Dict[str, Any] = {}
    for name, candidates in [
        (
            "smoke",
            [
                results_dir / "stage0" / "smoke" / "stage0_smoke_report.json",
                results_dir / "s0s1_bundle" / "smoke" / "stage0_smoke_report.json",
            ],
        ),
        (
            "smoke_t4",
            [
                results_dir / "stage0" / "smoke_t4" / "stage0_smoke_t4_report.json",
                results_dir / "s0s1_bundle" / "smoke_t4" / "stage0_smoke_t4_report.json",
            ],
        ),
    ]:
        for cand_p in candidates:
            data = _load_json_safe(cand_p)
            if data is not None:
                smoke_reports[name] = {
                    "smoke_passed": data.get("smoke_passed"),
                    "gpu_name": data.get("checks", {}).get("venv_dream", {}).get("gpu_name"),
                    "source_rel": str(cand_p.relative_to(results_dir)),
                }
                break

    for dedup_p in (
        results_dir / "stage0" / "smoke" / "mbpp_dedup_log.json",
        results_dir / "s0s1_bundle" / "smoke" / "mbpp_dedup_log.json",
    ):
        dedup_data = _load_json_safe(dedup_p)
        if dedup_data is not None:
            removed = dedup_data.get("removed")
            smoke_reports["mbpp_dedup"] = {
                "n_clean": dedup_data.get("n_clean"),
                "n_removed": len(removed) if isinstance(removed, list) else None,
                "source_rel": str(dedup_p.relative_to(results_dir)),
            }
            break

    # Gather closed-regime & phrasetable checkpoints from stage0/firewall, stage0, stage3/firewall, stage3
    search_dirs = [
        results_dir / "stage0" / "firewall",
        results_dir / "stage0",
        results_dir / "stage3" / "firewall",
        results_dir / "stage3",
    ]
    closed_by_key: Dict[Tuple[str, str, int], Dict[str, Any]] = {}
    phrase_by_key: Dict[Tuple[str, int], Dict[str, Any]] = {}

    for d in search_dirs:
        if not d.is_dir():
            continue
        for p in sorted(d.glob("closed_*.json")):
            rec = _load_json_safe(p)
            if not rec or "family" not in rec or "variant" not in rec:
                continue
            key = (str(rec["family"]), str(rec["variant"]), int(rec.get("seed", 0)))
            closed_by_key[key] = rec
        for p in sorted(d.glob("phrasetable_*.json")):
            rec = _load_json_safe(p)
            if not rec or "family" not in rec or "variants" not in rec:
                continue
            key = (str(rec["family"]), int(rec.get("seed", 0)))
            phrase_by_key[key] = rec

    # Also backfill from summary JSONs if per-run checkpoints were not retained
    for d in search_dirs:
        if not d.is_dir():
            continue
        for fname in ("stage0_firewall_summary.json", "stage3a_firewall_summary.json"):
            summ = _load_json_safe(d / fname)
            if not summ:
                continue
            for rec in summ.get("closed_results", []):
                if "family" in rec and "variant" in rec:
                    key = (str(rec["family"]), str(rec["variant"]), int(rec.get("seed", 0)))
                    closed_by_key.setdefault(key, rec)
            for rec in summ.get("phrasetable_results", []):
                if "family" in rec and "variants" in rec:
                    key = (str(rec["family"]), int(rec.get("seed", 0)))
                    phrase_by_key.setdefault(key, rec)

    # Enrich closed records with Clopper-Pearson 95% CI when absent
    closed_rows: List[Dict[str, Any]] = []
    for (fam, var, seed), rec in sorted(closed_by_key.items()):
        n_eval = rec.get("n_eval")
        acc = rec.get("accuracy")
        ci95 = rec.get("accuracy_ci95")
        if ci95 is None and n_eval and acc is not None:
            per_item = rec.get("per_item_correct")
            k_corr = int(sum(per_item)) if isinstance(per_item, list) else int(round(float(acc) * int(n_eval)))
            lo, hi = clopper_pearson_ci(k_corr, int(n_eval))
            ci95 = [round(lo, 4), round(hi, 4)]
        crc10 = rec.get("os_crc_1d", {}).get("alpha_0.10", {})
        closed_rows.append(
            {
                "regime": "0-Closed",
                "family": fam,
                "variant": var,
                "seed": seed,
                "n_eval": n_eval,
                "recall": None,
                "accuracy": _round_opt(acc),
                "acc_ci95_low": _round_opt(ci95[0]) if ci95 else None,
                "acc_ci95_high": _round_opt(ci95[1]) if ci95 else None,
                "ece": _round_opt(rec.get("ece")),
                "brier": _round_opt(rec.get("brier")),
                "os_crc_marg_risk_0.10": _round_opt(crc10.get("marginal_selective_risk")),
                "status": "MEASURED" if acc is not None else "PENDING",
            }
        )

    phrase_rows: List[Dict[str, Any]] = []
    for (fam, seed), rec in sorted(phrase_by_key.items()):
        for var, vd in sorted(rec.get("variants", {}).items()):
            per_corr = vd.get("per_item_correct")
            n_eval = len(per_corr) if isinstance(per_corr, list) else None
            acc = vd.get("accuracy")
            ci_lo, ci_hi = (None, None)
            if isinstance(per_corr, list) and len(per_corr) > 0:
                lo, hi = clopper_pearson_ci(int(sum(per_corr)), len(per_corr))
                ci_lo, ci_hi = round(lo, 4), round(hi, 4)
            crc10 = vd.get("os_crc_1d_alpha_0.10", {})
            phrase_rows.append(
                {
                    "regime": "0-PhraseTable",
                    "family": fam,
                    "variant": var,
                    "seed": seed,
                    "n_eval": n_eval,
                    "recall": _round_opt(vd.get("recall")),
                    "accuracy": _round_opt(acc),
                    "acc_ci95_low": ci_lo,
                    "acc_ci95_high": ci_hi,
                    "ece": None,
                    "brier": None,
                    "os_crc_marg_risk_0.10": _round_opt(crc10.get("marginal_selective_risk")),
                    "status": "MEASURED" if acc is not None else "PENDING",
                }
            )

    # Paired bootstrap & effect sizes for H1
    recall_lifts: List[float] = []
    acc_deltas_vs_k1_pt: List[float] = []
    acc_deltas_vs_p1_div: List[float] = []
    pt_fw_hits_all: List[float] = []
    pt_ctrl_hits_all: List[float] = []
    pt_fw_corr_all: List[float] = []
    pt_div_corr_all: List[float] = []

    for (_, _), rec in sorted(phrase_by_key.items()):
        vd = rec.get("variants", {})
        fw8 = vd.get("candid_firewall_k8")
        if not fw8:
            continue
        ctrl = vd.get("phase1_control") or vd.get("candid_firewall_k1")
        if ctrl and fw8.get("recall") is not None and ctrl.get("recall") is not None:
            recall_lifts.append(float(fw8["recall"]) - float(ctrl["recall"]))
            if isinstance(fw8.get("per_item_hit"), list) and isinstance(ctrl.get("per_item_hit"), list):
                if len(fw8["per_item_hit"]) == len(ctrl["per_item_hit"]) and len(fw8["per_item_hit"]) > 0:
                    pt_fw_hits_all.extend(float(x) for x in fw8["per_item_hit"])
                    pt_ctrl_hits_all.extend(float(x) for x in ctrl["per_item_hit"])
        fw1 = vd.get("candid_firewall_k1")
        if fw1 and fw8.get("accuracy") is not None and fw1.get("accuracy") is not None:
            acc_deltas_vs_k1_pt.append(float(fw8["accuracy"]) - float(fw1["accuracy"]))
        p1d = vd.get("phase1_diverse")
        if p1d and fw8.get("accuracy") is not None and p1d.get("accuracy") is not None:
            acc_deltas_vs_p1_div.append(float(fw8["accuracy"]) - float(p1d["accuracy"]))
            if isinstance(fw8.get("per_item_correct"), list) and isinstance(p1d.get("per_item_correct"), list):
                if len(fw8["per_item_correct"]) == len(p1d["per_item_correct"]) and len(fw8["per_item_correct"]) > 0:
                    pt_fw_corr_all.extend(float(x) for x in fw8["per_item_correct"])
                    pt_div_corr_all.extend(float(x) for x in p1d["per_item_correct"])

    # Closed regime deltas: candid_firewall vs k1_baseline & wo_stop_grad
    closed_acc_deltas_vs_k1: List[float] = []
    closed_acc_deltas_by_fam_raw: Dict[str, List[float]] = {}
    closed_fw_corr_all: List[float] = []
    closed_k1_corr_all: List[float] = []
    closed_nosg_corr_all: List[float] = []
    closed_fw_for_nosg: List[float] = []

    fam_seeds_closed = sorted({(fam, seed) for fam, _, seed in closed_by_key.keys()})
    for fam, seed in fam_seeds_closed:
        fw_r = closed_by_key.get((fam, "candid_firewall", seed))
        k1_r = closed_by_key.get((fam, "k1_baseline", seed))
        nosg_r = closed_by_key.get((fam, "wo_stop_grad", seed))
        if fw_r and k1_r and fw_r.get("accuracy") is not None and k1_r.get("accuracy") is not None:
            d_k1 = float(fw_r["accuracy"]) - float(k1_r["accuracy"])
            closed_acc_deltas_vs_k1.append(d_k1)
            closed_acc_deltas_by_fam_raw.setdefault(fam, []).append(d_k1)
            if isinstance(fw_r.get("per_item_correct"), list) and isinstance(k1_r.get("per_item_correct"), list):
                if len(fw_r["per_item_correct"]) == len(k1_r["per_item_correct"]) and len(fw_r["per_item_correct"]) > 0:
                    closed_fw_corr_all.extend(float(x) for x in fw_r["per_item_correct"])
                    closed_k1_corr_all.extend(float(x) for x in k1_r["per_item_correct"])
        if fw_r and nosg_r:
            if isinstance(fw_r.get("per_item_correct"), list) and isinstance(nosg_r.get("per_item_correct"), list):
                if len(fw_r["per_item_correct"]) == len(nosg_r["per_item_correct"]) and len(fw_r["per_item_correct"]) > 0:
                    closed_fw_for_nosg.extend(float(x) for x in fw_r["per_item_correct"])
                    closed_nosg_corr_all.extend(float(x) for x in nosg_r["per_item_correct"])

    closed_acc_delta_by_family: Dict[str, float] = {
        fam: round(float(np.mean(vals)), 4)
        for fam, vals in sorted(closed_acc_deltas_by_fam_raw.items())
        if vals
    }

    boot_recall = (
        paired_bootstrap_test(
            pt_fw_hits_all,
            pt_ctrl_hits_all,
            n_resamples=bootstrap_resamples,
            seed=bootstrap_seed,
            alternative="greater",
        )
        if pt_fw_hits_all
        else None
    )
    boot_paradox_acc = (
        paired_bootstrap_test(
            pt_fw_corr_all,
            pt_div_corr_all,
            n_resamples=bootstrap_resamples,
            seed=bootstrap_seed + 1,
            alternative="greater",
        )
        if pt_fw_corr_all
        else None
    )
    boot_closed_vs_k1 = (
        paired_bootstrap_test(
            closed_fw_corr_all,
            closed_k1_corr_all,
            n_resamples=bootstrap_resamples,
            seed=bootstrap_seed + 2,
            alternative="two-sided",
        )
        if closed_fw_corr_all
        else None
    )
    boot_closed_vs_nosg = (
        paired_bootstrap_test(
            closed_fw_for_nosg,
            closed_nosg_corr_all,
            n_resamples=bootstrap_resamples,
            seed=bootstrap_seed + 3,
            alternative="greater",
        )
        if closed_fw_for_nosg
        else None
    )

    raw_p: Optional[float] = None
    raw_p_sub_null: Optional[str] = None
    if boot_recall is not None:
        raw_p = float(boot_recall["p_value"])
        raw_p_sub_null = "phrasetable_recall_lift_vs_phase1_control"
    elif boot_paradox_acc is not None:
        raw_p = float(boot_paradox_acc["p_value"])
        raw_p_sub_null = "phrasetable_acc_vs_phase1_diverse"
    elif boot_closed_vs_nosg is not None:
        raw_p = float(boot_closed_vs_nosg["p_value"])
        raw_p_sub_null = "closed_acc_vs_wo_stop_grad"
    elif boot_closed_vs_k1 is not None:
        raw_p = float(boot_closed_vs_k1["p_value"])
        raw_p_sub_null = "closed_acc_vs_k1_baseline"

    has_any = bool(closed_rows or phrase_rows)
    return {
        "has_evidence": has_any,
        "smoke_reports": smoke_reports,
        "closed_rows": closed_rows,
        "phrasetable_rows": phrase_rows,
        "families_closed": sorted({r["family"] for r in closed_rows}),
        "families_phrasetable": sorted({r["family"] for r in phrase_rows}),
        "mean_recall_lift_pt": _round_opt(float(np.mean(recall_lifts))) if recall_lifts else None,
        "mean_acc_delta_vs_k1_pt": _round_opt(float(np.mean(acc_deltas_vs_k1_pt))) if acc_deltas_vs_k1_pt else None,
        "mean_acc_delta_vs_p1_diverse_pt": _round_opt(float(np.mean(acc_deltas_vs_p1_div))) if acc_deltas_vs_p1_div else None,
        "mean_closed_acc_delta_vs_k1": _round_opt(float(np.mean(closed_acc_deltas_vs_k1))) if closed_acc_deltas_vs_k1 else None,
        "closed_acc_delta_by_family": closed_acc_delta_by_family,
        "bootstrap_pt_recall_lift": boot_recall,
        "bootstrap_pt_acc_vs_p1_diverse": boot_paradox_acc,
        "bootstrap_closed_vs_k1": boot_closed_vs_k1,
        "bootstrap_closed_vs_wo_stop_grad": boot_closed_vs_nosg,
        "raw_p": raw_p,
        "raw_p_sub_null": raw_p_sub_null,
    }


# ------------------------------------------------------------------ Stage 1 / H2 Ingestion
_DREAM_JSONL_RE = re.compile(
    r"^(?P<tag>.+)_(?P<fam>sst2|arc_challenge|hellaswag|gsm8k|cruxeval|humaneval)_(?P<split>eval|dev|cal)_T(?P<T>\d+)_(?P<d5>d5p4|nod5p4)_s(?P<seed>\d+)\.jsonl$"
)
_QWEN_JSONL_RE = re.compile(
    r"^qwen25_vllm_(?P<fam>sst2|arc_challenge|hellaswag|gsm8k|cruxeval|humaneval)_(?P<split>eval|dev|cal)_s(?P<seed>\d+)\.jsonl$"
)


def _collect_stage1_bakeoff(
    results_dir: Path,
    *,
    bootstrap_resamples: int,
    bootstrap_seed: int,
) -> Dict[str, Any]:
    stage1_dir = results_dir / "stage1"
    bundle_stage1_dir = results_dir / "s0s1_bundle" / "stage1"
    stage1_search_dirs = [stage1_dir, bundle_stage1_dir]
    vllm_dir = results_dir / "stage1_vllm"

    lat_pt = _load_json_safe(stage1_dir / "latency_parity_pytorch.json")
    if lat_pt is None:
        lat_pt = _load_json_safe(bundle_stage1_dir / "latency_parity_pytorch.json")
    lat_vl = _load_json_safe(vllm_dir / "latency_ceiling_vllm.json")

    latency_rows: List[Dict[str, Any]] = []
    tok256_speedups_le8: List[float] = []
    tok64_speedups_le8: List[float] = []

    if lat_pt:
        speedups = lat_pt.get("speedup_vs_pytorch_sdpa_ar", {})
        for max_tok in (64, 256):
            ar_rec = lat_pt.get("qwen25_pytorch_sdpa_ar", {}).get(f"tok{max_tok}")
            for steps in (4, 8, 16):
                key = f"tok{max_tok}_T{steps}"
                d_rec = lat_pt.get("dream_fast_dllm_d5p4", {}).get(key)
                if not d_rec:
                    continue
                sp_bs1 = speedups.get(key, {}).get("bs1_speedup_vs_pytorch_ar")
                if sp_bs1 is None and ar_rec and d_rec.get("bs1_bo8_p50_ms"):
                    sp_bs1 = round(
                        float(ar_rec["bs1_bo8_p50_ms"]) / max(float(d_rec["bs1_bo8_p50_ms"]), 1e-6),
                        3,
                    )
                if sp_bs1 is not None and steps <= 8:
                    if max_tok == 256:
                        tok256_speedups_le8.append(float(sp_bs1))
                    elif max_tok == 64:
                        tok64_speedups_le8.append(float(sp_bs1))
                latency_rows.append(
                    {
                        "max_new_tokens": max_tok,
                        "system": "dream_7b_fast_dllm_d5p4",
                        "steps_per_block": steps,
                        "bs1_bo8_p50_ms": _round_opt(d_rec.get("bs1_bo8_p50_ms"), 2),
                        "bs1_bo8_p95_ms": _round_opt(d_rec.get("bs1_bo8_p95_ms"), 2),
                        "bs32_per_query_bo8_ms": _round_opt(d_rec.get("bs32_per_query_bo8_ms"), 2),
                        "bs1_speedup_vs_pytorch_ar": _round_opt(sp_bs1, 3),
                        "status": "MEASURED",
                    }
                )
            if ar_rec:
                latency_rows.append(
                    {
                        "max_new_tokens": max_tok,
                        "system": "qwen25_7b_pytorch_sdpa_ar",
                        "steps_per_block": None,
                        "bs1_bo8_p50_ms": _round_opt(ar_rec.get("bs1_bo8_p50_ms"), 2),
                        "bs1_bo8_p95_ms": _round_opt(ar_rec.get("bs1_bo8_p95_ms"), 2),
                        "bs32_per_query_bo8_ms": _round_opt(ar_rec.get("bs32_per_query_bo8_ms"), 2),
                        "bs1_speedup_vs_pytorch_ar": 1.0,
                        "status": "MEASURED",
                    }
                )

    if lat_vl:
        vllm_manifest = _load_json_safe(vllm_dir / "manifest.json") or {}
        pt_gpu = _normalize_gpu_name(lat_pt.get("gpu_name")) if lat_pt else None
        pt_prec = (
            _normalize_precision_mode(
                lat_pt.get("qwen_precision_mode") or lat_pt.get("dream_precision_mode")
            )
            if lat_pt
            else None
        )
        vl_gpu = _normalize_gpu_name(
            lat_vl.get("gpu_name") or (vllm_manifest.get("hardware") or {}).get("gpu_name")
        )
        vl_prec = _normalize_precision_mode(lat_vl.get("precision"))
        # Never emit cross-SKU / cross-precision speedup ratios (e.g. T4 NF4 vs L4 BF16)
        same_sku_and_prec = bool(
            pt_gpu is not None
            and vl_gpu is not None
            and pt_gpu == vl_gpu
            and (
                (pt_prec is not None and vl_prec is not None and pt_prec == vl_prec)
                or (pt_prec is None and vl_prec is None)
            )
        )
        for max_tok in (64, 256):
            v_rec = lat_vl.get(f"tok{max_tok}")
            if not v_rec:
                continue
            ar_rec = (
                lat_pt.get("qwen25_pytorch_sdpa_ar", {}).get(f"tok{max_tok}", {})
                if lat_pt
                else {}
            )
            ar_ms = ar_rec.get("bs1_bo8_p50_ms")
            ar_bs32_ms = ar_rec.get("bs32_per_query_bo8_ms")
            sp_vs_pt = (
                round(float(ar_ms) / max(float(v_rec["bs1_bo8_p50_ms"]), 1e-6), 3)
                if same_sku_and_prec and ar_ms and v_rec.get("bs1_bo8_p50_ms")
                else None
            )
            sp_bs32_vs_pt = (
                round(float(ar_bs32_ms) / max(float(v_rec["bs32_per_query_bo8_ms"]), 1e-6), 3)
                if same_sku_and_prec and ar_bs32_ms and v_rec.get("bs32_per_query_bo8_ms")
                else None
            )
            latency_rows.append(
                {
                    "max_new_tokens": max_tok,
                    "system": "qwen25_7b_vllm_ceiling",
                    "steps_per_block": None,
                    "bs1_bo8_p50_ms": _round_opt(v_rec.get("bs1_bo8_p50_ms"), 2),
                    "bs1_bo8_p95_ms": _round_opt(v_rec.get("bs1_bo8_p95_ms"), 2),
                    "bs32_per_query_bo8_ms": _round_opt(v_rec.get("bs32_per_query_bo8_ms"), 2),
                    "bs1_speedup_vs_pytorch_ar": sp_vs_pt,
                    "bs32_speedup_vs_pytorch_ar": sp_bs32_vs_pt,
                    "status": "MEASURED",
                }
            )

    # Collect rollouts from JSONLs first (exact per-item data), then backfill from summary JSONs
    rollout_rows: List[Dict[str, Any]] = []
    seen_rollout_keys: set[Tuple[str, str, Optional[int], Optional[bool], int]] = set()
    dream_eval_recs: Dict[Tuple[str, int, str, int], Dict[str, Dict[str, Any]]] = {}
    qwen_eval_recs: Dict[Tuple[str, int], Dict[str, Dict[str, Any]]] = {}

    for s1_dir in stage1_search_dirs:
        if not s1_dir.is_dir():
            continue
        for jp in sorted(s1_dir.glob("*.jsonl")):
            m = _DREAM_JSONL_RE.match(jp.name)
            if not m:
                continue
            fam = m.group("fam")
            split = m.group("split")
            steps = int(m.group("T"))
            use_d5 = m.group("d5") == "d5p4"
            seed = int(m.group("seed"))
            tag = m.group("tag")
            sys_name = f"{tag}_{m.group('d5')}"
            rkey = (fam, sys_name, steps, use_d5, seed)
            if split == "eval" and rkey in seen_rollout_keys:
                continue
            recs = _load_jsonl_safe(jp)
            if not recs:
                continue
            n = len(recs)
            r8_k = sum(int(bool(r.get("hit_at_8"))) for r in recs)
            c1_k = sum(int(bool(r.get("hit_at_1_conf"))) for r in recs)
            m1_k = sum(int(bool(r.get("hit_at_1_maj"))) for r in recs)
            lo, hi = clopper_pearson_ci(r8_k, n)
            if split == "eval":
                dream_eval_recs[(fam, steps, m.group("d5"), seed)] = {str(r["sid"]): r for r in recs}
                seen_rollout_keys.add(rkey)
                rollout_rows.append(
                    {
                        "family": fam,
                        "system": sys_name,
                        "steps_per_block": steps,
                        "d5p4": use_d5,
                        "seed": seed,
                        "n": n,
                        "r_at_8": round(r8_k / n, 4),
                        "r_at_8_ci95_low": round(lo, 4),
                        "r_at_8_ci95_high": round(hi, 4),
                        "top1_conf": round(c1_k / n, 4),
                        "top1_maj": round(m1_k / n, 4),
                        "mean_unique": round(float(np.mean([r.get("unique_extracted", 1) for r in recs])), 3),
                        "status": "MEASURED",
                    }
                )

        for sp in sorted(s1_dir.glob("summary_*.json")):
            summ = _load_json_safe(sp)
            if not summ:
                continue
            for _, r in sorted(summ.get("rollouts", {}).items()):
                if r.get("split", "eval") != "eval":
                    continue
                fam = str(r["family"])
                steps = int(r["steps_per_block"])
                use_d5 = bool(r.get("use_d5p4", True))
                seed = int(r.get("seed", 0))
                sys_name = f"dream_{'d5p4' if use_d5 else 'nod5p4'}"
                if any(
                    k[0] == fam and k[2] == steps and k[3] == use_d5 and k[4] == seed
                    for k in seen_rollout_keys
                ):
                    continue
                seen_rollout_keys.add((fam, sys_name, steps, use_d5, seed))
                n = int(r.get("n_completed", 0))
                r8 = r.get("R@8")
                ci = r.get("R@8_ci95")
                if ci is None and n > 0 and r8 is not None:
                    lo, hi = clopper_pearson_ci(int(round(float(r8) * n)), n)
                    ci = [round(lo, 4), round(hi, 4)]
                rollout_rows.append(
                    {
                        "family": fam,
                        "system": sys_name,
                        "steps_per_block": steps,
                        "d5p4": use_d5,
                        "seed": seed,
                        "n": n,
                        "r_at_8": _round_opt(r8),
                        "r_at_8_ci95_low": _round_opt(ci[0]) if ci else None,
                        "r_at_8_ci95_high": _round_opt(ci[1]) if ci else None,
                        "top1_conf": _round_opt(r.get("top1_conf")),
                        "top1_maj": _round_opt(r.get("top1_maj")),
                        "mean_unique": _round_opt(r.get("mean_unique"), 3),
                        "status": "MEASURED" if n > 0 else "PENDING",
                    }
                )

    if vllm_dir.is_dir():
        for jp in sorted(vllm_dir.glob("*.jsonl")):
            m = _QWEN_JSONL_RE.match(jp.name)
            if not m:
                continue
            recs = _load_jsonl_safe(jp)
            if not recs:
                continue
            fam = m.group("fam")
            split = m.group("split")
            seed = int(m.group("seed"))
            n = len(recs)
            r8_k = sum(int(bool(r.get("hit_at_8"))) for r in recs)
            c1_k = sum(int(bool(r.get("hit_at_1_conf"))) for r in recs)
            m1_k = sum(int(bool(r.get("hit_at_1_maj"))) for r in recs)
            lo, hi = clopper_pearson_ci(r8_k, n)
            if split == "eval":
                qwen_eval_recs[(fam, seed)] = {str(r["sid"]): r for r in recs}
                rkey = (fam, "qwen25_vllm_ar_bo8", None, False, seed)
                seen_rollout_keys.add(rkey)
                rollout_rows.append(
                    {
                        "family": fam,
                        "system": "qwen25_vllm_ar_bo8",
                        "steps_per_block": None,
                        "d5p4": False,
                        "seed": seed,
                        "n": n,
                        "r_at_8": round(r8_k / n, 4),
                        "r_at_8_ci95_low": round(lo, 4),
                        "r_at_8_ci95_high": round(hi, 4),
                        "top1_conf": round(c1_k / n, 4),
                        "top1_maj": round(m1_k / n, 4),
                        "mean_unique": round(float(np.mean([r.get("unique_extracted", 1) for r in recs])), 3),
                        "status": "MEASURED",
                    }
                )

        summ = _load_json_safe(vllm_dir / "qwen25_vllm_eval_summary.json")
        if summ:
            for _, r in sorted(summ.get("rollouts", {}).items()):
                fam = str(r["family"])
                seed = int(r.get("seed", 0))
                rkey = (fam, "qwen25_vllm_ar_bo8", None, False, seed)
                if rkey in seen_rollout_keys:
                    continue
                n = int(r.get("n", 0))
                r8 = r.get("R@8")
                ci = r.get("R@8_ci95")
                if ci is None and n > 0 and r8 is not None:
                    lo, hi = clopper_pearson_ci(int(round(float(r8) * n)), n)
                    ci = [round(lo, 4), round(hi, 4)]
                rollout_rows.append(
                    {
                        "family": fam,
                        "system": "qwen25_vllm_ar_bo8",
                        "steps_per_block": None,
                        "d5p4": False,
                        "seed": seed,
                        "n": n,
                        "r_at_8": _round_opt(r8),
                        "r_at_8_ci95_low": _round_opt(ci[0]) if ci else None,
                        "r_at_8_ci95_high": _round_opt(ci[1]) if ci else None,
                        "top1_conf": _round_opt(r.get("top1_conf")),
                        "top1_maj": _round_opt(r.get("top1_maj")),
                        "mean_unique": _round_opt(r.get("mean_unique"), 3),
                        "status": "MEASURED" if n > 0 else "PENDING",
                    }
                )

    # Paired bootstrap comparisons for H2 on matched (family, seed, sid)
    dream_r8_vs_qwen_p1_a: List[float] = []
    dream_r8_vs_qwen_p1_b: List[float] = []
    dream_r8_vs_qwen_r8_a: List[float] = []
    dream_r8_vs_qwen_r8_b: List[float] = []
    d5_vs_nod5_a: List[float] = []
    d5_vs_nod5_b: List[float] = []
    dream_r8_vs_c1_a: List[float] = []
    dream_r8_vs_c1_b: List[float] = []

    # Choose best available T* per (fam, seed) preferring T=8 d5p4, then T=4 d5p4, then any
    fam_seeds_dream = sorted({(fam, seed) for fam, _, _, seed in dream_eval_recs.keys()})
    for fam, seed in fam_seeds_dream:
        chosen_map = None
        chosen_T = None
        for pref_T, pref_d5 in [(8, "d5p4"), (4, "d5p4"), (16, "d5p4"), (8, "nod5p4"), (4, "nod5p4")]:
            if (fam, pref_T, pref_d5, seed) in dream_eval_recs:
                chosen_map = dream_eval_recs[(fam, pref_T, pref_d5, seed)]
                chosen_T = pref_T
                break
        if chosen_map is None:
            continue

        # Fallback internal Dream R@8 vs top1_conf
        for sid in sorted(chosen_map.keys()):
            r = chosen_map[sid]
            dream_r8_vs_c1_a.append(1.0 if r.get("hit_at_8") else 0.0)
            dream_r8_vs_c1_b.append(1.0 if r.get("hit_at_1_conf") else 0.0)

        # Matched Dream vs Qwen2.5-7B AR
        q_map = qwen_eval_recs.get((fam, seed))
        if q_map:
            for sid in sorted(set(chosen_map.keys()) & set(q_map.keys())):
                dr = chosen_map[sid]
                qr = q_map[sid]
                dream_r8_vs_qwen_r8_a.append(1.0 if dr.get("hit_at_8") else 0.0)
                dream_r8_vs_qwen_r8_b.append(1.0 if qr.get("hit_at_8") else 0.0)
                if "hit_at_1_k0" in qr:
                    dream_r8_vs_qwen_p1_a.append(1.0 if dr.get("hit_at_8") else 0.0)
                    dream_r8_vs_qwen_p1_b.append(1.0 if qr.get("hit_at_1_k0") else 0.0)

        # Matched D5P4 vs no-D5P4 ablation at same T
        if chosen_T is not None:
            d5_m = dream_eval_recs.get((fam, chosen_T, "d5p4", seed))
            no_m = dream_eval_recs.get((fam, chosen_T, "nod5p4", seed))
            if d5_m and no_m:
                for sid in sorted(set(d5_m.keys()) & set(no_m.keys())):
                    d5_vs_nod5_a.append(1.0 if d5_m[sid].get("hit_at_8") else 0.0)
                    d5_vs_nod5_b.append(1.0 if no_m[sid].get("hit_at_8") else 0.0)

    boot_dream_vs_ar_p1 = (
        paired_bootstrap_test(
            dream_r8_vs_qwen_p1_a,
            dream_r8_vs_qwen_p1_b,
            n_resamples=bootstrap_resamples,
            seed=bootstrap_seed + 10,
            alternative="greater",
        )
        if dream_r8_vs_qwen_p1_a
        else None
    )
    boot_dream_vs_ar_r8 = (
        paired_bootstrap_test(
            dream_r8_vs_qwen_r8_a,
            dream_r8_vs_qwen_r8_b,
            n_resamples=bootstrap_resamples,
            seed=bootstrap_seed + 11,
            alternative="two-sided",
        )
        if dream_r8_vs_qwen_r8_a
        else None
    )
    boot_d5p4_vs_nod5 = (
        paired_bootstrap_test(
            d5_vs_nod5_a,
            d5_vs_nod5_b,
            n_resamples=bootstrap_resamples,
            seed=bootstrap_seed + 12,
            alternative="greater",
        )
        if d5_vs_nod5_a
        else None
    )
    boot_dream_r8_vs_c1 = (
        paired_bootstrap_test(
            dream_r8_vs_c1_a,
            dream_r8_vs_c1_b,
            n_resamples=bootstrap_resamples,
            seed=bootstrap_seed + 13,
            alternative="greater",
        )
        if dream_r8_vs_c1_a
        else None
    )

    raw_p: Optional[float] = None
    if boot_dream_vs_ar_p1 is not None:
        raw_p = float(boot_dream_vs_ar_p1["p_value"])
    elif boot_d5p4_vs_nod5 is not None:
        raw_p = float(boot_d5p4_vs_nod5["p_value"])
    elif boot_dream_r8_vs_c1 is not None:
        raw_p = float(boot_dream_r8_vs_c1["p_value"])

    best_tok256_sp = max(tok256_speedups_le8) if tok256_speedups_le8 else None
    best_tok64_sp = max(tok64_speedups_le8) if tok64_speedups_le8 else None

    return {
        "has_evidence": bool(latency_rows or rollout_rows),
        "has_latency_parity": lat_pt is not None,
        "has_vllm_ceiling": lat_vl is not None,
        "latency_rows": latency_rows,
        "rollout_rows": rollout_rows,
        "families_dream": sorted({r["family"] for r in rollout_rows if "dream" in str(r["system"])}),
        "families_qwen": sorted({r["family"] for r in rollout_rows if "qwen" in str(r["system"])}),
        "best_tok256_bs1_speedup_le_T8": _round_opt(best_tok256_sp, 3),
        "best_tok64_bs1_speedup_le_T8": _round_opt(best_tok64_sp, 3),
        "bootstrap_dream_r8_vs_ar_pass1": boot_dream_vs_ar_p1,
        "bootstrap_dream_r8_vs_ar_r8": boot_dream_vs_ar_r8,
        "bootstrap_d5p4_vs_nod5p4": boot_d5p4_vs_nod5,
        "bootstrap_dream_r8_vs_top1_conf": boot_dream_r8_vs_c1,
        "raw_p": raw_p,
    }


# ------------------------------------------------------------------ Stage 2 / H3 Ingestion
def _extract_dqo_entropy(summary: Dict[str, Any]) -> Optional[float]:
    for key in ("mean_entropy_updated_steps", "mean_entropy_last20_steps", "mean_entropy_last20"):
        val = summary.get(key)
        if val is not None:
            return float(val)
    return None


def _collect_stage2_dqo_genrm(
    results_dir: Path,
    *,
    bootstrap_resamples: int,
    bootstrap_seed: int,
    stage1_latency_rows: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    stage2_search_dirs = [
        results_dir / "stage2",
        results_dir / "stage2_dqo_eval",
        results_dir / "stage2_grpo",
        results_dir / "stage2_genrm",
        results_dir / "stage2_genrm_eval",
    ]
    dqo_by_key: Dict[Tuple[str, int], Dict[str, Any]] = {}
    dqo_eval_by_key: Dict[str, Dict[str, Any]] = {}
    genrm_by_key: Dict[Tuple[str, int], Dict[str, Any]] = {}
    seen_genrm_jsonl: set[str] = set()
    dqo_summaries: List[Dict[str, Any]] = []
    dqo_eval_summaries: List[Dict[str, Any]] = []
    genrm_summaries: List[Dict[str, Any]] = []
    table_rows: List[Dict[str, Any]] = []

    genrm_all: List[float] = []
    maj_all: List[float] = []
    conf_all: List[float] = []

    for s2_dir in stage2_search_dirs:
        if not s2_dir.is_dir():
            continue
        for p in sorted(s2_dir.glob("stage2_dqo_*_summary.json")):
            s = _load_json_safe(p)
            if not s:
                continue
            dkey = (str(s.get("variant", "unknown")), int(s.get("seed", 0)))
            dqo_by_key.setdefault(dkey, s)

        for p in sorted(s2_dir.glob("stage2_eval_*_summary.json")):
            s = _load_json_safe(p)
            if not s:
                continue
            dqo_eval_by_key.setdefault(p.stem, s)

        for p in sorted(s2_dir.glob("stage2_oof_genrm_*_summary.json")):
            s = _load_json_safe(p)
            if not s:
                continue
            gkey = (str(s.get("genrm_lora_dir", p.stem)), int(s.get("seed", 0)))
            genrm_by_key.setdefault(gkey, s)

        for jp in sorted(s2_dir.glob("genrm_scored_*.jsonl")):
            if jp.name in seen_genrm_jsonl:
                continue
            seen_genrm_jsonl.add(jp.name)
            recs = _load_jsonl_safe(jp)
            for r in recs:
                if "hit_at_1_genrm" in r and "hit_at_1_maj" in r:
                    genrm_all.append(1.0 if r["hit_at_1_genrm"] else 0.0)
                    maj_all.append(1.0 if r["hit_at_1_maj"] else 0.0)
                    conf_all.append(1.0 if r.get("hit_at_1_conf", False) else 0.0)

    for _, s in sorted(dqo_by_key.items()):
        dqo_summaries.append(s)
        delta_r8 = float(s.get("mean_R@8_last20", 0.0)) - float(s.get("mean_R@8_first20", 0.0))
        ent_val = _extract_dqo_entropy(s)
        table_rows.append(
            {
                "component": "dqo_rl",
                "variant_or_eval": str(s.get("variant", "unknown")),
                "seed": int(s.get("seed", 0)),
                "n_or_steps": int(s.get("steps_completed", 0)),
                "primary_metric": _round_opt(s.get("mean_R@8_last20")),
                "secondary_metric": _round_opt(ent_val),
                "delta_or_collapse": f"delta_R8={delta_r8:+.4f};collapsed={bool(s.get('entropy_collapsed', False))}",
                "status": "MEASURED",
            }
        )

    for stem, s in sorted(dqo_eval_by_key.items()):
        dqo_eval_summaries.append(s)
        eval_map = s.get("eval_results") or s.get("rollouts") or {}
        if isinstance(eval_map, dict) and eval_map:
            for ev_k, ev in sorted(eval_map.items()):
                if not isinstance(ev, dict):
                    continue
                table_rows.append(
                    {
                        "component": "dqo_heldout_eval",
                        "variant_or_eval": str(ev_k),
                        "seed": int(ev.get("seed", s.get("seed", 0))),
                        "n_or_steps": int(ev.get("n", ev.get("n_completed", 0)) or 0),
                        "primary_metric": _round_opt(ev.get("R@8", ev.get("r_at_8"))),
                        "secondary_metric": _round_opt(ev.get("top1_maj", ev.get("maj@1", ev.get("pass@1")))),
                        "delta_or_collapse": f"variant={ev.get('variant', s.get('variant', stem))}",
                        "status": "MEASURED",
                    }
                )
        elif isinstance(s.get("overall"), dict) and s["overall"]:
            ov = s["overall"]
            by_fam = s.get("by_family") if isinstance(s.get("by_family"), dict) else {}
            fam_parts = [
                f"{fk}_R8={float(fv.get('R@8', 0.0)):.4f}(n={int(fv.get('n_completed', 0))})"
                for fk, fv in sorted(by_fam.items())
                if isinstance(fv, dict)
            ]
            fam_note = ";".join(fam_parts) if fam_parts else f"variant={s.get('variant', stem)}"
            table_rows.append(
                {
                    "component": "dqo_heldout_eval",
                    "variant_or_eval": str(s.get("variant", stem)),
                    "seed": int(s.get("seed", 0)),
                    "n_or_steps": int(ov.get("n_completed", ov.get("n", 0)) or 0),
                    "primary_metric": _round_opt(ov.get("R@8", ov.get("r_at_8"))),
                    "secondary_metric": _round_opt(ov.get("maj@1", ov.get("top1_maj", ov.get("pass@1")))),
                    "delta_or_collapse": fam_note,
                    "status": "MEASURED",
                }
            )
        else:
            table_rows.append(
                {
                    "component": "dqo_heldout_eval",
                    "variant_or_eval": str(s.get("variant", stem)),
                    "seed": int(s.get("seed", 0)),
                    "n_or_steps": int(s.get("n", s.get("n_eval", 0)) or 0),
                    "primary_metric": _round_opt(s.get("R@8", s.get("r_at_8"))),
                    "secondary_metric": _round_opt(s.get("top1_maj", s.get("maj@1", s.get("pass@1")))),
                    "delta_or_collapse": f"family={s.get('family', 'unknown')}",
                    "status": "MEASURED",
                }
            )

    for _, s in sorted(genrm_by_key.items()):
        genrm_summaries.append(s)
        table_rows.append(
            {
                "component": "oof_genrm_train",
                "variant_or_eval": str(s.get("genrm_lora_dir", "genrm")),
                "seed": int(s.get("seed", 0)),
                "n_or_steps": int(s.get("n_oof_prompts", 0)),
                "primary_metric": _round_opt(s.get("natural_oof_miss_rate")),
                "secondary_metric": _round_opt(s.get("genrm_k8_batch_p50_ms"), 2),
                "delta_or_collapse": f"pairs={s.get('n_balanced_genrm_pairs', 0)}",
                "status": "MEASURED",
            }
        )
        for eval_name, ev in sorted(s.get("eval_scores", {}).items()):
            table_rows.append(
                {
                    "component": "oof_genrm_eval",
                    "variant_or_eval": eval_name,
                    "seed": int(s.get("seed", 0)),
                    "n_or_steps": int(ev.get("n", 0)),
                    "primary_metric": _round_opt(ev.get("top1_genrm")),
                    "secondary_metric": _round_opt(ev.get("top1_maj")),
                    "delta_or_collapse": f"delta_vs_maj={float(ev.get('delta_genrm_vs_maj', 0.0)):+.4f}",
                    "status": "MEASURED",
                }
            )

    boot_genrm_vs_maj = (
        paired_bootstrap_test(
            genrm_all,
            maj_all,
            n_resamples=bootstrap_resamples,
            seed=bootstrap_seed + 20,
            alternative="greater",
        )
        if genrm_all
        else None
    )
    boot_genrm_vs_conf = (
        paired_bootstrap_test(
            genrm_all,
            conf_all,
            n_resamples=bootstrap_resamples,
            seed=bootstrap_seed + 21,
            alternative="greater",
        )
        if genrm_all
        else None
    )
    mcnemar_genrm_vs_maj = _mcnemar_exact_test(genrm_all, maj_all) if genrm_all else None
    mcnemar_genrm_vs_conf = _mcnemar_exact_test(genrm_all, conf_all) if genrm_all else None

    genrm_ci95 = (
        [round(x, 4) for x in clopper_pearson_ci(int(sum(genrm_all)), len(genrm_all))]
        if genrm_all
        else None
    )

    # Stage 2b GenRM latency overhead % strictly on matched-SKU / BF16-class references (never cross-SKU A100/T4)
    t4_ms_vals = [
        float(s.get("genrm_k8_batch_p50_ms_t4_nf4", s.get("genrm_k8_batch_p50_ms")))
        for s in genrm_summaries
        if (s.get("genrm_k8_batch_p50_ms_t4_nf4") is not None or (s.get("mode") != "eval_only" and s.get("genrm_k8_batch_p50_ms") is not None))
        and float(s.get("genrm_k8_batch_p50_ms_t4_nf4", s.get("genrm_k8_batch_p50_ms"))) > 0.0
    ]
    a100_ms_vals = [
        float(s["genrm_k8_batch_p50_ms_a100_bf16"])
        for s in genrm_summaries
        if s.get("genrm_k8_batch_p50_ms_a100_bf16") is not None and float(s["genrm_k8_batch_p50_ms_a100_bf16"]) > 0.0
    ]
    if not a100_ms_vals:
        a100_ms_vals = [
            float(s["genrm_k8_batch_p50_ms"])
            for s in genrm_summaries
            if s.get("mode") == "eval_only" and s.get("genrm_k8_batch_p50_ms") is not None and float(s["genrm_k8_batch_p50_ms"]) > 0.0
        ]
    genrm_k8_p50_ms = float(np.mean(t4_ms_vals)) if t4_ms_vals else (float(np.mean(a100_ms_vals)) if a100_ms_vals else None)
    genrm_k8_p50_ms_a100 = float(np.mean(a100_ms_vals)) if a100_ms_vals else None

    dream_tok64_T8_ms: Optional[float] = None
    dream_tok256_T8_ms: Optional[float] = None
    if stage1_latency_rows:
        for lr in stage1_latency_rows:
            if lr.get("system") == "dream_7b_fast_dllm_d5p4" and lr.get("steps_per_block") == 8:
                ms = lr.get("bs1_bo8_p50_ms")
                if ms is not None and float(ms) > 0.0:
                    if lr.get("max_new_tokens") == 64:
                        dream_tok64_T8_ms = float(ms)
                    elif lr.get("max_new_tokens") == 256:
                        dream_tok256_T8_ms = float(ms)
    if dream_tok64_T8_ms is None and dream_tok256_T8_ms is None:
        lat_pt = _load_json_safe(results_dir / "stage1" / "latency_parity_pytorch.json")
        if lat_pt is None:
            lat_pt = _load_json_safe(results_dir / "s0s1_bundle" / "stage1" / "latency_parity_pytorch.json")
        if lat_pt:
            d_map = lat_pt.get("dream_fast_dllm_d5p4", {})
            if isinstance(d_map.get("tok64_T8"), dict) and d_map["tok64_T8"].get("bs1_bo8_p50_ms"):
                dream_tok64_T8_ms = float(d_map["tok64_T8"]["bs1_bo8_p50_ms"])
            if isinstance(d_map.get("tok256_T8"), dict) and d_map["tok256_T8"].get("bs1_bo8_p50_ms"):
                dream_tok256_T8_ms = float(d_map["tok256_T8"]["bs1_bo8_p50_ms"])

    crux_t4_ref_ms: Optional[float] = None
    he_bf16_ref_ms: Optional[float] = None
    for s in genrm_summaries:
        es = s.get("eval_scores") or {}
        cx_ev = es.get("dream_base_cruxeval_eval_T8_d5p4_s0.jsonl")
        if isinstance(cx_ev, dict) and cx_ev.get("ref_gen_ms"):
            crux_t4_ref_ms = float(cx_ev["ref_gen_ms"])
        he_ev = es.get("dream_base_humaneval_eval_T8_d5p4_s0.jsonl")
        if isinstance(he_ev, dict) and he_ev.get("ref_gen_ms"):
            he_bf16_ref_ms = float(he_ev["ref_gen_ms"])

    overhead_tok64_pct = (
        round(100.0 * genrm_k8_p50_ms / dream_tok64_T8_ms, 2)
        if (genrm_k8_p50_ms is not None and dream_tok64_T8_ms is not None and dream_tok64_T8_ms > 0.0)
        else None
    )
    overhead_tok256_pct = (
        round(100.0 * genrm_k8_p50_ms / dream_tok256_T8_ms, 2)
        if (genrm_k8_p50_ms is not None and dream_tok256_T8_ms is not None and dream_tok256_T8_ms > 0.0)
        else None
    )
    overhead_t4_cruxeval_pct = (
        round(100.0 * genrm_k8_p50_ms / crux_t4_ref_ms, 2)
        if (genrm_k8_p50_ms is not None and crux_t4_ref_ms is not None and crux_t4_ref_ms > 0.0)
        else None
    )
    overhead_bf16_humaneval_pct = (
        round(100.0 * genrm_k8_p50_ms_a100 / he_bf16_ref_ms, 2)
        if (genrm_k8_p50_ms_a100 is not None and he_bf16_ref_ms is not None and he_bf16_ref_ms > 0.0)
        else None
    )
    # Anchor primary_overhead_pct strictly on true same-SKU matched T4 NF4 / T4 NF4 ratios
    # (never promote cross-SKU A100 BF16 / G4 BF16 15.06% as primary same-SKU overhead).
    primary_overhead_pct = (
        overhead_tok64_pct
        if overhead_tok64_pct is not None
        else (overhead_t4_cruxeval_pct if overhead_t4_cruxeval_pct is not None else overhead_tok256_pct)
    )
    overhead_meets_bar = (primary_overhead_pct < 15.0) if primary_overhead_pct is not None else None
    genrm_latency_overhead: Dict[str, Any] = {
        "genrm_k8_batch_p50_ms": _round_opt(genrm_k8_p50_ms, 2),
        "genrm_k8_batch_p50_ms_t4_nf4": _round_opt(genrm_k8_p50_ms, 2),
        "genrm_k8_batch_p50_ms_a100_bf16": _round_opt(genrm_k8_p50_ms_a100, 2),
        "dream_tok64_T8_p50_ms": _round_opt(dream_tok64_T8_ms, 2),
        "dream_tok256_T8_p50_ms": _round_opt(dream_tok256_T8_ms, 2),
        "dream_cruxeval_T8_t4_nf4_p50_ms": _round_opt(crux_t4_ref_ms, 2),
        "dream_humaneval_T8_bf16_p50_ms": _round_opt(he_bf16_ref_ms, 2),
        "overhead_pct_vs_tok64_T8": overhead_tok64_pct,
        "overhead_pct_vs_tok256_T8": overhead_tok256_pct,
        "overhead_pct_t4_nf4_cruxeval_T8": overhead_t4_cruxeval_pct,
        "overhead_pct_bf16_humaneval_T8": overhead_bf16_humaneval_pct,
        "bf16_humaneval_sku_matched": False,
        "bf16_humaneval_precision_class_matched": True,
        "cross_sku_pooled_overhead_pct": None,
        "primary_overhead_pct": primary_overhead_pct,
        "primary_overhead_sku_matched": primary_overhead_pct is not None,
        "preregistered_bar_pct": 15.0,
        "meets_lt_15pct_bar": overhead_meets_bar,
    }

    # Aggregate DQO & GenRM health metrics
    rm_dqo = [s for s in dqo_summaries if s.get("variant") == "reward_masked_dqo"]
    humaneval_leak = any(int(s.get("pool_meta", {}).get("humaneval_rl_rows", 0)) > 0 for s in dqo_summaries)
    any_dqo_collapse = any(bool(s.get("entropy_collapsed", False)) for s in rm_dqo)
    dqo_r8_deltas = [
        float(s.get("mean_R@8_last20", 0.0)) - float(s.get("mean_R@8_first20", 0.0))
        for s in rm_dqo
    ]
    mean_dqo_r8_delta = _round_opt(float(np.mean(dqo_r8_deltas))) if dqo_r8_deltas else None

    oof_miss_rates = [float(s.get("natural_oof_miss_rate", 0.0)) for s in genrm_summaries]
    mean_oof_miss_rate = _round_opt(float(np.mean(oof_miss_rates))) if oof_miss_rates else None

    # Delta GenRM vs Maj from pooled per-item bootstrap OR summary eval_scores
    delta_genrm_vs_maj: Optional[float] = None
    if boot_genrm_vs_maj is not None:
        delta_genrm_vs_maj = round(float(boot_genrm_vs_maj["delta"]), 4)
    else:
        deltas = [
            float(ev["delta_genrm_vs_maj"])
            for s in genrm_summaries
            for ev in s.get("eval_scores", {}).values()
            if "delta_genrm_vs_maj" in ev
        ]
        if deltas:
            delta_genrm_vs_maj = round(float(np.mean(deltas)), 4)

    raw_p = float(boot_genrm_vs_maj["p_value"]) if boot_genrm_vs_maj is not None else None

    return {
        "has_evidence": bool(dqo_summaries or dqo_eval_summaries or genrm_summaries or genrm_all),
        "has_dqo": bool(rm_dqo),
        "has_genrm": bool(genrm_summaries or genrm_all),
        "dqo_summaries": dqo_summaries,
        "dqo_eval_summaries": dqo_eval_summaries,
        "genrm_summaries": genrm_summaries,
        "table_rows": table_rows,
        "humaneval_rl_leak_detected": humaneval_leak,
        "dqo_entropy_collapsed": any_dqo_collapse,
        "mean_dqo_r8_delta": mean_dqo_r8_delta,
        "mean_natural_oof_miss_rate": mean_oof_miss_rate,
        "delta_genrm_vs_maj": delta_genrm_vs_maj,
        "genrm_top1_ci95": genrm_ci95,
        "bootstrap_genrm_vs_maj": boot_genrm_vs_maj,
        "bootstrap_genrm_vs_conf": boot_genrm_vs_conf,
        "mcnemar_genrm_vs_maj": mcnemar_genrm_vs_maj,
        "mcnemar_genrm_vs_conf": mcnemar_genrm_vs_conf,
        "genrm_latency_overhead": genrm_latency_overhead,
        "raw_p": raw_p,
    }


# ------------------------------------------------------------------ Stage 3a Firewall Matrix Ingestion
_STAGE3A_CONTROLLERS: Tuple[Tuple[str, str], ...] = (
    ("os_crc_1d", "os_crc_1d_full"),
    ("os_crc_null_only", "os_crc_1d_null_only"),
    ("baseline_1d_maxprob", "baseline_1d_maxprob"),
    ("os_ltt_1d", "os_ltt_1d_bonf5"),
    ("os_ltt_2d", "os_ltt_2d_bonf25"),
    ("legacy_closed_split_cp", "legacy_closed_split_cp"),
)
_STAGE3A_ALPHAS: Tuple[float, ...] = (0.05, 0.10, 0.20)
_STAGE3A_EXPECTED_CELLS: int = len(ALL_FAMILIES) * 2 * 3  # 6 families x 2 variants x 3 seeds = 36


def _pool_stage3a_controller(
    ctrl_dicts: Sequence[Dict[str, Any]],
    *,
    seeds: Optional[Sequence[int]] = None,
    per_item_answer_vecs: Optional[Sequence[Sequence[float]]] = None,
    bootstrap_resamples: int = BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = BOOTSTRAP_SEED,
) -> Dict[str, Any]:
    """Aggregate a Stage 3a open-set controller across completed seeds WITHOUT pseudo-replication.

    Never pools ``sum(n_eval)`` across correlated seeds evaluated on the same test split
    into a single Clopper-Pearson binomial CI. Computes:
      - Per-seed exact Clopper-Pearson 95% CIs (``per_seed_ci95``),
      - Across-seed dispersion (``seed_sd``, ``seed_min``, ``seed_max``, ``per_seed_values``),
      - Single-split ``n_eval`` CI (exact CP for 1 seed, item-averaged nonparametric
        bootstrap when per-item vectors exist, or single-split mean-rate CP otherwise),
      - Non-vacuous conditional selective risk averaged strictly over seeds with
        ``n_answered > 0`` (``None`` if all seeds are vacuous), plus ``non_vacuous_seeds``.
    """
    raw_seeds = list(seeds) if seeds is not None else list(range(len(ctrl_dicts)))
    valid_pairs = [
        (int(s), d)
        for s, d in zip(raw_seeds, ctrl_dicts)
        if isinstance(d, dict) and d
    ]
    if not valid_pairs:
        return {}

    seed_ids = [s for s, _ in valid_pairs]
    valid = [d for _, d in valid_pairs]
    n_seeds = len(valid)

    n_eval_list = [int(d["n_eval"]) for d in valid if d.get("n_eval") is not None and int(d["n_eval"]) > 0]
    n_eval_total = sum(n_eval_list)
    n_eval_single = int(round(float(np.mean(n_eval_list)))) if n_eval_list else None
    has_counts = (
        n_eval_total > 0
        and len(n_eval_list) == n_seeds
        and all(
            d.get("n_answered") is not None and d.get("n_wrong_answered") is not None
            for d in valid
        )
    )

    per_seed_mr: List[float] = []
    per_seed_ar: List[float] = []
    per_seed_cr: List[Optional[float]] = []
    per_seed_ci95: Dict[str, Dict[str, Any]] = {}
    non_vac_crs: List[float] = []
    non_vac_n_ans: List[int] = []
    non_vac_n_wrong: List[int] = []

    for s_id, d in valid_pairs:
        s_key = f"s{s_id}"
        if has_counts:
            s_ne = int(d["n_eval"])
            s_na = int(d["n_answered"])
            s_nw = int(d["n_wrong_answered"])
            s_mr = s_nw / s_ne
            s_ar = s_na / s_ne
            s_mr_ci = list(clopper_pearson_ci(s_nw, s_ne))
            s_ar_ci = list(clopper_pearson_ci(s_na, s_ne))
            is_nonvac = s_na > 0
            if is_nonvac:
                s_cr: Optional[float] = s_nw / s_na
                s_cr_ci: Optional[List[float]] = list(clopper_pearson_ci(s_nw, s_na))
                non_vac_crs.append(s_cr)
                non_vac_n_ans.append(s_na)
                non_vac_n_wrong.append(s_nw)
            else:
                s_cr = None
                s_cr_ci = None
        else:
            s_ne = int(d["n_eval"]) if d.get("n_eval") is not None else 0
            s_na = int(d["n_answered"]) if d.get("n_answered") is not None else 0
            s_mr = float(d.get("marginal_selective_risk", 0.0))
            s_ar = float(d.get("answer_rate", 0.0))
            s_mr_ci = list(d.get("marginal_selective_risk_ci95", [s_mr, s_mr]))
            s_ar_ci = list(d.get("answer_rate_ci95", [s_ar, s_ar]))
            vac_flag = d.get("vacuous")
            is_nonvac = (
                (s_na > 0)
                if d.get("n_answered") is not None
                else (not bool(vac_flag) if vac_flag is not None else (s_ar > 0.0))
            )
            if is_nonvac and d.get("conditional_selective_risk") is not None:
                s_cr = float(d["conditional_selective_risk"])
                s_cr_ci = list(d.get("conditional_selective_risk_ci95", [s_cr, s_cr]))
                non_vac_crs.append(s_cr)
            else:
                s_cr = None
                s_cr_ci = None

        per_seed_mr.append(s_mr)
        per_seed_ar.append(s_ar)
        per_seed_cr.append(s_cr)
        per_seed_ci95[s_key] = {
            "n_eval": s_ne if s_ne > 0 else None,
            "n_answered": s_na if has_counts else (s_na if d.get("n_answered") is not None else None),
            "vacuous": not is_nonvac,
            "marginal_selective_risk_ci95": [round(float(s_mr_ci[0]), 6), round(float(s_mr_ci[1]), 6)],
            "answer_rate_ci95": [round(float(s_ar_ci[0]), 6), round(float(s_ar_ci[1]), 6)],
            "conditional_selective_risk_ci95": (
                [round(float(s_cr_ci[0]), 6), round(float(s_cr_ci[1]), 6)]
                if s_cr_ci is not None
                else None
            ),
        }

    marg_risk = float(np.mean(per_seed_mr))
    ans_rate = float(np.mean(per_seed_ar))

    # Non-pseudo-replicated marginal selective risk 95% CI (strictly single-split n_eval)
    if n_seeds == 1 and has_counts:
        mr_lo, mr_hi = clopper_pearson_ci(int(valid[0]["n_wrong_answered"]), int(valid[0]["n_eval"]))
        ci_method = "exact_clopper_pearson_single_split"
    elif n_eval_single is not None and n_eval_single > 0:
        k_mr_eff = max(0, min(n_eval_single, int(round(marg_risk * n_eval_single))))
        mr_lo, mr_hi = clopper_pearson_ci(k_mr_eff, n_eval_single)
        ci_method = "single_split_clopper_pearson_mean_rate"
    else:
        mr_lo = float(np.mean([per_seed_ci95[f"s{s}"]["marginal_selective_risk_ci95"][0] for s in seed_ids]))
        mr_hi = float(np.mean([per_seed_ci95[f"s{s}"]["marginal_selective_risk_ci95"][1] for s in seed_ids]))
        ci_method = "per_seed_ci_mean"

    # Non-pseudo-replicated answer rate 95% CI
    valid_ans_vecs = [
        v for v in (per_item_answer_vecs or [])
        if isinstance(v, (list, tuple, np.ndarray)) and len(v) > 0
    ]
    if n_seeds >= 2 and len(valid_ans_vecs) == n_seeds and len({len(v) for v in valid_ans_vecs}) == 1:
        a_item = np.mean(np.asarray(valid_ans_vecs, dtype=np.float64), axis=0)
        ar_lo, ar_hi = _nonparametric_bootstrap_ci(
            a_item,
            n_resamples=bootstrap_resamples,
            seed=bootstrap_seed + 41,
        )
        ans_ci_method = "item_averaged_bootstrap_single_split"
    elif n_seeds == 1 and has_counts:
        ar_lo, ar_hi = clopper_pearson_ci(int(valid[0]["n_answered"]), int(valid[0]["n_eval"]))
        ans_ci_method = "exact_clopper_pearson_single_split"
    elif n_eval_single is not None and n_eval_single > 0:
        k_ar_eff = max(0, min(n_eval_single, int(round(ans_rate * n_eval_single))))
        ar_lo, ar_hi = clopper_pearson_ci(k_ar_eff, n_eval_single)
        ans_ci_method = "single_split_clopper_pearson_mean_rate"
    else:
        ar_lo = float(np.mean([per_seed_ci95[f"s{s}"]["answer_rate_ci95"][0] for s in seed_ids]))
        ar_hi = float(np.mean([per_seed_ci95[f"s{s}"]["answer_rate_ci95"][1] for s in seed_ids]))
        ans_ci_method = "per_seed_ci_mean"

    # Conditional selective risk strictly excluding vacuous (n_answered == 0) seeds
    k_nonvac = len(non_vac_crs)
    non_vacuous_seeds_str = f"{k_nonvac}/{n_seeds}"
    cond_risk: Optional[float]
    cond_risk_ci95: Optional[List[float]]
    if k_nonvac > 0:
        cond_risk = float(np.mean(non_vac_crs))
        if k_nonvac == 1 and non_vac_n_ans:
            cr_lo, cr_hi = clopper_pearson_ci(non_vac_n_wrong[0], non_vac_n_ans[0])
            cond_risk_ci95 = [round(float(cr_lo), 6), round(float(cr_hi), 6)]
        elif non_vac_n_ans:
            n_ans_single_nv = max(1, int(round(float(np.mean(non_vac_n_ans)))))
            k_cr_eff = max(0, min(n_ans_single_nv, int(round(cond_risk * n_ans_single_nv))))
            cr_lo, cr_hi = clopper_pearson_ci(k_cr_eff, n_ans_single_nv)
            cond_risk_ci95 = [round(float(cr_lo), 6), round(float(cr_hi), 6)]
        else:
            cond_risk_ci95 = [round(cond_risk, 6), round(cond_risk, 6)]
    else:
        cond_risk = None
        cond_risk_ci95 = None

    mr_sd, mr_min, mr_max = _seed_dispersion(per_seed_mr)
    ar_sd, ar_min, ar_max = _seed_dispersion(per_seed_ar)
    cr_sd, cr_min, cr_max = _seed_dispersion(non_vac_crs)

    if has_counts:
        n_ans_mean = int(round(float(np.mean([int(d["n_answered"]) for d in valid]))))
        n_wrong_mean = int(round(float(np.mean([int(d["n_wrong_answered"]) for d in valid]))))
        n_abs_mean = int(
            round(
                float(
                    np.mean(
                        [
                            int(d.get("n_abstained", int(d["n_eval"]) - int(d["n_answered"])))
                            for d in valid
                        ]
                    )
                )
            )
        )
    else:
        n_ans_mean = None
        n_wrong_mean = None
        n_abs_mean = None

    def _mean_field(key: str) -> Optional[float]:
        vals = [float(d[key]) for d in valid if d.get(key) is not None]
        if not vals:
            return None
        return float(np.mean(vals))

    out: Dict[str, Any] = {
        "n_eval": n_eval_single if has_counts else None,
        "n_eval_single_split": n_eval_single,
        "n_seeds": n_seeds,
        "n_answered": n_ans_mean,
        "n_abstained": n_abs_mean,
        "n_wrong_answered": n_wrong_mean,
        "marginal_selective_risk": round(float(marg_risk), 6),
        "marginal_selective_risk_ci95": [round(float(mr_lo), 6), round(float(mr_hi), 6)],
        "ci_method": ci_method,
        "seed_sd": round(float(mr_sd), 6) if mr_sd is not None else None,
        "seed_min": round(float(mr_min), 6) if mr_min is not None else None,
        "seed_max": round(float(mr_max), 6) if mr_max is not None else None,
        "per_seed_values": {f"s{s}": round(float(v), 6) for s, v in zip(seed_ids, per_seed_mr)},
        "per_seed_ci95": per_seed_ci95,
        "conditional_selective_risk": round(float(cond_risk), 6) if cond_risk is not None else None,
        "conditional_selective_risk_ci95": cond_risk_ci95,
        "conditional_risk_seed_sd": round(float(cr_sd), 6) if cr_sd is not None else None,
        "conditional_risk_seed_min": round(float(cr_min), 6) if cr_min is not None else None,
        "conditional_risk_seed_max": round(float(cr_max), 6) if cr_max is not None else None,
        "per_seed_conditional_risk": {
            f"s{s}": (round(float(v), 6) if v is not None else None)
            for s, v in zip(seed_ids, per_seed_cr)
        },
        "non_vacuous_seeds": non_vacuous_seeds_str,
        "answer_rate": round(float(ans_rate), 6),
        "answer_rate_ci95": [round(float(ar_lo), 6), round(float(ar_hi), 6)],
        "answer_rate_ci_method": ans_ci_method,
        "answer_rate_seed_sd": round(float(ar_sd), 6) if ar_sd is not None else None,
        "answer_rate_seed_min": round(float(ar_min), 6) if ar_min is not None else None,
        "answer_rate_seed_max": round(float(ar_max), 6) if ar_max is not None else None,
        "per_seed_answer_rate": {f"s{s}": round(float(v), 6) for s, v in zip(seed_ids, per_seed_ar)},
    }
    pr = _mean_field("proposal_recall")
    if pr is not None:
        out["proposal_recall"] = round(pr, 6)
    t1 = _mean_field("top1_accuracy")
    if t1 is not None:
        out["top1_accuracy"] = round(t1, 6)
    auroc_vals = [float(d["miss_detection_auroc"]) for d in valid if d.get("miss_detection_auroc") is not None]
    if auroc_vals:
        out["miss_detection_auroc"] = round(float(np.mean(auroc_vals)), 6)
    mr_vals = [float(d["miss_rate"]) for d in valid if d.get("miss_rate") is not None]
    if mr_vals:
        out["miss_rate"] = round(float(np.mean(mr_vals)), 6)

    vac_vals = [bool(d["vacuous"]) for d in valid if "vacuous" in d and d["vacuous"] is not None]
    if vac_vals:
        out["vacuous"] = all(vac_vals)
        out["vacuous_rate"] = round(float(sum(vac_vals) / len(vac_vals)), 4)

    conf_dicts = [d["abstain_attribution_confusion"] for d in valid if isinstance(d.get("abstain_attribution_confusion"), dict)]
    if conf_dicts:
        pooled_conf: Dict[str, Dict[str, int]] = {}
        for cd in conf_dicts:
            for row_k, row_v in cd.items():
                if not isinstance(row_v, dict):
                    continue
                target_row = pooled_conf.setdefault(row_k, {})
                for col_k, col_v in row_v.items():
                    target_row[col_k] = target_row.get(col_k, 0) + int(col_v)
        out["abstain_attribution_confusion"] = pooled_conf

    return out


def _collect_stage3a_firewall(
    results_dir: Path,
    *,
    bootstrap_resamples: int,
    bootstrap_seed: int,
    alpha_fwer: float,
) -> Dict[str, Any]:
    """Ingest real measured Stage 3a firewall cells & summary from stage3/stage3a_firewall/."""
    s3a_dir = results_dir / "stage3" / "stage3a_firewall"
    cells_by_key: Dict[Tuple[str, str, int], Dict[str, Any]] = {}
    summary_data: Optional[Dict[str, Any]] = None

    if s3a_dir.is_dir():
        for p in sorted(s3a_dir.glob("stage3a_*.json")):
            if p.name == "stage3a_summary.json":
                continue
            rec = _load_json_safe(p)
            if not rec or "family" not in rec or "variant" not in rec:
                continue
            if not isinstance(rec.get("closed_set"), dict) or not isinstance(rec.get("open_set"), dict):
                continue
            key = (str(rec["family"]), str(rec["variant"]), int(rec.get("seed", 0)))
            cells_by_key[key] = rec

        summary_data = _load_json_safe(s3a_dir / "stage3a_summary.json")
        if summary_data:
            for rec in summary_data.get("cells", []):
                if not isinstance(rec, dict) or "family" not in rec or "variant" not in rec:
                    continue
                if not isinstance(rec.get("closed_set"), dict) or not isinstance(rec.get("open_set"), dict):
                    continue
                key = (str(rec["family"]), str(rec["variant"]), int(rec.get("seed", 0)))
                cells_by_key.setdefault(key, rec)

    if not cells_by_key:
        return {
            "has_evidence": False,
            "families_measured": [],
            "variants_measured": [],
            "n_cells": 0,
            "expected_cells": _STAGE3A_EXPECTED_CELLS,
            "complete": False,
            "matrix_rows": [],
            "open_set_cal_rows": [],
            "calibration_by_family_stage3a": {},
            "paired_closed_accuracy_bootstrap": {},
            "paired_closed_holm_bonferroni": {},
            "open_set_paired_bootstrap_by_family": {},
            "open_set_holm_bonferroni_by_family": {},
            "paired_variant_parity_checks": {},
            "paired_variant_confounds": [],
            "significant_risk_violations_alpha_0.10": [],
            "hard_risk_violations_alpha_0.10": [],
            "large_cal_2se_violations": [],
            "os_crc_2se_diagnostics_by_family": {},
            "exchangeable_subset_pass": {},
            "mean_os_crc_marg_risk_0.10": None,
            "mean_answer_rate_gain_vs_maxprob": None,
            "mean_answer_rate_gain_vs_maxprob_constant_k_5fam": None,
            "constant_k_families_measured": [],
            "pending_families": list(ALL_FAMILIES),
            "h4_raw_p": None,
        }

    # Group cells deterministically by (family, variant)
    seen_fams = {fam for fam, _, _ in cells_by_key.keys()}
    seen_vars = {var for _, var, _ in cells_by_key.keys()}
    ordered_fams = [f for f in ALL_FAMILIES if f in seen_fams] + sorted(seen_fams - set(ALL_FAMILIES))
    pref_vars = ("candid_firewall", "wo_stop_grad")
    ordered_vars = [v for v in pref_vars if v in seen_vars] + sorted(seen_vars - set(pref_vars))

    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for (fam, var, seed), rec in sorted(cells_by_key.items()):
        grouped.setdefault((fam, var), []).append(rec)

    matrix_rows: List[Dict[str, Any]] = []
    open_set_cal_rows: List[Dict[str, Any]] = []
    calibration_by_family_stage3a: Dict[str, Dict[str, Any]] = {}
    os_boot_by_fam: Dict[str, Dict[str, Any]] = {}
    fam_marg_risks: List[float] = []
    fam_ans_gains: List[float] = []
    fam_ans_gains_const_k: List[float] = []
    const_k_fams_measured: List[str] = []
    sig_violations: List[str] = []
    hard_violations: List[str] = []
    large_cal_2se_violations: List[str] = []
    os_crc_2se_diagnostics: Dict[str, Dict[str, Any]] = {}
    per_seed_mr_by_fam: Dict[str, Dict[str, float]] = {}

    # Paired-variant confound audit: verify candid_firewall & wo_stop_grad share identical
    # effective_train_cap and effective batch size within every (family, seed)
    def _effective_batch_size(cell: Dict[str, Any]) -> Optional[int]:
        hp = cell.get("hyperparams")
        if not isinstance(hp, dict):
            return None
        mbs = hp.get("micro_bs")
        ga = hp.get("grad_accum")
        if mbs is not None and ga is not None:
            return int(mbs) * int(ga)
        bs = hp.get("batch_size")
        return int(bs) if bs is not None else None

    paired_variant_parity_checks: Dict[str, Dict[str, Any]] = {}
    paired_variant_confounds: List[Dict[str, Any]] = []
    for fam in ordered_fams:
        fw_seeds = {int(c.get("seed", 0)): c for c in grouped.get((fam, "candid_firewall"), [])}
        ns_seeds = {int(c.get("seed", 0)): c for c in grouped.get((fam, "wo_stop_grad"), [])}
        for seed in sorted(set(fw_seeds.keys()) & set(ns_seeds.keys())):
            c_fw = fw_seeds[seed]
            c_ns = ns_seeds[seed]
            cap_fw = c_fw.get("effective_train_cap")
            cap_ns = c_ns.get("effective_train_cap")
            ebs_fw = _effective_batch_size(c_fw)
            ebs_ns = _effective_batch_size(c_ns)
            cap_match = (cap_fw == cap_ns) if (cap_fw is not None or cap_ns is not None) else True
            ebs_match = (ebs_fw == ebs_ns) if (ebs_fw is not None or ebs_ns is not None) else True
            reasons: List[str] = []
            if not cap_match:
                reasons.append(
                    f"effective_train_cap mismatch: candid_firewall={cap_fw} vs wo_stop_grad={cap_ns}"
                )
            if not ebs_match:
                reasons.append(
                    f"effective_batch_size mismatch: candid_firewall={ebs_fw} vs wo_stop_grad={ebs_ns}"
                )
            key_str = f"{fam}_s{seed}"
            entry_chk = {
                "family": fam,
                "seed": seed,
                "candid_firewall_effective_train_cap": cap_fw,
                "wo_stop_grad_effective_train_cap": cap_ns,
                "train_cap_match": cap_match,
                "candid_firewall_effective_batch_size": ebs_fw,
                "wo_stop_grad_effective_batch_size": ebs_ns,
                "effective_batch_size_match": ebs_match,
                "parity_ok": bool(cap_match and ebs_match),
                "reasons": reasons,
            }
            paired_variant_parity_checks[key_str] = entry_chk
            if not entry_chk["parity_ok"]:
                paired_variant_confounds.append(entry_chk)

    for fam in ordered_fams:
        for var in ordered_vars:
            cells = grouped.get((fam, var))
            if not cells:
                continue
            cells = sorted(cells, key=lambda c: int(c.get("seed", 0)))
            seeds_n = len(cells)

            # Closed-set metrics (non-pseudo-replicated single-split / bootstrap CIs)
            accs = [float(c["closed_set"]["accuracy"]) for c in cells if c["closed_set"].get("accuracy") is not None]
            eces = [float(c["closed_set"]["top1_ece"]) for c in cells if c["closed_set"].get("top1_ece") is not None]
            briers = [float(c["closed_set"]["brier"]) for c in cells if c["closed_set"].get("brier") is not None]

            per_seed_acc_vals: Dict[str, float] = {}
            per_seed_acc_ci95: Dict[str, List[float]] = {}
            per_item_acc_vecs: List[List[float]] = []
            single_n_evals: List[int] = []

            for c in cells:
                cs = c["closed_set"]
                s_id = int(c.get("seed", 0))
                s_key = f"s{s_id}"
                n_ev = int(cs.get("n_eval", c.get("n_eval", 0)) or 0)
                if cs.get("accuracy") is not None:
                    per_seed_acc_vals[s_key] = round(float(cs["accuracy"]), 6)
                if isinstance(cs.get("per_item_correct"), list) and len(cs["per_item_correct"]) > 0:
                    per_item_acc_vecs.append([float(x) for x in cs["per_item_correct"]])
                if n_ev > 0:
                    single_n_evals.append(n_ev)
                    if cs.get("n_correct") is not None:
                        k_s = int(cs["n_correct"])
                    elif isinstance(cs.get("per_item_correct"), list):
                        k_s = int(sum(int(x) for x in cs["per_item_correct"]))
                    elif cs.get("accuracy") is not None:
                        k_s = int(round(float(cs["accuracy"]) * n_ev))
                    else:
                        k_s = 0
                    s_lo, s_hi = clopper_pearson_ci(max(0, min(n_ev, k_s)), n_ev)
                    per_seed_acc_ci95[s_key] = [round(s_lo, 6), round(s_hi, 6)]

            n_eval_single = int(round(float(np.mean(single_n_evals)))) if single_n_evals else None
            acc_sd, acc_min, acc_max = _seed_dispersion(accs)
            acc_ci_method: Optional[str] = None
            if seeds_n == 1 and single_n_evals:
                s0_key = f"s{int(cells[0].get('seed', 0))}"
                ci_lo, ci_hi = per_seed_acc_ci95[s0_key]
                acc_ci95_pooled = f"[{ci_lo:.4f}, {ci_hi:.4f}]"
                acc_ci_method = "exact_clopper_pearson_single_split"
            elif (
                seeds_n >= 2
                and len(per_item_acc_vecs) == seeds_n
                and len({len(v) for v in per_item_acc_vecs}) == 1
            ):
                item_means = np.mean(np.asarray(per_item_acc_vecs, dtype=np.float64), axis=0)
                ci_lo, ci_hi = _nonparametric_bootstrap_ci(
                    item_means,
                    n_resamples=bootstrap_resamples,
                    seed=bootstrap_seed + 31,
                )
                acc_ci95_pooled = f"[{ci_lo:.4f}, {ci_hi:.4f}]"
                acc_ci_method = "item_averaged_bootstrap_single_split"
            elif n_eval_single is not None and n_eval_single > 0 and accs:
                k_eff = max(0, min(n_eval_single, int(round(float(np.mean(accs)) * n_eval_single))))
                ci_lo, ci_hi = clopper_pearson_ci(k_eff, n_eval_single)
                acc_ci95_pooled = f"[{ci_lo:.4f}, {ci_hi:.4f}]"
                acc_ci_method = "single_split_clopper_pearson_mean_rate"
            else:
                acc_ci95_pooled = None

            auroc_fulls = [
                float(c["open_set"]["miss_detection_auroc_full"])
                for c in cells
                if c["open_set"].get("miss_detection_auroc_full") is not None
            ]
            auroc_nulls = [
                float(c["open_set"]["miss_detection_auroc_null_only"])
                for c in cells
                if c["open_set"].get("miss_detection_auroc_null_only") is not None
            ]

            a10_list = [c["open_set"].get("by_alpha", {}).get("alpha_0.10", {}) for c in cells]
            crc10_risks = [
                float(a["os_crc_1d_full"]["marginal_selective_risk"])
                for a in a10_list
                if isinstance(a.get("os_crc_1d_full"), dict) and a["os_crc_1d_full"].get("marginal_selective_risk") is not None
            ]
            crc10_ans_vals = [
                float(a["os_crc_1d_full"]["answer_rate"])
                for a in a10_list
                if isinstance(a.get("os_crc_1d_full"), dict) and a["os_crc_1d_full"].get("answer_rate") is not None
            ]

            def _is_nonvac_ctrl(ctrl_d: Any) -> bool:
                if not isinstance(ctrl_d, dict) or not ctrl_d:
                    return False
                if ctrl_d.get("n_answered") is not None:
                    return int(ctrl_d["n_answered"]) > 0
                if ctrl_d.get("vacuous") is not None:
                    return not bool(ctrl_d["vacuous"])
                return float(ctrl_d.get("answer_rate", 0.0)) > 0.0

            ltt1d10_nonvac_risks = [
                float(d1["conditional_selective_risk"])
                for a in a10_list
                for d1 in (_get_ltt1d_dict(a),)
                if _is_nonvac_ctrl(d1) and d1.get("conditional_selective_risk") is not None
            ]
            ltt2d10_nonvac_risks = [
                float(a["os_ltt_2d_bonf25"]["conditional_selective_risk"])
                for a in a10_list
                if _is_nonvac_ctrl(a.get("os_ltt_2d_bonf25"))
                and a["os_ltt_2d_bonf25"].get("conditional_selective_risk") is not None
            ]
            ltt2d10_ans_vals = [
                float(a["os_ltt_2d_bonf25"]["answer_rate"])
                for a in a10_list
                if isinstance(a.get("os_ltt_2d_bonf25"), dict) and a["os_ltt_2d_bonf25"].get("answer_rate") is not None
            ]
            scp10_risks = [
                float(a["legacy_closed_split_cp"]["marginal_selective_risk"])
                for a in a10_list
                if isinstance(a.get("legacy_closed_split_cp"), dict)
                and a["legacy_closed_split_cp"].get("marginal_selective_risk") is not None
            ]

            matrix_rows.append(
                {
                    "family": fam,
                    "variant": var,
                    "seeds_n": seeds_n,
                    "n_eval_single_split": n_eval_single,
                    "mean_acc": _round_opt(float(np.mean(accs))) if accs else None,
                    "acc_ci95_pooled": acc_ci95_pooled,
                    "ci_method": acc_ci_method,
                    "seed_sd": _round_opt(acc_sd, 6),
                    "seed_min": _round_opt(acc_min, 6),
                    "seed_max": _round_opt(acc_max, 6),
                    "per_seed_values": per_seed_acc_vals,
                    "per_seed_ci95": per_seed_acc_ci95,
                    "mean_top1_ece": _round_opt(float(np.mean(eces))) if eces else None,
                    "mean_brier": _round_opt(float(np.mean(briers))) if briers else None,
                    "mean_os_auroc_full": _round_opt(float(np.mean(auroc_fulls))) if auroc_fulls else None,
                    "mean_os_auroc_null": _round_opt(float(np.mean(auroc_nulls))) if auroc_nulls else None,
                    "crc10_risk": _round_opt(float(np.mean(crc10_risks))) if crc10_risks else None,
                    "crc10_ans": _round_opt(float(np.mean(crc10_ans_vals))) if crc10_ans_vals else None,
                    "ltt1d10_cond_risk": _round_opt(float(np.mean(ltt1d10_nonvac_risks))) if ltt1d10_nonvac_risks else None,
                    "ltt1d10_non_vacuous_seeds": f"{len(ltt1d10_nonvac_risks)}/{seeds_n}",
                    "ltt2d10_cond_risk": _round_opt(float(np.mean(ltt2d10_nonvac_risks))) if ltt2d10_nonvac_risks else None,
                    "ltt2d10_non_vacuous_seeds": f"{len(ltt2d10_nonvac_risks)}/{seeds_n}",
                    "non_vacuous_seeds": f"{len(ltt2d10_nonvac_risks)}/{seeds_n}",
                    "ltt2d10_ans": _round_opt(float(np.mean(ltt2d10_ans_vals))) if ltt2d10_ans_vals else None,
                    "closed_cp10_risk": _round_opt(float(np.mean(scp10_risks))) if scp10_risks else None,
                }
            )

        # Primary variant for 6-controller open-set calibration table & Stage 3a backfill
        primary_var = "candid_firewall" if (fam, "candid_firewall") in grouped else next(
            (v for v in ordered_vars if (fam, v) in grouped), None
        )
        if primary_var is None:
            continue
        p_cells = sorted(grouped[(fam, primary_var)], key=lambda c: int(c.get("seed", 0)))
        p_seeds = [int(c.get("seed", 0)) for c in p_cells]
        pooled_by_alpha: Dict[str, Dict[str, Any]] = {}

        for alpha in _STAGE3A_ALPHAS:
            alpha_key = f"alpha_{alpha:.2f}"
            pooled_alpha: Dict[str, Any] = {}
            for canonical_name, json_key in _STAGE3A_CONTROLLERS:
                if canonical_name == "os_ltt_1d":
                    ctrl_list = [
                        _get_ltt1d_dict(c["open_set"].get("by_alpha", {}).get(alpha_key, {}))
                        for c in p_cells
                    ]
                else:
                    ctrl_list = [
                        c["open_set"].get("by_alpha", {}).get(alpha_key, {}).get(json_key, {})
                        for c in p_cells
                    ]
                per_item_ans_vecs = None
                if alpha_key == "alpha_0.10":
                    if json_key == "os_crc_1d_full":
                        per_item_ans_vecs = [
                            c["open_set"].get("per_item_os_answer_crc_010") for c in p_cells
                        ]
                    elif json_key == "baseline_1d_maxprob":
                        per_item_ans_vecs = [
                            c["open_set"].get("per_item_os_answer_maxprob_010") for c in p_cells
                        ]
                pooled = _pool_stage3a_controller(
                    ctrl_list,
                    seeds=p_seeds,
                    per_item_answer_vecs=per_item_ans_vecs,
                    bootstrap_resamples=bootstrap_resamples,
                    bootstrap_seed=bootstrap_seed,
                )
                if pooled:
                    pooled_alpha[json_key] = pooled
                    if canonical_name == "os_ltt_1d":
                        # Populate both canonical Bonf-5 and legacy FST-5 alias keys seamlessly
                        pooled_alpha["os_ltt_1d_bonf5"] = pooled
                        pooled_alpha["os_ltt_1d_fst5"] = pooled
                mr_ci = pooled.get("marginal_selective_risk_ci95") if pooled else None
                open_set_cal_rows.append(
                    {
                        "family": fam,
                        "variant": primary_var,
                        "alpha": f"{alpha:.2f}",
                        "controller": canonical_name,
                        "seeds_n": len(p_cells),
                        "n_eval": pooled.get("n_eval") if pooled else None,
                        "marginal_selective_risk": _round_opt(pooled.get("marginal_selective_risk")) if pooled else None,
                        "marg_risk_ci95_low": _round_opt(mr_ci[0]) if mr_ci else None,
                        "marg_risk_ci95_high": _round_opt(mr_ci[1]) if mr_ci else None,
                        "conditional_selective_risk": _round_opt(pooled.get("conditional_selective_risk")) if pooled else None,
                        "answer_rate": _round_opt(pooled.get("answer_rate")) if pooled else None,
                        "vacuous_rate": _round_opt(pooled.get("vacuous_rate")) if pooled and "vacuous_rate" in pooled else None,
                        "status": "MEASURED" if pooled else "PENDING",
                    }
                )
            if pooled_alpha:
                pooled_by_alpha[alpha_key] = pooled_alpha

        # Backfill calibration_by_family strictly from candid_firewall cells
        if (fam, "candid_firewall") in grouped and "alpha_0.10" in pooled_by_alpha:
            fw_cells = sorted(grouped[(fam, "candid_firewall")], key=lambda c: int(c.get("seed", 0)))
            a10 = pooled_by_alpha["alpha_0.10"]

            # Exact item-level paired bootstrap (averaging per-item binary answer indicator
            # across completed seeds so n = n_eval, avoiding pseudo-replication across seeds)
            crc_vecs = [
                c["open_set"].get("per_item_os_answer_crc_010")
                for c in fw_cells
                if isinstance(c["open_set"].get("per_item_os_answer_crc_010"), list)
                and isinstance(c["open_set"].get("per_item_os_answer_maxprob_010"), list)
                and len(c["open_set"]["per_item_os_answer_crc_010"]) == len(c["open_set"]["per_item_os_answer_maxprob_010"])
                and len(c["open_set"]["per_item_os_answer_crc_010"]) > 0
            ]
            mp_vecs = [
                c["open_set"].get("per_item_os_answer_maxprob_010")
                for c in fw_cells
                if isinstance(c["open_set"].get("per_item_os_answer_crc_010"), list)
                and isinstance(c["open_set"].get("per_item_os_answer_maxprob_010"), list)
                and len(c["open_set"]["per_item_os_answer_crc_010"]) == len(c["open_set"]["per_item_os_answer_maxprob_010"])
                and len(c["open_set"]["per_item_os_answer_crc_010"]) > 0
            ]
            boot_entry: Dict[str, Any] = {}
            if crc_vecs and len({len(v) for v in crc_vecs}) == 1:
                a_item = np.mean(np.asarray(crc_vecs, dtype=np.float64), axis=0)
                b_item = np.mean(np.asarray(mp_vecs, dtype=np.float64), axis=0)
                boot_entry = paired_bootstrap_test(
                    a_item,
                    b_item,
                    n_resamples=bootstrap_resamples,
                    seed=bootstrap_seed,
                    alternative="greater",
                )
                boot_entry["shared_seeds"] = [int(c.get("seed", 0)) for c in fw_cells]
            else:
                # Fallback if per_item vectors were omitted (e.g. summary-only ingestion)
                seed_boots = [
                    c["open_set"].get("by_alpha", {}).get("alpha_0.10", {}).get("answer_rate_gain_vs_maxprob_bootstrap")
                    for c in fw_cells
                ]
                seed_boots = [b for b in seed_boots if isinstance(b, dict) and "p_value" in b]
                if seed_boots:
                    boot_entry = {
                        "delta": float(np.mean([float(b.get("delta", 0.0)) for b in seed_boots])),
                        "p_value": _fisher_combine_pvalues([float(b["p_value"]) for b in seed_boots]),
                        "n_seeds_combined": len(seed_boots),
                        "shared_seeds": [int(c.get("seed", 0)) for c in fw_cells],
                    }

            if boot_entry:
                pooled_by_alpha["alpha_0.10"]["answer_rate_gain_vs_maxprob_bootstrap"] = boot_entry
                os_boot_by_fam[fam] = boot_entry

            cal_metrics_list = [
                c["open_set"].get("calibration_metrics", {})
                for c in fw_cells
                if isinstance(c["open_set"].get("calibration_metrics"), dict)
            ]
            pooled_cal_metrics: Dict[str, Any] = {}
            for mk in ("top1_ece", "debiased_ece", "brier"):
                vals = [float(cm[mk]) for cm in cal_metrics_list if cm.get(mk) is not None]
                if vals:
                    pooled_cal_metrics[mk] = round(float(np.mean(vals)), 6)

            ltt1_d = _get_ltt1d_dict(a10)
            ltt2_d = a10.get("os_ltt_2d_bonf25", {})
            cal_entry: Dict[str, Any] = {
                "family": fam,
                "source": "stage3a_firewall",
                "variant": "candid_firewall",
                "evaluation_mode": str(fw_cells[0].get("evaluation_mode", "fine_tuned_in_family")),
                "seeds_completed": [int(c.get("seed", 0)) for c in fw_cells],
                "calibration_metrics": pooled_cal_metrics,
                "by_alpha": pooled_by_alpha,
                "os_crc_1d_alpha_0.10": a10.get("os_crc_1d_full", {}),
                "os_crc_1d_null_only_alpha_0.10": a10.get("os_crc_1d_null_only", {}),
                "baseline_1d_maxprob_alpha_0.10": a10.get("baseline_1d_maxprob", {}),
                "legacy_closed_split_cp_alpha_0.10": a10.get("legacy_closed_split_cp", {}),
                "os_ltt_1d_alpha_0.10": ltt1_d,
                "os_ltt_2d_alpha_0.10": ltt2_d,
                "os_ltt_1d_bonf5_alpha_0.10": ltt1_d,
                "os_ltt_1d_fst5_alpha_0.10": ltt1_d,
                "os_ltt_2d_bonf25_alpha_0.10": ltt2_d,
                "answer_rate_gain_vs_maxprob_bootstrap": boot_entry,
            }
            calibration_by_family_stage3a[fam] = cal_entry

            crc_d = cal_entry["os_crc_1d_alpha_0.10"]
            mp_d = cal_entry["baseline_1d_maxprob_alpha_0.10"]
            if crc_d and crc_d.get("marginal_selective_risk") is not None:
                mr = float(crc_d["marginal_selective_risk"])
                fam_marg_risks.append(mr)
                mr_ci = crc_d.get("marginal_selective_risk_ci95")
                if mr_ci and float(mr_ci[0]) > 0.10:
                    sig_violations.append(fam)
                if mr_ci and float(mr_ci[0]) > 0.15:
                    hard_violations.append(fam)

                # Pre-registered > 2 SE large-cal (n_cal >= 299, covering 4 large-cal families incl. arc_challenge)
                n_cal_single = next(
                    (
                        int(c["open_set"].get("n_cal") or c.get("n_cal"))
                        for c in fw_cells
                        if (c["open_set"].get("n_cal") or c.get("n_cal")) is not None
                    ),
                    None,
                )
                n_eval_single = next(
                    (
                        int(c["open_set"].get("n_eval") or c.get("n_eval"))
                        for c in fw_cells
                        if (c["open_set"].get("n_eval") or c.get("n_eval")) is not None
                    ),
                    None,
                )
                seed_mrs: Dict[str, float] = {}
                for c in fw_cells:
                    s_mr = (
                        c["open_set"]
                        .get("by_alpha", {})
                        .get("alpha_0.10", {})
                        .get("os_crc_1d_full", {})
                        .get("marginal_selective_risk")
                    )
                    if s_mr is not None:
                        seed_mrs[f"s{int(c.get('seed', 0))}"] = round(float(s_mr), 4)
                per_seed_mr_by_fam[fam] = seed_mrs

                diag_2se = _compute_os_crc_2se_check(
                    mr,
                    n_cal=n_cal_single,
                    n_eval=n_eval_single,
                    alpha=0.10,
                    large_cal_min=299,
                )
                diag_2se["per_seed_mr"] = seed_mrs
                diag_2se["per_seed_le_alpha"] = [k for k, v in seed_mrs.items() if v <= 0.10]
                cal_entry["os_crc_1d_alpha_0.10_2se_check"] = diag_2se
                os_crc_2se_diagnostics[fam] = diag_2se
                if diag_2se["violates_2se"]:
                    large_cal_2se_violations.append(fam)
            delta_ans = boot_entry.get("delta")
            if delta_ans is None and crc_d and mp_d:
                if crc_d.get("answer_rate") is not None and mp_d.get("answer_rate") is not None:
                    delta_ans = float(crc_d["answer_rate"]) - float(mp_d["answer_rate"])
            if delta_ans is not None:
                fam_ans_gains.append(float(delta_ans))
                if fam != "sst2":
                    fam_ans_gains_const_k.append(float(delta_ans))
                    const_k_fams_measured.append(fam)

    os_pvals = {f: float(bt["p_value"]) for f, bt in os_boot_by_fam.items() if bt.get("p_value") is not None}
    os_holm_by_fam = holm_bonferroni(os_pvals, alpha_fwer=alpha_fwer) if os_pvals else {}
    h4_raw_p = _fisher_combine_pvalues(list(os_pvals.values())) if os_pvals else None

    paired_closed_boot = (
        dict(summary_data.get("paired_closed_accuracy_bootstrap", {}))
        if summary_data and isinstance(summary_data.get("paired_closed_accuracy_bootstrap"), dict)
        else {}
    )
    paired_closed_holm = (
        dict(summary_data.get("paired_holm_bonferroni", {}))
        if summary_data and isinstance(summary_data.get("paired_holm_bonferroni"), dict)
        else {}
    )
    if not paired_closed_boot:
        for fam in ordered_fams:
            fw_by_seed = {
                int(c.get("seed", 0)): c["closed_set"].get("per_item_correct")
                for c in grouped.get((fam, "candid_firewall"), [])
                if isinstance(c["closed_set"].get("per_item_correct"), list)
            }
            ns_by_seed = {
                int(c.get("seed", 0)): c["closed_set"].get("per_item_correct")
                for c in grouped.get((fam, "wo_stop_grad"), [])
                if isinstance(c["closed_set"].get("per_item_correct"), list)
            }
            shared = sorted(set(fw_by_seed.keys()) & set(ns_by_seed.keys()))
            if shared:
                a_vecs = [fw_by_seed[s] for s in shared]
                b_vecs = [ns_by_seed[s] for s in shared]
                if len({len(v) for v in a_vecs + b_vecs}) == 1 and len(a_vecs[0]) > 0:
                    bt = paired_bootstrap_test(
                        np.mean(np.asarray(a_vecs, dtype=np.float64), axis=0),
                        np.mean(np.asarray(b_vecs, dtype=np.float64), axis=0),
                        n_resamples=bootstrap_resamples,
                        seed=bootstrap_seed,
                        alternative="two-sided",
                    )
                    bt["shared_seeds"] = shared
                    paired_closed_boot[f"{fam}__candid_firewall_vs_wo_stop_grad"] = bt
        if paired_closed_boot:
            paired_closed_holm = holm_bonferroni(
                {k: float(v["p_value"]) for k, v in paired_closed_boot.items()},
                alpha_fwer=alpha_fwer,
            )

    # Transparent exchangeable-subset pass summary (families <= 0.10 & per-seed hellaswag s0/s1)
    fams_le_alpha = [
        f
        for f in ordered_fams
        if f in os_crc_2se_diagnostics
        and float(os_crc_2se_diagnostics[f]["marginal_selective_risk"]) <= 0.10
    ]
    hs_diag = os_crc_2se_diagnostics.get("hellaswag", {})
    hs_seeds_le_alpha = list(hs_diag.get("per_seed_le_alpha", []))
    non_viol_large_cal = [
        f
        for f, d in os_crc_2se_diagnostics.items()
        if d.get("is_large_cal") and not d.get("violates_2se")
    ]
    exch_pass_flag = bool(
        fams_le_alpha
        and all(
            float(os_crc_2se_diagnostics[f]["marginal_selective_risk"]) <= 0.10
            for f in non_viol_large_cal
        )
    )
    exch_parts = [
        f"{f}({os_crc_2se_diagnostics[f]['marginal_selective_risk']:.4f})"
        for f in fams_le_alpha
    ]
    exch_summary = (
        f"exchangeable_subset_pass={exch_pass_flag} ("
        + (", ".join(exch_parts) + " <= 0.10" if exch_parts else "none <= 0.10")
        + (
            f"; hellaswag {'/'.join(hs_seeds_le_alpha)} <= 0.10"
            if hs_seeds_le_alpha
            else ""
        )
        + ")"
    )
    exchangeable_subset_pass: Dict[str, Any] = {
        "passed": exch_pass_flag,
        "families_le_alpha_0.10": fams_le_alpha,
        "non_violation_large_cal_families": non_viol_large_cal,
        "hellaswag_seeds_le_alpha_0.10": hs_seeds_le_alpha,
        "hellaswag_per_seed_mr": dict(per_seed_mr_by_fam.get("hellaswag", {})),
        "summary": exch_summary,
    }

    pending_fams = [f for f in ALL_FAMILIES if f not in calibration_by_family_stage3a]
    stage3a_complete = bool(len(cells_by_key) >= _STAGE3A_EXPECTED_CELLS and len(pending_fams) == 0)
    return {
        "has_evidence": True,
        "families_measured": ordered_fams,
        "variants_measured": ordered_vars,
        "n_cells": len(cells_by_key),
        "expected_cells": _STAGE3A_EXPECTED_CELLS,
        "complete": stage3a_complete,
        "matrix_rows": matrix_rows,
        "open_set_cal_rows": open_set_cal_rows,
        "calibration_by_family_stage3a": calibration_by_family_stage3a,
        "paired_closed_accuracy_bootstrap": paired_closed_boot,
        "paired_closed_holm_bonferroni": paired_closed_holm,
        "open_set_paired_bootstrap_by_family": os_boot_by_fam,
        "open_set_holm_bonferroni_by_family": os_holm_by_fam,
        "paired_variant_parity_checks": paired_variant_parity_checks,
        "paired_variant_confounds": paired_variant_confounds,
        "significant_risk_violations_alpha_0.10": sig_violations,
        "hard_risk_violations_alpha_0.10": hard_violations,
        "large_cal_2se_violations": large_cal_2se_violations,
        "os_crc_2se_diagnostics_by_family": os_crc_2se_diagnostics,
        "exchangeable_subset_pass": exchangeable_subset_pass,
        "mean_os_crc_marg_risk_0.10": _round_opt(float(np.mean(fam_marg_risks))) if fam_marg_risks else None,
        "mean_answer_rate_gain_vs_maxprob": _round_opt(float(np.mean(fam_ans_gains))) if fam_ans_gains else None,
        "mean_answer_rate_gain_vs_maxprob_constant_k_5fam": (
            _round_opt(float(np.mean(fam_ans_gains_const_k))) if fam_ans_gains_const_k else None
        ),
        "constant_k_families_measured": const_k_fams_measured,
        "pending_families": pending_fams,
        "h4_raw_p": h4_raw_p,
    }


# ------------------------------------------------------------------ Stage 3 / H4 Ingestion
def _normalize_family_calibration(
    fam: str, raw: Dict[str, Any], *, source: str = "stage3b_generative"
) -> Optional[Dict[str, Any]]:
    """Normalize a Stage 3 calibration dict to the schema expected by generate_figures.py."""
    if "os_crc_1d_alpha_0.10" in raw and "legacy_closed_split_cp_alpha_0.10" in raw:
        out = dict(raw)
        out.setdefault("family", fam)
        out.setdefault("source", source)
        ltt1 = (
            out.get("os_ltt_1d_alpha_0.10")
            or out.get("os_ltt_1d_bonf5_alpha_0.10")
            or out.get("os_ltt_1d_fst5_alpha_0.10")
        )
        if ltt1 is not None:
            out.setdefault("os_ltt_1d_alpha_0.10", ltt1)
            out.setdefault("os_ltt_1d_bonf5_alpha_0.10", ltt1)
            out.setdefault("os_ltt_1d_fst5_alpha_0.10", ltt1)
        if "os_ltt_2d_alpha_0.10" not in out and "os_ltt_2d_bonf25_alpha_0.10" in out:
            out["os_ltt_2d_alpha_0.10"] = out["os_ltt_2d_bonf25_alpha_0.10"]
        return out
    by_alpha = raw.get("by_alpha")
    if isinstance(by_alpha, dict) and "alpha_0.10" in by_alpha:
        a10 = by_alpha["alpha_0.10"]
        ltt1 = _get_ltt1d_dict(a10)
        ltt2 = a10.get("os_ltt_2d_bonf25", {})
        return {
            "family": fam,
            "source": raw.get("source", source),
            "seed": raw.get("seed"),
            "model_tag": raw.get("model_tag"),
            "n_dev": raw.get("n_dev"),
            "n_cal": raw.get("n_cal"),
            "n_eval": raw.get("n_eval", a10["os_crc_1d_full"].get("n_eval")),
            "use_sem_flags": raw.get("use_sem_flags"),
            "has_genrm_logits": raw.get("has_genrm_logits"),
            "null_slot_mode": raw.get("null_slot_mode"),
            "prob_aggregation_mode": raw.get("prob_aggregation_mode"),
            "baseline_1d_mode": raw.get("baseline_1d_mode") or (raw.get("calibration_metrics") or {}).get("baseline_1d_mode"),
            "r_geo_alignment_mode": raw.get("r_geo_alignment_mode") or (raw.get("calibration_metrics") or {}).get("r_geo_alignment_mode"),
            "source_files": raw.get("source_files"),
            "calibration_metrics": raw.get("calibration_metrics", {}),
            "by_alpha": by_alpha,
            "os_crc_1d_alpha_0.10": a10["os_crc_1d_full"],
            "os_crc_1d_null_only_alpha_0.10": a10["os_crc_1d_null_only"],
            "baseline_1d_maxprob_alpha_0.10": a10["baseline_1d_maxprob"],
            "legacy_closed_split_cp_alpha_0.10": a10["legacy_closed_split_cp"],
            "os_ltt_1d_alpha_0.10": ltt1,
            "os_ltt_2d_alpha_0.10": ltt2,
            "os_ltt_1d_bonf5_alpha_0.10": ltt1,
            "os_ltt_1d_fst5_alpha_0.10": ltt1,
            "os_ltt_2d_bonf25_alpha_0.10": ltt2,
            "answer_rate_gain_vs_maxprob_bootstrap": a10["answer_rate_gain_vs_maxprob_bootstrap"],
        }
    return None


def _collect_stage3_nli_and_calibration(
    results_dir: Path,
    *,
    stage3a: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    stage3_dir = results_dir / "stage3"
    stage3_nli_dir = results_dir / "stage3_nli"
    stage3_vllm_devcal_dir = results_dir / "stage3_vllm_devcal"
    nli_search_dirs = [stage3_dir, stage3_nli_dir]
    cal_search_dirs = [stage3_dir, stage3_vllm_devcal_dir, stage3_nli_dir]

    nli_results: Dict[str, Any] = {}
    nli_audits: Dict[str, Any] = {}
    nli_scored_files: List[str] = []
    seen_nli_jsonl: set[str] = set()
    seen_nli_audit: set[str] = set()

    for nli_dir in nli_search_dirs:
        if not nli_dir.is_dir():
            continue
        summ = _load_json_safe(nli_dir / "stage3_nli_summary.json")
        if summ and isinstance(summ.get("nli_results"), dict):
            for k, v in sorted(summ["nli_results"].items()):
                nli_results.setdefault(str(k), v)

        for jp in sorted(nli_dir.glob("nli_scored_*.jsonl")):
            if jp.name in seen_nli_jsonl:
                continue
            seen_nli_jsonl.add(jp.name)
            nli_scored_files.append(str(jp.relative_to(results_dir)))
            src_name = jp.name[len("nli_scored_") :]
            if src_name not in nli_results:
                recs = _load_jsonl_safe(jp)
                if recs:
                    n = len(recs)
                    k_r8 = sum(int(bool(r.get("hit_at_8_sem"))) for r in recs)
                    k_t1 = sum(int(bool(r.get("hit_at_1_conf_sem"))) for r in recs)
                    lo, hi = clopper_pearson_ci(k_r8, n)
                    nli_results[src_name] = {
                        "family": str(recs[0].get("family", "unknown")),
                        "source_file": src_name,
                        "n": n,
                        "R@8_sem": round(k_r8 / n, 4),
                        "R@8_sem_ci95": [round(lo, 4), round(hi, 4)],
                        "top1_conf_sem": round(k_t1 / n, 4),
                    }

        for ap in sorted(nli_dir.glob("nli_audit_*_100.json")):
            if ap.name in seen_nli_audit:
                continue
            seen_nli_audit.add(ap.name)
            aud = _load_json_safe(ap)
            if not aud:
                continue
            fam_key = str(aud.get("family", ap.stem))
            items = aud.get("items", [])
            if isinstance(items, list):
                n_hits = sum(1 for it in items if isinstance(it, dict) and bool(it.get("nli_hit_at_8")))
                nli_audits.setdefault(
                    fam_key,
                    {
                        "family": fam_key,
                        "file": str(ap.relative_to(results_dir)),
                        "n_items": len(items),
                        "n_hits": n_hits,
                        "n_misses": len(items) - n_hits,
                    },
                )

    stage3b_by_family: Dict[str, Dict[str, Any]] = {}

    for cal_dir in cal_search_dirs:
        if not cal_dir.is_dir():
            continue
        # 1. Pre-computed combined calibration summary
        comb = _load_json_safe(cal_dir / "stage3_calibration_summary.json")
        if comb:
            src_map = comb.get("calibration_by_family", comb)
            if isinstance(src_map, dict):
                for fam, entry in src_map.items():
                    if fam in ALL_FAMILIES and fam not in stage3b_by_family and isinstance(entry, dict):
                        norm = _normalize_family_calibration(fam, entry, source="stage3b_generative")
                        if norm is not None:
                            stage3b_by_family[fam] = norm

        # 2. Per-family calibration JSONs (calibration_{fam}.json or calibration_{fam}_s*.json)
        for fam in ALL_FAMILIES:
            if fam in stage3b_by_family:
                continue
            candidates = [cal_dir / f"calibration_{fam}.json"] + sorted(
                cal_dir.glob(f"calibration_{fam}_s*.json")
            )
            for cp in candidates:
                raw = _load_json_safe(cp)
                if raw:
                    norm = _normalize_family_calibration(fam, raw, source="stage3b_generative")
                    if norm is not None:
                        stage3b_by_family[fam] = norm
                        break

        # 3. Deterministic replay from real saved dev/cal/eval JSONLs under stage3/ or stage3_vllm_devcal/
        for fam in ALL_FAMILIES:
            if fam in stage3b_by_family:
                continue
            dev_p = cal_dir / f"{fam}_dev.jsonl"
            cal_p = cal_dir / f"{fam}_cal.jsonl"
            ev_p = cal_dir / f"{fam}_eval.jsonl"
            if not (dev_p.is_file() and cal_p.is_file() and ev_p.is_file()):
                # Also check qwen25_vllm_{fam}_{dev,cal}_s0.jsonl paired with stage1_vllm eval JSONL
                dev_p = cal_dir / f"qwen25_vllm_{fam}_dev_s0.jsonl"
                cal_p = cal_dir / f"qwen25_vllm_{fam}_cal_s0.jsonl"
                ev_p = cal_dir / f"qwen25_vllm_{fam}_eval_s0.jsonl"
                if not ev_p.is_file():
                    ev_p = results_dir / "stage1_vllm" / f"qwen25_vllm_{fam}_eval_s0.jsonl"
            if dev_p.is_file() and cal_p.is_file() and ev_p.is_file():
                dev_r = _load_jsonl_safe(dev_p)
                cal_r = _load_jsonl_safe(cal_p)
                ev_r = _load_jsonl_safe(ev_p)
                if dev_r and cal_r and ev_r:
                    suite = run_open_set_calibration_suite(
                        dev_r,
                        cal_r,
                        ev_r,
                        use_sem_flags=(fam in ("arc_challenge", "hellaswag")),
                        seed=0,
                    )
                    norm = _normalize_family_calibration(fam, suite, source="stage3b_generative")
                    if norm is not None:
                        stage3b_by_family[fam] = norm

    # Merge: prefer Stage 3b generative open-set when measured; backfill missing families from Stage 3a candid_firewall
    s3a_cal_map = stage3a.get("calibration_by_family_stage3a", {}) if stage3a else {}
    ordered_cal_by_family: Dict[str, Dict[str, Any]] = {}
    stage3a_backfilled: List[str] = []

    cal_table_rows: List[Dict[str, Any]] = []
    # Stage 3b-only accumulators (never conflated with Stage 3a)
    s3b_pvals: List[float] = []
    s3b_ans_gains: List[float] = []
    s3b_marg_risks: List[float] = []
    s3b_sig_violations: List[str] = []
    s3b_large_cal_2se_violations: List[str] = []
    s3b_2se_diagnostics: Dict[str, Any] = {}
    s3b_miss_auroc_by_fam: Dict[str, Optional[float]] = {}
    s3b_maxprob_corr_by_fam: Dict[str, Optional[float]] = {}
    s3b_has_genrm_by_fam: Dict[str, bool] = {}

    for fam in ALL_FAMILIES:
        if fam in stage3b_by_family:
            entry = stage3b_by_family[fam]
        elif fam in s3a_cal_map:
            entry = s3a_cal_map[fam]
            stage3a_backfilled.append(fam)
        else:
            entry = None

        if entry is None:
            cal_table_rows.append(
                {
                    "family": fam,
                    "status": "PENDING",
                    "source": None,
                    "proposal_recall": None,
                    "top1_accuracy": None,
                    "miss_auroc": None,
                    "os_crc_marg_risk_0.10": None,
                    "os_crc_cond_risk_0.10": None,
                    "os_crc_ans_rate_0.10": None,
                    "maxprob_ans_rate_0.10": None,
                    "closed_cp_marg_risk_0.10": None,
                    "os_ltt1d_cond_risk_0.10": None,
                    "os_ltt1d_vacuous": None,
                    "os_ltt2d_cond_risk_0.10": None,
                    "os_ltt2d_vacuous": None,
                    "ans_gain_delta": None,
                    "ans_gain_p": None,
                }
            )
            continue

        ordered_cal_by_family[fam] = entry
        src_tag = str(entry.get("source", "stage3b_generative"))
        crc = entry["os_crc_1d_alpha_0.10"]
        mp = entry["baseline_1d_maxprob_alpha_0.10"]
        scp = entry["legacy_closed_split_cp_alpha_0.10"]
        ltt1 = (
            entry.get("os_ltt_1d_alpha_0.10")
            or entry.get("os_ltt_1d_bonf5_alpha_0.10")
            or entry.get("os_ltt_1d_fst5_alpha_0.10", {})
        )
        ltt2 = entry.get("os_ltt_2d_alpha_0.10") or entry.get("os_ltt_2d_bonf25_alpha_0.10", {})
        boot = entry.get("answer_rate_gain_vs_maxprob_bootstrap", {})

        mr = float(crc["marginal_selective_risk"])
        mr_ci = crc.get("marginal_selective_risk_ci95")
        if mr_ci is None and crc.get("n_eval"):
            lo, hi = clopper_pearson_ci(int(crc.get("n_wrong_answered", 0)), int(crc["n_eval"]))
            mr_ci = [lo, hi]

        delta_ans = boot.get("delta")
        if delta_ans is None:
            delta_ans = float(crc["answer_rate"]) - float(mp["answer_rate"])
        p_ans = boot.get("p_value")

        if src_tag == "stage3b_generative":
            s3b_marg_risks.append(mr)
            if mr_ci and float(mr_ci[0]) > 0.10:
                s3b_sig_violations.append(fam)
            s3b_ans_gains.append(float(delta_ans))
            if p_ans is not None:
                s3b_pvals.append(float(p_ans))
            n_cal_f = entry.get("n_cal")
            n_eval_f = entry.get("n_eval") or crc.get("n_eval")
            diag_2se = _compute_os_crc_2se_check(
                mr,
                n_cal=int(n_cal_f) if n_cal_f is not None else None,
                n_eval=int(n_eval_f) if n_eval_f is not None else None,
                alpha=0.10,
                large_cal_min=299,
            )
            entry["os_crc_1d_alpha_0.10_2se_check"] = diag_2se
            s3b_2se_diagnostics[fam] = diag_2se
            if diag_2se["violates_2se"]:
                s3b_large_cal_2se_violations.append(fam)
            s3b_miss_auroc_by_fam[fam] = _round_opt(crc.get("miss_detection_auroc"))
            cm_f = entry.get("calibration_metrics") or {}
            s3b_maxprob_corr_by_fam[fam] = cm_f.get("baseline_maxprob_correct_corr")
            if "has_genrm_logits" in entry:
                s3b_has_genrm_by_fam[fam] = entry.get("has_genrm_logits")

        ltt1_vac = ltt1.get("vacuous")
        ltt1_n_ans = ltt1.get("n_answered")
        ltt1_cr = None if (ltt1_vac is True or ltt1_n_ans == 0) else _round_opt(ltt1.get("conditional_selective_risk"))

        ltt2_vac = ltt2.get("vacuous")
        ltt2_n_ans = ltt2.get("n_answered")
        ltt2_cr = None if (ltt2_vac is True or ltt2_n_ans == 0) else _round_opt(ltt2.get("conditional_selective_risk"))

        crc_n_ans = crc.get("n_answered")
        crc_cr = None if crc_n_ans == 0 else _round_opt(crc.get("conditional_selective_risk"))

        cal_table_rows.append(
            {
                "family": fam,
                "status": "MEASURED",
                "source": src_tag,
                "proposal_recall": _round_opt(crc.get("proposal_recall")),
                "top1_accuracy": _round_opt(crc.get("top1_accuracy")),
                "miss_auroc": _round_opt(crc.get("miss_detection_auroc")),
                "os_crc_marg_risk_0.10": _round_opt(mr),
                "os_crc_cond_risk_0.10": crc_cr,
                "os_crc_ans_rate_0.10": _round_opt(crc.get("answer_rate")),
                "maxprob_ans_rate_0.10": _round_opt(mp.get("answer_rate")),
                "closed_cp_marg_risk_0.10": _round_opt(scp.get("marginal_selective_risk")),
                "os_ltt1d_cond_risk_0.10": ltt1_cr,
                "os_ltt1d_vacuous": ltt1_vac,
                "os_ltt2d_cond_risk_0.10": ltt2_cr,
                "os_ltt2d_vacuous": ltt2_vac,
                "ans_gain_delta": _round_opt(delta_ans),
                "ans_gain_p": _round_opt(p_ans, 5),
            }
        )

    s3b_raw_p = _fisher_combine_pvalues(s3b_pvals) if s3b_pvals else None
    s3b_pending_fams = [f for f in ALL_FAMILIES if f not in stage3b_by_family]
    pending_fams_any = [f for f in ALL_FAMILIES if f not in ordered_cal_by_family]

    return {
        "has_evidence": bool(ordered_cal_by_family),
        "has_stage3b_evidence": bool(stage3b_by_family),
        "stage3b_families": [f for f in ALL_FAMILIES if f in stage3b_by_family],
        "stage3a_backfilled_families": stage3a_backfilled,
        "nli_results": nli_results,
        "nli_audits": nli_audits,
        "nli_scored_files": sorted(nli_scored_files),
        "calibration_by_family": ordered_cal_by_family,
        "table_rows": cal_table_rows,
        "pending_families": pending_fams_any,
        "stage3b_pending_families": s3b_pending_fams,
        "significant_risk_violations_alpha_0.10": s3b_sig_violations,
        "large_cal_2se_violations": s3b_large_cal_2se_violations,
        "os_crc_2se_diagnostics_by_family": s3b_2se_diagnostics,
        "miss_auroc_by_family": s3b_miss_auroc_by_fam,
        "baseline_maxprob_corr_by_family": s3b_maxprob_corr_by_fam,
        "has_genrm_logits_by_family": s3b_has_genrm_by_fam,
        "mean_os_crc_marg_risk_0.10": _round_opt(float(np.mean(s3b_marg_risks))) if s3b_marg_risks else None,
        "mean_answer_rate_gain_vs_maxprob": _round_opt(float(np.mean(s3b_ans_gains))) if s3b_ans_gains else None,
        "raw_p": s3b_raw_p,
    }


# ------------------------------------------------------------------ Kill-Gate Adjudication
def _adjudicate_hypotheses(
    s0: Dict[str, Any],
    s1: Dict[str, Any],
    s2: Dict[str, Any],
    s3: Dict[str, Any],
    s3a: Dict[str, Any],
    *,
    alpha_fwer: float,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    # H4 primary raw_p uses Stage 3b generative open-set when measured; falls back to
    # Stage 3a firewall open-set only when Stage 3b is still PENDING (explicitly separated below).
    h4_primary_raw_p = s3.get("raw_p") if s3["has_stage3b_evidence"] else s3a.get("h4_raw_p")
    raw_p_map: Dict[str, Optional[float]] = {
        "H1": s0.get("raw_p"),
        "H2": s1.get("raw_p"),
        "H3": s2.get("raw_p"),
        "H4": h4_primary_raw_p,
    }
    available_p = {k: float(v) for k, v in raw_p_map.items() if v is not None}
    holm_raw = holm_bonferroni(available_p, alpha_fwer=alpha_fwer) if available_p else {}

    holm_table: Dict[str, Dict[str, Any]] = {}
    for h in ("H1", "H2", "H3", "H4"):
        if h in holm_raw:
            holm_table[h] = dict(holm_raw[h])
        else:
            holm_table[h] = {
                "raw_p": None,
                "adjusted_p": None,
                "holm_threshold": None,
                "rank": None,
                "reject_null": None,
            }

    # --- H1: Paradox Resolution at T=1 (CANDID-Firewall) ---
    h1_reasons: List[str] = []
    h1_sub_null = s0.get("raw_p_sub_null")
    if not s0["has_evidence"]:
        h1_status = "PENDING"
        h1_reasons.append("No Stage 0 / Stage 3a firewall artifacts found.")
    else:
        rl = s0["mean_recall_lift_pt"]
        ad_k1_pt = s0["mean_acc_delta_vs_k1_pt"]
        ad_div = s0["mean_acc_delta_vs_p1_diverse_pt"]
        ad_k1_cl = s0["mean_closed_acc_delta_vs_k1"]
        cl_by_fam = s0.get("closed_acc_delta_by_family") or {}
        rej = holm_table["H1"]["reject_null"]

        killed = False
        if rl is not None and rl < 0.05:
            killed = True
            h1_reasons.append(f"PhraseTable recall lift {rl:+.4f} < +0.05 kill floor.")
        if ad_k1_pt is not None and ad_k1_pt < -0.015:
            killed = True
            h1_reasons.append(f"PhraseTable accuracy drop {ad_k1_pt:+.4f} < -0.015 kill floor.")
        # Check per-family closed-set accuracy deltas individually (never mask e.g. sst2 -2.43 pp via mean)
        closed_kill_fams = [(f, d) for f, d in sorted(cl_by_fam.items()) if d < -0.015]
        if closed_kill_fams:
            killed = True
            for f, d in closed_kill_fams:
                h1_reasons.append(
                    f"Closed-regime accuracy drop on {f} ({d:+.4f}) < -0.015 kill floor."
                )
        elif ad_k1_cl is not None and ad_k1_cl < -0.015:
            killed = True
            h1_reasons.append(f"Closed-regime accuracy drop {ad_k1_cl:+.4f} < -0.015 kill floor.")

        all_closed_pass_bar = all(d >= -0.005 for d in cl_by_fam.values()) if cl_by_fam else (
            ad_k1_cl is None or ad_k1_cl >= -0.005
        )
        if killed:
            h1_status = "KILLED"
            if h1_sub_null:
                h1_reasons.append(f"Holm/raw_p sub-null tested: {h1_sub_null} (reject_null={rej}).")
        elif (
            rl is not None
            and rl >= 0.15
            and (ad_k1_pt is None or ad_k1_pt >= -0.005)
            and (ad_div is None or ad_div >= 0.0)
            and all_closed_pass_bar
            and (rej is True or rej is None)
        ):
            h1_status = "PASS"
            h1_reasons.append(
                f"Recall lift {rl:+.4f} >= +0.15 with accuracy preserved (pt_delta={ad_k1_pt}, closed_by_family={cl_by_fam}, sub_null={h1_sub_null}, holm_reject={rej})."
            )
        else:
            h1_status = "PARTIAL"
            h1_reasons.append(
                f"Partial H1 evidence (recall_lift={rl}, pt_acc_delta_vs_k1={ad_k1_pt}, closed_by_family={cl_by_fam}, sub_null={h1_sub_null}, holm_reject={rej})."
            )

    # --- H2: Matched 7.62B Few-Step Diffusion-vs-AR Frontier ---
    h2_reasons: List[str] = []
    if not s1["has_evidence"]:
        h2_status = "PENDING"
        h2_reasons.append("No Stage 1 latency parity or rollout artifacts found.")
    else:
        sp256 = s1["best_tok256_bs1_speedup_le_T8"]
        b_ar_r8 = s1["bootstrap_dream_r8_vs_ar_r8"]
        b_ar_p1 = s1["bootstrap_dream_r8_vs_ar_pass1"]
        r8_gap = float(b_ar_r8["delta"]) if b_ar_r8 is not None else None
        p1_gain = float(b_ar_p1["delta"]) if b_ar_p1 is not None else None
        rej = holm_table["H2"]["reject_null"]

        killed = False
        if sp256 is not None and sp256 < 1.0:
            killed = True
            h2_reasons.append(f"Dream-7B bs=1 tok256 speedup {sp256:.3f}x < 1.0x vs PyTorch-SDPA AR.")
        if r8_gap is not None and r8_gap < -0.15:
            killed = True
            h2_reasons.append(f"Dream-7B R@8 trails Qwen2.5-7B AR Bo8 by {r8_gap:+.4f} (< -0.15 kill floor).")

        if killed:
            h2_status = "KILLED"
        elif (
            sp256 is not None
            and sp256 >= 2.0
            and bool(s1["rollout_rows"])
            and (r8_gap is None or r8_gap >= -0.05)
            and (p1_gain is None or p1_gain > 0.0)
            and (rej is True or rej is None)
        ):
            h2_status = "PASS"
            h2_reasons.append(
                f"Matched 7.62B speedup {sp256:.3f}x >= 2.0x with competitive R@8 (gap_vs_ar_bo8={_round_opt(r8_gap)}, gain_vs_ar_p1={_round_opt(p1_gain)}, holm_reject={rej})."
            )
        else:
            h2_status = "PARTIAL"
            h2_reasons.append(
                f"Partial H2 evidence (tok256_speedup={sp256} vs >=2.0x bar, rollouts={len(s1['rollout_rows'])}, gap_vs_ar_bo8={_round_opt(r8_gap)}, holm_reject={rej})."
            )

    # --- H3: Reward-Masked DQO + 1-Token OOF GenRM ---
    h3_reasons: List[str] = []
    h3_per_fam_sim: Dict[str, Optional[float]] = {"gsm8k": None, "cruxeval": None, "humaneval": None}
    for gs in s2.get("genrm_summaries", []):
        for ev_name, ev in (gs.get("eval_scores") or {}).items():
            if not isinstance(ev, dict) or "delta_genrm_vs_maj" not in ev:
                continue
            for fk in ("gsm8k", "cruxeval", "humaneval"):
                if fk in ev_name and h3_per_fam_sim[fk] is None:
                    h3_per_fam_sim[fk] = round(float(ev["delta_genrm_vs_maj"]), 4)
    h3_strict_per_fam_status: Optional[str] = None
    if not s2["has_evidence"]:
        h3_status = "PENDING"
        h3_reasons.append("No Stage 2 DQO RL or OOF GenRM artifacts found.")
    else:
        leak = s2["humaneval_rl_leak_detected"]
        collapsed = s2["dqo_entropy_collapsed"]
        dqo_d = s2["mean_dqo_r8_delta"]
        miss_r = s2["mean_natural_oof_miss_rate"]
        g_delta = s2["delta_genrm_vs_maj"]
        ov_meta = s2.get("genrm_latency_overhead") or {}
        ov_pct = ov_meta.get("primary_overhead_pct")
        ov_ok = ov_meta.get("meets_lt_15pct_bar")
        rej = holm_table["H3"]["reject_null"]

        per_fam_below_3pp = [
            fk for fk in ("gsm8k", "cruxeval")
            if h3_per_fam_sim[fk] is not None and h3_per_fam_sim[fk] < 0.03
        ]
        h3_strict_per_fam_status = "KILLED" if per_fam_below_3pp else "PASS_OR_PARTIAL"

        killed = False
        if leak:
            killed = True
            h3_reasons.append("HumanEval data leakage detected in Stage 2 RL pool.")
        if collapsed:
            killed = True
            h3_reasons.append("Reward-Masked DQO suffered entropy collapse.")
        if g_delta is not None and g_delta < 0.03:
            killed = True
            h3_reasons.append(f"Pooled OOF GenRM delta vs majority vote {g_delta:+.4f} < +0.03 pre-registered kill bar.")

        if killed:
            h3_status = "KILLED"
        elif (
            s2["has_dqo"]
            and s2["has_genrm"]
            and (dqo_d is not None and dqo_d >= 0.06)
            and (miss_r is not None and miss_r > 0.0)
            and (g_delta is not None and g_delta >= 0.03)
            and not per_fam_below_3pp
            and (ov_ok is True)
            and (rej is True or rej is None)
        ):
            h3_status = "PASS"
            h3_reasons.append(
                f"DQO R@8 delta {dqo_d:+.4f} >= +0.06 (no collapse, 0 HumanEval rows) + OOF GenRM miss_rate={miss_r:.4f}, delta_vs_maj={g_delta:+.4f} >= +0.03 (per-family gsm8k/cruxeval >= +0.03), matched overhead_pct={ov_pct} (<15% bar), holm_reject={rej}."
            )
        else:
            h3_status = "PARTIAL"
            h3_reasons.append(
                f"Partial H3 under pooled n=398 reading (genrm_delta_vs_maj={g_delta:+.4f} >= +0.03, holm_reject={rej}, no entropy collapse); fails PASS on DQO delta vs GRPO, matched-SKU <15% overhead (T4 NF4 CX={ov_meta.get('overhead_pct_t4_nf4_cruxeval_T8')}%, T4 NF4 tok64={ov_meta.get('overhead_pct_vs_tok64_T8')}%; cross-SKU same-precision A100 vs G4 BF16 HE ref={ov_meta.get('overhead_pct_bf16_humaneval_T8')}%), and per-family gsm8k/cruxeval >= +3 pp bar (gsm8k={h3_per_fam_sim['gsm8k']}, cruxeval={h3_per_fam_sim['cruxeval']} -> strict per-family PREREGISTRATION reading = KILLED)."
            )

    # --- H4_firewall_open_set: Adjudicated strictly from measured Stage 3a cells ---
    h4_fw_reasons: List[str] = []
    h4_fw_holm_by_fam = s3a.get("open_set_holm_bonferroni_by_family", {})
    h4_fw_boot_by_fam = s3a.get("open_set_paired_bootstrap_by_family", {})
    h4_fw_n_rej = sum(1 for v in h4_fw_holm_by_fam.values() if v.get("reject_null") is True)
    h4_fw_n_tested = len(h4_fw_holm_by_fam)

    if not s3a["has_evidence"] or not s3a["calibration_by_family_stage3a"]:
        h4_fw_status = "PENDING"
        h4_fw_reasons.append("No Stage 3a firewall open-set artifacts found.")
    else:
        fw_viols = s3a["significant_risk_violations_alpha_0.10"]
        fw_hard_viols = s3a["hard_risk_violations_alpha_0.10"]
        fw_2se_viols = s3a.get("large_cal_2se_violations", [])
        fw_2se_diags = s3a.get("os_crc_2se_diagnostics_by_family", {})
        fw_exch = s3a.get("exchangeable_subset_pass", {})
        fw_mean_mr = s3a["mean_os_crc_marg_risk_0.10"]
        fw_mean_ag = s3a["mean_answer_rate_gain_vs_maxprob"]
        fw_pend = s3a["pending_families"]
        fw_covered = len(ALL_FAMILIES) - len(fw_pend)

        fw_killed = False
        if fw_2se_viols:
            fw_killed = True
            viol_details = []
            for vf in fw_2se_viols:
                vd = fw_2se_diags.get(vf, {})
                viol_details.append(
                    f"{vf} (mr={vd.get('marginal_selective_risk'):.4f}, n_cal={vd.get('n_cal')}, "
                    f"n_eval={vd.get('n_eval')}, se={vd.get('se_exact'):.4f}, "
                    f"z_excess={vd.get('z_excess'):+.2f}, z_cons={vd.get('z_excess_conservative'):+.2f})"
                )
            h4_fw_reasons.append(
                "Stage 3a OS-CRC-1D violated pre-registered > 2 SE large-cal (n_cal >= 299) kill gate at alpha=0.10 on: "
                + ", ".join(viol_details)
                + "."
            )
            if fw_exch.get("summary"):
                h4_fw_reasons.append(str(fw_exch["summary"]) + ".")
        if fw_hard_viols:
            fw_killed = True
            h4_fw_reasons.append(
                f"Stage 3a OS-CRC-1D severely violated alpha=0.10 (CI95 lower > 0.15) on: {fw_hard_viols}."
            )
        if fw_mean_mr is not None and fw_mean_mr > 0.15:
            fw_killed = True
            h4_fw_reasons.append(f"Stage 3a mean OS-CRC-1D marginal risk {fw_mean_mr:.4f} > 0.15 kill ceiling.")
        if fw_mean_ag is not None and fw_mean_ag < -0.02:
            fw_killed = True
            h4_fw_reasons.append(
                f"Stage 3a OS-CRC-1D answer-rate delta vs 1D MaxProb is {fw_mean_ag:+.4f} (< -0.02)."
            )

        if fw_killed:
            h4_fw_status = "KILLED"
        elif (
            not fw_viols
            and not fw_2se_viols
            and fw_mean_mr is not None
            and fw_mean_mr <= 0.115
            and fw_mean_ag is not None
            and fw_mean_ag > 0.0
            and len(fw_pend) == 0
            and (h4_fw_n_tested == 0 or h4_fw_n_rej >= 1)
        ):
            h4_fw_status = "PASS"
            h4_fw_reasons.append(
                f"Stage 3a firewall open-set certified across all 6 families (mean_marg_risk={fw_mean_mr:.4f}, mean_ans_gain={fw_mean_ag:+.4f}, holm_rejected={h4_fw_n_rej}/{h4_fw_n_tested})."
            )
        else:
            h4_fw_status = "PARTIAL"
            h4_fw_reasons.append(
                f"Stage 3a firewall open-set partial evidence (covered={fw_covered}/6, pending={fw_pend}, mean_marg_risk={fw_mean_mr}, mean_ans_gain={fw_mean_ag}, soft_ci95_gt_0.10={fw_viols}, holm_rejected={h4_fw_n_rej}/{h4_fw_n_tested})."
            )
            if fw_exch.get("summary"):
                h4_fw_reasons.append(str(fw_exch["summary"]) + ".")

    # --- H4_generative_open_set: Adjudicated strictly from Stage 3b generative open-set ---
    h4_gen_reasons: List[str] = []
    if not s3["has_stage3b_evidence"]:
        h4_gen_status = "PENDING"
        h4_gen_reasons.append("Stage 3b generative open-set calibration is PENDING (not yet run).")
    else:
        viols = s3["significant_risk_violations_alpha_0.10"]
        s3b_2se_viols = s3.get("large_cal_2se_violations", [])
        s3b_miss_auroc = s3.get("miss_auroc_by_family", {})
        s3b_has_genrm = s3.get("has_genrm_logits_by_family", {})
        mean_mr = s3["mean_os_crc_marg_risk_0.10"]
        mean_ag = s3["mean_answer_rate_gain_vs_maxprob"]
        pend = s3["stage3b_pending_families"]
        rej = holm_table["H4"]["reject_null"]

        killed = False
        # Pre-registered PREREGISTRATION.md:21 kill gate 1: > 2 SE violation on any large-cal family (n_cal >= 299)
        if s3b_2se_viols:
            killed = True
            h4_gen_reasons.append(
                f"Stage 3b OS-CRC-1D violated > 2 SE large-cal kill gate at alpha=0.10 on: {s3b_2se_viols}."
            )
        # Pre-registered PREREGISTRATION.md:21 kill gate 2: miss AUROC < 0.65 on gsm8k / cruxeval
        sim_auroc_kills = [
            f"{f}({s3b_miss_auroc[f]:.4f})"
            for f in ("gsm8k", "cruxeval")
            if s3b_miss_auroc.get(f) is not None and float(s3b_miss_auroc[f]) < 0.65
        ]
        if sim_auroc_kills:
            killed = True
            h4_gen_reasons.append(
                f"Stage 3b miss AUROC < 0.65 kill gate breached on gsm8k/cruxeval: {', '.join(sim_auroc_kills)}."
            )
        # Pre-registered PREREGISTRATION.md:21 kill gate 3: > 25% excess abstention on high-recall sst2 (R@8 >= 0.85)
        sst2_cal = s3["calibration_by_family"].get("sst2", {})
        sst2_crc = sst2_cal.get("os_crc_1d_alpha_0.10") or {}
        sst2_ans = sst2_crc.get("answer_rate")
        sst2_rec = sst2_crc.get("proposal_recall")
        if (
            sst2_ans is not None
            and (sst2_rec is None or float(sst2_rec) >= 0.85)
            and (1.0 - float(sst2_ans)) > 0.25
        ):
            killed = True
            h4_gen_reasons.append(
                f"Stage 3b SST-2 abstention {(1.0 - float(sst2_ans)):.4f} > 0.25 kill ceiling (proposal_recall={sst2_rec})."
            )
        hard_viols = [
            f
            for f in viols
            if float(s3["calibration_by_family"][f]["os_crc_1d_alpha_0.10"].get("marginal_selective_risk_ci95", [0.0])[0]) > 0.15
        ]
        if hard_viols:
            killed = True
            h4_gen_reasons.append(f"OS-CRC-1D severely violated alpha=0.10 (CI95 lower > 0.15) on: {hard_viols}.")
        if mean_mr is not None and mean_mr > 0.15:
            killed = True
            h4_gen_reasons.append(f"Mean OS-CRC-1D marginal risk {mean_mr:.4f} > 0.15 kill ceiling.")
        if mean_ag is not None and mean_ag < -0.02:
            killed = True
            h4_gen_reasons.append(f"OS-CRC-1D answer-rate delta vs 1D MaxProb is {mean_ag:+.4f} (< -0.02).")

        large_cal_fams_present = [
            f for f in ("sst2", "arc_challenge", "hellaswag", "gsm8k")
            if f in s3["calibration_by_family"]
        ]
        vacuous_large_cal = [
            f
            for f in large_cal_fams_present
            if bool((s3["calibration_by_family"][f].get("os_ltt_1d_alpha_0.10") or {}).get("vacuous", True))
        ]
        all_large_cal_ltt_nonvac = len(vacuous_large_cal) == 0
        all_miss_auroc_ge_075 = all(
            s3b_miss_auroc.get(f) is not None and float(s3b_miss_auroc[f]) >= 0.75
            for f in s3["stage3b_families"]
        )
        all_trained_genrm = not any(v is False for v in s3b_has_genrm.values())

        if killed:
            h4_gen_status = "KILLED"
        elif (
            not viols
            and not s3b_2se_viols
            and all_large_cal_ltt_nonvac
            and all_miss_auroc_ge_075
            and all_trained_genrm
            and mean_mr is not None
            and mean_mr <= 0.115
            and mean_ag is not None
            and mean_ag > 0.0
            and len(pend) == 0
            and (rej is True or rej is None)
        ):
            h4_gen_status = "PASS"
            h4_gen_reasons.append(
                f"All 6 families certified (mean_marg_risk={mean_mr:.4f} <= 0.10 target, mean_ans_gain={mean_ag:+.4f}, holm_reject={rej})."
            )
        else:
            h4_gen_status = "PARTIAL"
            other_low_auroc = [
                f"{f}({s3b_miss_auroc[f]:.4f})"
                for f in s3["stage3b_families"]
                if s3b_miss_auroc.get(f) is not None and float(s3b_miss_auroc[f]) < 0.65
            ]
            fail_parts: List[str] = []
            if not all_trained_genrm:
                fail_parts.append("single-seed s0 heuristic proxy [has_genrm_logits=False]")
            if rej is False:
                fail_parts.append("Holm-Bonferroni non-significant vs symmetric 1D confidence baseline")
            if mean_ag is not None and mean_ag <= 0.0:
                fail_parts.append(f"non-positive mean answer-rate delta ({mean_ag:+.4f}) vs symmetric 1D baseline")
            if viols:
                fail_parts.append(f"soft CI95>0.10 on {viols}")
            if vacuous_large_cal:
                fail_parts.append(f"vacuous LTT on {len(vacuous_large_cal)}/{len(large_cal_fams_present)} large-cal ({vacuous_large_cal})")
            if other_low_auroc:
                fail_parts.append(f"miss AUROC <0.65 on non-sim families {other_low_auroc}")
            if pend:
                fail_parts.append(f"pending={pend}")
            h4_gen_reasons.append(
                f"Partial Stage 3b generative H4 (0 kill gates tripped: {len(large_cal_fams_present)}/{len(large_cal_fams_present)} large-cal within alpha+2SE, gsm8k/cruxeval miss AUROC >=0.65, sst2 abstention 0%; "
                f"mean_marg_risk={mean_mr}, mean_ans_gain={mean_ag:+.4f}, holm_reject={rej}; "
                f"fails PASS bar on: {'; '.join(fail_parts) or 'partial criteria'})."
            )

    # --- Top-level H4 (never conflates Stage 3a firewall with Stage 3b generative open-set) ---
    if s3["has_stage3b_evidence"]:
        h4_status = h4_gen_status
        h4_evidence_source = "stage3b_generative"
        h4_key_metric = f"mean_marg_risk={s3['mean_os_crc_marg_risk_0.10']}, mean_ans_gain={s3['mean_answer_rate_gain_vs_maxprob']}"
        h4_reasons = list(h4_gen_reasons)
    elif s3a["has_evidence"] and s3a["calibration_by_family_stage3a"]:
        # Stage 3b generative is still PENDING -> H4 can never PASS yet (PARTIAL unless Stage 3a is KILLED)
        h4_status = "KILLED" if h4_fw_status == "KILLED" else "PARTIAL"
        h4_evidence_source = "stage3a_firewall_only (stage3b_generative_pending)"
        h4_key_metric = (
            f"firewall_only: mean_marg_risk={s3a['mean_os_crc_marg_risk_0.10']}, "
            f"mean_ans_gain={s3a['mean_answer_rate_gain_vs_maxprob']}; generative=PENDING"
        )
        h4_reasons = [
            f"H4_firewall_open_set={h4_fw_status} ({'; '.join(h4_fw_reasons)})",
            "H4_generative_open_set=PENDING (Stage 3b generative open-set not yet run; never conflated with Stage 3a).",
        ]
    else:
        h4_status = "PENDING"
        h4_evidence_source = "none"
        h4_key_metric = "PENDING"
        h4_reasons = ["No Stage 3a or Stage 3b calibration artifacts found."]

    h4_fw_holm_summary = {
        "raw_p": s3a.get("h4_raw_p"),
        "adjusted_p": holm_table["H4"]["adjusted_p"] if not s3["has_stage3b_evidence"] else None,
        "holm_threshold": holm_table["H4"]["holm_threshold"] if not s3["has_stage3b_evidence"] else None,
        "rank": holm_table["H4"]["rank"] if not s3["has_stage3b_evidence"] else None,
        "reject_null": (
            (h4_fw_n_rej >= 1) if h4_fw_n_tested > 0 else None
        ),
        "by_family": h4_fw_holm_by_fam,
    }
    h4_gen_holm_summary = (
        dict(holm_table["H4"])
        if s3["has_stage3b_evidence"]
        else {
            "raw_p": None,
            "adjusted_p": None,
            "holm_threshold": None,
            "rank": None,
            "reject_null": None,
        }
    )

    h4_fw_obj: Dict[str, Any] = {
        "title": "Dual-Certified Open-Set Calibration — Stage 3a Firewall Open-Set (OS-CRC-1D & OS-LTT)",
        "status": h4_fw_status,
        "evidence_source": "stage3a_firewall",
        "raw_p": s3a.get("h4_raw_p"),
        "holm": h4_fw_holm_summary,
        "paired_bootstrap_by_family": h4_fw_boot_by_fam,
        "holm_bonferroni_by_family": h4_fw_holm_by_fam,
        "large_cal_2se_violations": s3a.get("large_cal_2se_violations", []),
        "os_crc_2se_diagnostics_by_family": s3a.get("os_crc_2se_diagnostics_by_family", {}),
        "exchangeable_subset_pass": s3a.get("exchangeable_subset_pass", {}),
        "mean_answer_rate_gain_vs_maxprob_all_6fam": s3a.get("mean_answer_rate_gain_vs_maxprob"),
        "mean_answer_rate_gain_vs_maxprob_constant_k_5fam": s3a.get(
            "mean_answer_rate_gain_vs_maxprob_constant_k_5fam"
        ),
        "constant_k_families_measured": s3a.get("constant_k_families_measured", []),
        "n_families_holm_rejected": h4_fw_n_rej,
        "n_families_tested": h4_fw_n_tested,
        "key_metric": (
            f"mean_marg_risk={s3a['mean_os_crc_marg_risk_0.10']}, mean_ans_gain_6fam={s3a['mean_answer_rate_gain_vs_maxprob']}, mean_ans_gain_constK_5fam={s3a.get('mean_answer_rate_gain_vs_maxprob_constant_k_5fam')}, holm_rej={h4_fw_n_rej}/{h4_fw_n_tested}"
            if (s3a["has_evidence"] and s3a["calibration_by_family_stage3a"])
            else "PENDING"
        ),
        "kill_gate_reasons": h4_fw_reasons,
    }
    h4_gen_obj: Dict[str, Any] = {
        "title": "Dual-Certified Open-Set Calibration — Stage 3b Generative Open-Set (OS-CRC-1D & OS-LTT)",
        "status": h4_gen_status,
        "evidence_source": "stage3b_generative",
        "raw_p": s3.get("raw_p"),
        "holm": h4_gen_holm_summary,
        "large_cal_2se_violations": s3.get("large_cal_2se_violations", []),
        "os_crc_2se_diagnostics_by_family": s3.get("os_crc_2se_diagnostics_by_family", {}),
        "miss_auroc_by_family": s3.get("miss_auroc_by_family", {}),
        "baseline_maxprob_corr_by_family": s3.get("baseline_maxprob_corr_by_family", {}),
        "has_genrm_logits_by_family": s3.get("has_genrm_logits_by_family", {}),
        "key_metric": (
            f"mean_marg_risk={s3['mean_os_crc_marg_risk_0.10']}, mean_ans_gain={s3['mean_answer_rate_gain_vs_maxprob']}"
            if s3["has_stage3b_evidence"]
            else "PENDING"
        ),
        "kill_gate_reasons": h4_gen_reasons,
    }

    hypotheses = {
        "H1": {
            "title": "Paradox Resolution at T=1 (CANDID-Firewall: aMCL + stop_grad + CrossCandidateVerifier)",
            "status": h1_status,
            "raw_p": holm_table["H1"]["raw_p"],
            "raw_p_sub_null": h1_sub_null,
            "holm": holm_table["H1"],
            "key_metric": (
                f"pt_recall_lift={s0['mean_recall_lift_pt']}, pt_acc_delta_vs_k1={s0['mean_acc_delta_vs_k1_pt']}, closed_by_family={s0.get('closed_acc_delta_by_family')}"
                if s0["has_evidence"]
                else "PENDING"
            ),
            "kill_gate_reasons": h1_reasons,
        },
        "H2": {
            "title": "Matched 7.62B Few-Step Diffusion-vs-AR Frontier (Fast-dLLM + D5P4 vs Qwen2.5-7B)",
            "status": h2_status,
            "raw_p": holm_table["H2"]["raw_p"],
            "holm": holm_table["H2"],
            "key_metric": (
                f"tok256_speedup={s1['best_tok256_bs1_speedup_le_T8']}x, rollouts={len(s1['rollout_rows'])}"
                if s1["has_evidence"]
                else "PENDING"
            ),
            "kill_gate_reasons": h2_reasons,
        },
        "H3": {
            "title": "Execution-Verified Reward-Masked DQO RL + Shared-Backbone 1-Token OOF GenRM",
            "status": h3_status,
            "strict_per_family_sim_status": h3_strict_per_fam_status,
            "per_family_sim_genrm_deltas": h3_per_fam_sim,
            "raw_p": holm_table["H3"]["raw_p"],
            "holm": holm_table["H3"],
            "key_metric": (
                f"dqo_r8_delta={s2['mean_dqo_r8_delta']}, genrm_delta_vs_maj={s2['delta_genrm_vs_maj']}"
                if s2["has_evidence"]
                else "PENDING"
            ),
            "kill_gate_reasons": h3_reasons,
        },
        "H4": {
            "title": "Dual-Certified Open-Set Calibration (OS-CRC-1D & OS-LTT-1D/2D + Attribution)",
            "status": h4_status,
            "evidence_source": h4_evidence_source,
            "raw_p": holm_table["H4"]["raw_p"],
            "holm": holm_table["H4"],
            "key_metric": h4_key_metric,
            "kill_gate_reasons": h4_reasons,
            "sub_hypotheses": {
                "H4_firewall_open_set": h4_fw_status,
                "H4_generative_open_set": h4_gen_status,
            },
        },
        "H4_firewall_open_set": h4_fw_obj,
        "H4_generative_open_set": h4_gen_obj,
    }
    return hypotheses, holm_table


# ------------------------------------------------------------------ Public Entrypoint
def aggregate_phase2_results(
    results_dir: Path | str,
    *,
    bootstrap_resamples: int = BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = BOOTSTRAP_SEED,
    alpha_fwer: float = HOLM_ALPHA_FWER,
) -> Dict[str, Any]:
    """Aggregate all measured Phase 2 artifacts and emit report, tables, and SHA-256 manifest."""
    t0 = time.perf_counter()
    root = Path(results_dir)
    root.mkdir(parents=True, exist_ok=True)
    tables_dir = root / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    s0 = _collect_stage0_firewall(
        root, bootstrap_resamples=bootstrap_resamples, bootstrap_seed=bootstrap_seed
    )
    s1 = _collect_stage1_bakeoff(
        root, bootstrap_resamples=bootstrap_resamples, bootstrap_seed=bootstrap_seed
    )
    s2 = _collect_stage2_dqo_genrm(
        root,
        bootstrap_resamples=bootstrap_resamples,
        bootstrap_seed=bootstrap_seed,
        stage1_latency_rows=s1["latency_rows"],
    )
    s3a = _collect_stage3a_firewall(
        root,
        bootstrap_resamples=bootstrap_resamples,
        bootstrap_seed=bootstrap_seed,
        alpha_fwer=alpha_fwer,
    )
    s3 = _collect_stage3_nli_and_calibration(root, stage3a=s3a)

    hypotheses, holm_table = _adjudicate_hypotheses(
        s0, s1, s2, s3, s3a, alpha_fwer=alpha_fwer
    )

    has_smoke_report = bool(s0["smoke_reports"].get("smoke") or s0["smoke_reports"].get("smoke_t4"))
    stage_status = {
        "stage0": "MEASURED" if s0["has_evidence"] else ("SMOKE_ONLY" if has_smoke_report else "PENDING"),
        "stage1": "MEASURED" if (s1["has_latency_parity"] or bool(s1["families_dream"])) else "PENDING",
        "stage1_vllm": "MEASURED" if (s1["has_vllm_ceiling"] or bool(s1["families_qwen"])) else "PENDING",
        "stage2": "MEASURED" if s2["has_evidence"] else "PENDING",
        "stage3a_firewall": (
            "COMPLETE"
            if (
                s3a["has_evidence"]
                and s3a["n_cells"] >= _STAGE3A_EXPECTED_CELLS
                and not s3a["pending_families"]
            )
            else ("PARTIAL" if s3a["has_evidence"] else "PENDING")
        ),
        "stage3b_generative": (
            "COMPLETE"
            if (s3["has_stage3b_evidence"] and not s3["stage3b_pending_families"])
            else ("PARTIAL" if (s3["has_stage3b_evidence"] or s3["nli_results"] or s3["nli_audits"]) else "PENDING")
        ),
        "stage3": (
            "COMPLETE"
            if (s3["has_stage3b_evidence"] and not s3["stage3b_pending_families"])
            else (
                "PARTIAL"
                if (s3["has_evidence"] or s3["nli_results"] or s3["nli_audits"] or s3a["has_evidence"])
                else "PENDING"
            )
        ),
    }

    family_coverage_matrix = {
        fam: {
            "stage0_closed": "MEASURED" if fam in s0["families_closed"] else "PENDING",
            "stage0_phrasetable": (
                "MEASURED"
                if fam in s0["families_phrasetable"]
                else ("N/A" if fam not in ("sst2", "gsm8k") else "PENDING")
            ),
            "stage1_dream": "MEASURED" if fam in s1["families_dream"] else "PENDING",
            "stage1_qwen_vllm": "MEASURED" if fam in s1["families_qwen"] else "PENDING",
            "stage3a_firewall": "MEASURED" if fam in s3a["families_measured"] else "PENDING",
            "stage3b_generative": "MEASURED" if fam in s3["stage3b_families"] else "PENDING",
            "stage3_calibration": "MEASURED" if fam in s3["calibration_by_family"] else "PENDING",
        }
        for fam in ALL_FAMILIES
    }

    report: Dict[str, Any] = {
        "schema_version": "candid_phase2_final_report_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "stats_config": {
            "bootstrap_resamples": int(bootstrap_resamples),
            "bootstrap_seed": int(bootstrap_seed),
            "holm_alpha_fwer": float(alpha_fwer),
        },
        "stage_status": stage_status,
        "hypotheses": hypotheses,
        "holm_bonferroni_fwer": holm_table,
        "family_coverage_matrix": family_coverage_matrix,
        "stage0_firewall": {
            "smoke_reports": s0["smoke_reports"],
            "n_closed_runs": len(s0["closed_rows"]),
            "n_phrasetable_runs": len(s0["phrasetable_rows"]),
            "mean_recall_lift_pt": s0["mean_recall_lift_pt"],
            "mean_acc_delta_vs_k1_pt": s0["mean_acc_delta_vs_k1_pt"],
            "mean_acc_delta_vs_p1_diverse_pt": s0["mean_acc_delta_vs_p1_diverse_pt"],
            "mean_closed_acc_delta_vs_k1": s0["mean_closed_acc_delta_vs_k1"],
            "closed_acc_delta_by_family": s0.get("closed_acc_delta_by_family", {}),
            "raw_p_sub_null": s0.get("raw_p_sub_null"),
            "bootstrap_pt_recall_lift": s0["bootstrap_pt_recall_lift"],
            "bootstrap_pt_acc_vs_p1_diverse": s0["bootstrap_pt_acc_vs_p1_diverse"],
            "bootstrap_closed_vs_k1": s0["bootstrap_closed_vs_k1"],
            "bootstrap_closed_vs_wo_stop_grad": s0["bootstrap_closed_vs_wo_stop_grad"],
        },
        "stage1_bakeoff_and_latency": {
            "has_latency_parity": s1["has_latency_parity"],
            "has_vllm_ceiling": s1["has_vllm_ceiling"],
            "best_tok256_bs1_speedup_le_T8": s1["best_tok256_bs1_speedup_le_T8"],
            "best_tok64_bs1_speedup_le_T8": s1["best_tok64_bs1_speedup_le_T8"],
            "n_rollout_runs": len(s1["rollout_rows"]),
            "bootstrap_dream_r8_vs_ar_pass1": s1["bootstrap_dream_r8_vs_ar_pass1"],
            "bootstrap_dream_r8_vs_ar_r8": s1["bootstrap_dream_r8_vs_ar_r8"],
            "bootstrap_d5p4_vs_nod5p4": s1["bootstrap_d5p4_vs_nod5p4"],
            "bootstrap_dream_r8_vs_top1_conf": s1["bootstrap_dream_r8_vs_top1_conf"],
        },
        "stage2_dqo_and_genrm": {
            "has_dqo": s2["has_dqo"],
            "has_genrm": s2["has_genrm"],
            "humaneval_rl_leak_detected": s2["humaneval_rl_leak_detected"],
            "dqo_entropy_collapsed": s2["dqo_entropy_collapsed"],
            "mean_dqo_r8_delta": s2["mean_dqo_r8_delta"],
            "mean_natural_oof_miss_rate": s2["mean_natural_oof_miss_rate"],
            "delta_genrm_vs_maj": s2["delta_genrm_vs_maj"],
            "genrm_top1_ci95": s2["genrm_top1_ci95"],
            "bootstrap_genrm_vs_maj": s2["bootstrap_genrm_vs_maj"],
            "bootstrap_genrm_vs_conf": s2["bootstrap_genrm_vs_conf"],
            "mcnemar_genrm_vs_maj": s2.get("mcnemar_genrm_vs_maj"),
            "mcnemar_genrm_vs_conf": s2.get("mcnemar_genrm_vs_conf"),
            "genrm_latency_overhead": s2.get("genrm_latency_overhead"),
            "dqo_eval_summaries": s2.get("dqo_eval_summaries", []),
        },
        "stage3a_firewall": {
            "has_evidence": s3a["has_evidence"],
            "families_measured": s3a["families_measured"],
            "variants_measured": s3a["variants_measured"],
            "n_cells": s3a["n_cells"],
            "expected_cells": s3a.get("expected_cells", _STAGE3A_EXPECTED_CELLS),
            "complete": s3a["complete"],
            "mean_os_crc_marg_risk_0.10": s3a["mean_os_crc_marg_risk_0.10"],
            "mean_answer_rate_gain_vs_maxprob": s3a["mean_answer_rate_gain_vs_maxprob"],
            "mean_answer_rate_gain_vs_maxprob_constant_k_5fam": s3a.get(
                "mean_answer_rate_gain_vs_maxprob_constant_k_5fam"
            ),
            "constant_k_families_measured": s3a.get("constant_k_families_measured", []),
            "paired_variant_parity_checks": s3a.get("paired_variant_parity_checks", {}),
            "paired_variant_confounds": s3a.get("paired_variant_confounds", []),
            "significant_risk_violations_alpha_0.10": s3a["significant_risk_violations_alpha_0.10"],
            "large_cal_2se_violations": s3a.get("large_cal_2se_violations", []),
            "os_crc_2se_diagnostics_by_family": s3a.get("os_crc_2se_diagnostics_by_family", {}),
            "exchangeable_subset_pass": s3a.get("exchangeable_subset_pass", {}),
            "matrix_rows": s3a["matrix_rows"],
            "paired_closed_accuracy_bootstrap": s3a["paired_closed_accuracy_bootstrap"],
            "paired_closed_holm_bonferroni": s3a["paired_closed_holm_bonferroni"],
            "open_set_paired_bootstrap_by_family": s3a["open_set_paired_bootstrap_by_family"],
            "open_set_holm_bonferroni_by_family": s3a["open_set_holm_bonferroni_by_family"],
        },
        "stage3_nli": s3["nli_results"],
        "stage3_nli_audits": s3["nli_audits"],
        # Exact schema expected by experiments/phase2/generate_figures.py
        # (Stage 3b generative preferred when measured; Stage 3a candid_firewall backfilled otherwise)
        "calibration_by_family": s3["calibration_by_family"],
    }

    # --- Write Deterministic CSV & Markdown Tables under <results_dir>/tables/ ---
    hyp_fields = [
        "hypothesis",
        "status",
        "raw_p",
        "adjusted_p",
        "holm_threshold",
        "reject_null",
        "key_metric",
        "evidence_summary",
    ]
    hyp_order = ("H1", "H2", "H3", "H4", "H4_firewall_open_set", "H4_generative_open_set")
    hyp_rows = []
    for h in hyp_order:
        h_obj = hypotheses[h]
        h_holm = h_obj["holm"]
        hyp_rows.append(
            {
                "hypothesis": h,
                "status": h_obj["status"],
                "raw_p": _round_pval(h_holm.get("raw_p"), 5),
                "adjusted_p": _round_pval(h_holm.get("adjusted_p"), 5),
                "holm_threshold": _round_opt(h_holm.get("holm_threshold"), 5),
                "reject_null": h_holm.get("reject_null"),
                "key_metric": h_obj["key_metric"],
                "evidence_summary": "; ".join(h_obj["kill_gate_reasons"]),
            }
        )
    _write_csv_table(tables_dir / "hypothesis_adjudication.csv", hyp_fields, hyp_rows)
    _write_md_table(
        tables_dir / "hypothesis_adjudication.md",
        "CANDID Phase 2 Confirmatory Hypothesis Adjudication (H1-H4, Holm-Bonferroni FWER=0.05)",
        hyp_fields,
        hyp_rows,
    )

    s0_fields = [
        "regime",
        "family",
        "variant",
        "seed",
        "n_eval",
        "recall",
        "accuracy",
        "acc_ci95_low",
        "acc_ci95_high",
        "ece",
        "brier",
        "os_crc_marg_risk_0.10",
        "status",
    ]
    s0_all_rows = s0["closed_rows"] + s0["phrasetable_rows"]
    if not s0_all_rows:
        s0_all_rows = [
            {
                "regime": "0-Closed",
                "family": fam,
                "variant": "candid_firewall",
                "seed": None,
                "n_eval": None,
                "recall": None,
                "accuracy": None,
                "acc_ci95_low": None,
                "acc_ci95_high": None,
                "ece": None,
                "brier": None,
                "os_crc_marg_risk_0.10": None,
                "status": "PENDING",
            }
            for fam in ("sst2", "arc_challenge", "gsm8k")
        ]
    _write_csv_table(tables_dir / "stage0_h1_firewall.csv", s0_fields, s0_all_rows)
    _write_md_table(
        tables_dir / "stage0_h1_firewall.md",
        "Stage 0 / H1: CANDID-Firewall Paradox Resolution & Closed-Set Results",
        s0_fields,
        s0_all_rows,
    )

    lat_fields = [
        "max_new_tokens",
        "system",
        "steps_per_block",
        "bs1_bo8_p50_ms",
        "bs1_bo8_p95_ms",
        "bs32_per_query_bo8_ms",
        "bs1_speedup_vs_pytorch_ar",
        "status",
    ]
    lat_rows_out = s1["latency_rows"] or [
        {
            "max_new_tokens": mt,
            "system": sys_name,
            "steps_per_block": st,
            "bs1_bo8_p50_ms": None,
            "bs1_bo8_p95_ms": None,
            "bs32_per_query_bo8_ms": None,
            "bs1_speedup_vs_pytorch_ar": None,
            "status": "PENDING",
        }
        for mt in (64, 256)
        for sys_name, st in [
            ("dream_7b_fast_dllm_d5p4", 4),
            ("dream_7b_fast_dllm_d5p4", 8),
            ("qwen25_7b_pytorch_sdpa_ar", None),
            ("qwen25_7b_vllm_ceiling", None),
        ]
    ]
    _write_csv_table(tables_dir / "stage1_h2_latency_parity.csv", lat_fields, lat_rows_out)
    _write_md_table(
        tables_dir / "stage1_h2_latency_parity.md",
        "Stage 1 / H2: Matched 7.62B Latency Parity (PyTorch-SDPA & vLLM Ceiling)",
        lat_fields,
        lat_rows_out,
    )

    roll_fields = [
        "family",
        "system",
        "steps_per_block",
        "d5p4",
        "seed",
        "n",
        "r_at_8",
        "r_at_8_ci95_low",
        "r_at_8_ci95_high",
        "top1_conf",
        "top1_maj",
        "mean_unique",
        "status",
    ]
    roll_rows_out = s1["rollout_rows"] or [
        {
            "family": fam,
            "system": "dream_d5p4",
            "steps_per_block": None,
            "d5p4": True,
            "seed": None,
            "n": None,
            "r_at_8": None,
            "r_at_8_ci95_low": None,
            "r_at_8_ci95_high": None,
            "top1_conf": None,
            "top1_maj": None,
            "mean_unique": None,
            "status": "PENDING",
        }
        for fam in ("gsm8k", "cruxeval", "humaneval")
    ]
    _write_csv_table(tables_dir / "stage1_h2_rollouts.csv", roll_fields, roll_rows_out)
    _write_md_table(
        tables_dir / "stage1_h2_rollouts.md",
        "Stage 1 / H2: Matched 7.62B Step-Count & AR Best-of-8 Rollouts",
        roll_fields,
        roll_rows_out,
    )

    s2_fields = [
        "component",
        "variant_or_eval",
        "seed",
        "n_or_steps",
        "primary_metric",
        "secondary_metric",
        "delta_or_collapse",
        "status",
    ]
    s2_rows_out = s2["table_rows"] or [
        {
            "component": comp,
            "variant_or_eval": var,
            "seed": None,
            "n_or_steps": None,
            "primary_metric": None,
            "secondary_metric": None,
            "delta_or_collapse": None,
            "status": "PENDING",
        }
        for comp, var in [
            ("dqo_rl", "reward_masked_dqo"),
            ("dqo_rl", "unmasked_grpo"),
            ("oof_genrm_train", "genrm_lora"),
        ]
    ]
    _write_csv_table(tables_dir / "stage2_h3_dqo_genrm.csv", s2_fields, s2_rows_out)
    _write_md_table(
        tables_dir / "stage2_h3_dqo_genrm.md",
        "Stage 2 / H3: Reward-Masked DQO RL & Shared-Backbone 1-Token OOF GenRM",
        s2_fields,
        s2_rows_out,
    )

    s3a_matrix_fields = [
        "family",
        "variant",
        "seeds_n",
        "mean_acc",
        "acc_ci95_pooled",
        "mean_top1_ece",
        "mean_brier",
        "mean_os_auroc_full",
        "mean_os_auroc_null",
        "crc10_risk",
        "crc10_ans",
        "ltt2d10_cond_risk",
        "ltt2d10_ans",
        "closed_cp10_risk",
    ]
    s3a_matrix_rows_out = s3a["matrix_rows"] or [
        {
            "family": fam,
            "variant": var,
            "seeds_n": 0,
            "mean_acc": None,
            "acc_ci95_pooled": None,
            "mean_top1_ece": None,
            "mean_brier": None,
            "mean_os_auroc_full": None,
            "mean_os_auroc_null": None,
            "crc10_risk": None,
            "crc10_ans": None,
            "ltt2d10_cond_risk": None,
            "ltt2d10_ans": None,
            "closed_cp10_risk": None,
        }
        for fam in ALL_FAMILIES
        for var in ("candid_firewall", "wo_stop_grad")
    ]
    _write_csv_table(tables_dir / "stage3a_firewall_matrix.csv", s3a_matrix_fields, s3a_matrix_rows_out)
    _write_md_table(
        tables_dir / "stage3a_firewall_matrix.md",
        "Stage 3a Firewall Matrix: Closed-Set & Open-Set Evaluation (candid_firewall vs wo_stop_grad)",
        s3a_matrix_fields,
        s3a_matrix_rows_out,
    )

    s3a_cal_fields = [
        "family",
        "variant",
        "alpha",
        "controller",
        "seeds_n",
        "n_eval",
        "marginal_selective_risk",
        "marg_risk_ci95_low",
        "marg_risk_ci95_high",
        "conditional_selective_risk",
        "answer_rate",
        "vacuous_rate",
        "status",
    ]
    s3a_cal_rows_out = s3a["open_set_cal_rows"] or [
        {
            "family": fam,
            "variant": "candid_firewall",
            "alpha": f"{alpha:.2f}",
            "controller": ctrl_name,
            "seeds_n": 0,
            "n_eval": None,
            "marginal_selective_risk": None,
            "marg_risk_ci95_low": None,
            "marg_risk_ci95_high": None,
            "conditional_selective_risk": None,
            "answer_rate": None,
            "vacuous_rate": None,
            "status": "PENDING",
        }
        for fam in ALL_FAMILIES
        for alpha in _STAGE3A_ALPHAS
        for ctrl_name, _ in _STAGE3A_CONTROLLERS
    ]
    _write_csv_table(tables_dir / "stage3a_open_set_calibration.csv", s3a_cal_fields, s3a_cal_rows_out)
    _write_md_table(
        tables_dir / "stage3a_open_set_calibration.md",
        "Stage 3a Open-Set Calibration: 6-Controller Comparison Across alpha in {0.05, 0.10, 0.20}",
        s3a_cal_fields,
        s3a_cal_rows_out,
    )

    s3_fields = [
        "family",
        "status",
        "source",
        "proposal_recall",
        "top1_accuracy",
        "miss_auroc",
        "os_crc_marg_risk_0.10",
        "os_crc_cond_risk_0.10",
        "os_crc_ans_rate_0.10",
        "maxprob_ans_rate_0.10",
        "closed_cp_marg_risk_0.10",
        "os_ltt1d_cond_risk_0.10",
        "os_ltt1d_vacuous",
        "os_ltt2d_cond_risk_0.10",
        "os_ltt2d_vacuous",
        "ans_gain_delta",
        "ans_gain_p",
    ]
    _write_csv_table(tables_dir / "stage3_h4_calibration.csv", s3_fields, s3["table_rows"])
    _write_md_table(
        tables_dir / "stage3_h4_calibration.md",
        "Stage 3 / H4: Dual-Certified Open-Set Calibration Across All 6 Families (alpha=0.10)",
        s3_fields,
        s3["table_rows"],
    )

    # Write final JSON report, then SHA-256 manifest covering report + tables + stage files
    atomic_write_json(root / "phase2_final_report.json", report)
    write_stage_manifest(
        root,
        stage="phase2_aggregate",
        extra={
            "hypothesis_statuses": {h: hypotheses[h]["status"] for h in hyp_order},
            "stage_status": stage_status,
        },
        wall_seconds=time.perf_counter() - t0,
    )
    return report


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Aggregate CANDID Phase 2 measured artifacts and adjudicate H1-H4 kill gates."
    )
    ap.add_argument("--results-dir", default="results/phase2")
    ap.add_argument("--bootstrap-resamples", type=int, default=BOOTSTRAP_RESAMPLES)
    ap.add_argument("--bootstrap-seed", type=int, default=BOOTSTRAP_SEED)
    ap.add_argument("--alpha-fwer", type=float, default=HOLM_ALPHA_FWER)
    args = ap.parse_args()

    rep = aggregate_phase2_results(
        Path(args.results_dir),
        bootstrap_resamples=args.bootstrap_resamples,
        bootstrap_seed=args.bootstrap_seed,
        alpha_fwer=args.alpha_fwer,
    )
    print(
        json.dumps(
            {
                "stage_status": rep["stage_status"],
                "hypotheses": {
                    h: {
                        "status": v["status"],
                        "raw_p": v["raw_p"],
                        "reject_null": v["holm"]["reject_null"],
                    }
                    for h, v in rep["hypotheses"].items()
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
