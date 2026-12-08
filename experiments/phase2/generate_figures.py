"""Reproducible NeurIPS/ICML camera-ready figure generator for CANDID Phase 2 v2.1.

Reads strictly verified JSON manifests/tables under ``results/phase2/`` (including
``stage3/stage3a_firewall/`` and ``s0s1_bundle/stage1/`` fallbacks) and generates
both crisp 300-dpi PNG and vector SVG figures under ``paper/figures/`` using a
strict colorblind-safe Okabe-Ito palette, zero fabricated data, and graceful
handling when optional stages or fields are pending.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from candid.stats import clopper_pearson_ci
from experiments.phase2.config import ALL_FAMILIES

# Strict colorblind-safe Okabe-Ito palette (no legacy red/green)
OKABE_ITO: Dict[str, str] = {
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "purple": "#CC79A7",
    "black": "#000000",
    "gray": "#666666",
}

FAMILY_DISPLAY: Dict[str, str] = {
    "sst2": "SST-2",
    "arc_challenge": "ARC-C",
    "hellaswag": "HellaSwag",
    "gsm8k": "GSM8K",
    "cruxeval": "CRUXEval",
    "humaneval": "HumanEval",
}


def _fam_label(fam: str) -> str:
    return FAMILY_DISPLAY.get(fam, fam)


def _load_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    rows: List[Dict[str, Any]] = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            if isinstance(obj, dict):
                rows.append(obj)
    except Exception:
        return []
    return rows


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None:
        return default
    try:
        f = float(val)
        return f if np.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _safe_opt_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
        return f if np.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _parse_ci95(val: Any) -> Tuple[Optional[float], Optional[float]]:
    """Parse a 2-element CI from list/tuple or string like ``'[0.9088, 0.9346]'``."""
    if isinstance(val, (list, tuple)) and len(val) == 2:
        lo, hi = _safe_opt_float(val[0]), _safe_opt_float(val[1])
        if lo is not None and hi is not None:
            return (lo, hi)
        return (None, None)
    if isinstance(val, str):
        s = val.strip()
        if s.startswith("[") and s.endswith("]"):
            parts = s[1:-1].split(",")
            if len(parts) == 2:
                lo, hi = _safe_opt_float(parts[0]), _safe_opt_float(parts[1])
                if lo is not None and hi is not None:
                    return (lo, hi)
    return (None, None)


def _ci_to_yerr(
    vals: List[float],
    cis: List[Tuple[Optional[float], Optional[float]]],
) -> Optional[np.ndarray]:
    """Convert point estimates and optional (lo, hi) intervals to asymmetric yerr."""
    if not any(lo is not None and hi is not None for lo, hi in cis):
        return None
    lows, highs = [], []
    for v, (lo, hi) in zip(vals, cis):
        if np.isfinite(v) and lo is not None and hi is not None:
            lows.append(max(0.0, v - lo))
            highs.append(max(0.0, hi - v))
        else:
            lows.append(0.0)
            highs.append(0.0)
    return np.asarray([lows, highs], dtype=float)


def _save_figure(fig: Any, out_png: Path, dpi: int = 300) -> str:
    """Save crisp 300-dpi PNG and matching vector SVG; return PNG path string."""
    fig.savefig(out_png, dpi=dpi, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(out_png.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.08)
    return str(out_png)


def _load_unrounded_stage3a_ece(results_dir: Path) -> Dict[Tuple[str, str], float]:
    """Load unrounded mean Top-1 ECE per (family, variant) from Stage 3a cells or summary."""
    s3a_dir = results_dir / "stage3" / "stage3a_firewall"
    if not s3a_dir.is_dir():
        return {}
    grouped_eces: Dict[Tuple[str, str], List[float]] = {}
    for p in sorted(s3a_dir.glob("stage3a_*.json")):
        if p.name == "stage3a_summary.json":
            continue
        rec = _load_json(p)
        if not rec or "family" not in rec or "variant" not in rec:
            continue
        cs = rec.get("closed_set")
        if not isinstance(cs, dict):
            continue
        ece = _safe_opt_float(cs.get("top1_ece"))
        if ece is not None:
            grouped_eces.setdefault((str(rec["family"]), str(rec["variant"])), []).append(ece)
    out: Dict[Tuple[str, str], float] = {
        k: float(np.mean(vals)) for k, vals in grouped_eces.items() if vals
    }
    summ = _load_json(s3a_dir / "stage3a_summary.json")
    if summ and isinstance(summ.get("aggregated_by_family_variant"), dict):
        for fam, vmap in summ["aggregated_by_family_variant"].items():
            if not isinstance(vmap, dict):
                continue
            for var, vd in vmap.items():
                if not isinstance(vd, dict):
                    continue
                key = (str(fam), str(var))
                if key not in out:
                    ece_m = _safe_opt_float((vd.get("closed_top1_ece") or {}).get("mean"))
                    if ece_m is not None:
                        out[key] = ece_m
    return out


def _load_stage3a_ablation_map(results_dir: Path) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Return ``{family: {variant: metrics_dict}}`` from measured Stage 3a artifacts only."""
    out: Dict[str, Dict[str, Dict[str, Any]]] = {}
    unrounded_ece = _load_unrounded_stage3a_ece(results_dir)

    # 1. Prefer aggregated matrix_rows in phase2_final_report.json when available
    rep = _load_json(results_dir / "phase2_final_report.json")
    if rep:
        s3a = rep.get("stage3a_firewall", {})
        for row in s3a.get("matrix_rows", []) if isinstance(s3a, dict) else []:
            if not isinstance(row, dict):
                continue
            if int(row.get("seeds_n") or 0) <= 0 or row.get("mean_acc") is None:
                continue
            fam = str(row["family"])
            var = str(row["variant"])
            ci_lo, ci_hi = _parse_ci95(row.get("acc_ci95_pooled"))
            crc10_risk_val = _safe_float(row.get("crc10_risk"))
            crc10_ans_val = _safe_float(row.get("crc10_ans"))
            # Use unrounded 6-decimal pooled Stage 3a values ONLY (never mix Stage 3b generative into Stage 3a Fig 4!)
            if var == "candid_firewall":
                cal_fam = (s3a.get("calibration_by_family_stage3a") or s3a.get("calibration_by_family") or {}).get(fam)
                if not isinstance(cal_fam, dict):
                    top_cal = (rep.get("calibration_by_family") or {}).get(fam)
                    if isinstance(top_cal, dict) and top_cal.get("source") == "stage3a_firewall":
                        cal_fam = top_cal
                if isinstance(cal_fam, dict):
                    crc_raw = cal_fam.get("os_crc_1d_alpha_0.10")
                    if isinstance(crc_raw, dict):
                        if crc_raw.get("marginal_selective_risk") is not None:
                            crc10_risk_val = _safe_float(crc_raw.get("marginal_selective_risk"))
                        if crc_raw.get("answer_rate") is not None:
                            crc10_ans_val = _safe_float(crc_raw.get("answer_rate"))
            # Avoid double-rounding drift on Panel A1 ECE (e.g. 0.021514 -> 0.0215 -> 0.021 vs 0.022)
            ece_val = unrounded_ece.get((fam, var), _safe_opt_float(row.get("mean_top1_ece")))
            out.setdefault(fam, {})[var] = {
                "mean_acc": _safe_float(row.get("mean_acc")),
                "acc_ci95": (ci_lo, ci_hi),
                "mean_top1_ece": ece_val,
                "mean_os_auroc_full": _safe_float(row.get("mean_os_auroc_full")),
                "crc10_risk": crc10_risk_val,
                "crc10_ans": crc10_ans_val,
            }
    if out:
        return out

    # 2. Fallback: direct read of stage3/stage3a_firewall/stage3a_summary.json or per-cell JSONs
    s3a_dir = results_dir / "stage3" / "stage3a_firewall"
    if not s3a_dir.is_dir():
        return out

    summ = _load_json(s3a_dir / "stage3a_summary.json")
    if summ and isinstance(summ.get("aggregated_by_family_variant"), dict):
        for fam, vmap in summ["aggregated_by_family_variant"].items():
            if not isinstance(vmap, dict):
                continue
            for var, vd in vmap.items():
                if not isinstance(vd, dict) or not vd.get("seeds_completed"):
                    continue
                crc10 = vd.get("open_alpha_0.10", {}).get("os_crc_1d_full", {})
                mean_acc = _safe_float(vd.get("closed_accuracy", {}).get("mean"))
                n_eval = int(vd.get("n_eval") or 0)
                if n_eval > 0:
                    single_k = max(0, min(n_eval, int(round(mean_acc * n_eval))))
                    ci_pair = clopper_pearson_ci(single_k, n_eval)
                else:
                    ci_pair = (None, None)
                out.setdefault(str(fam), {})[str(var)] = {
                    "mean_acc": mean_acc,
                    "acc_ci95": ci_pair,
                    "mean_top1_ece": _safe_opt_float(vd.get("closed_top1_ece", {}).get("mean")),
                    "mean_os_auroc_full": _safe_float(vd.get("open_miss_auroc_full", {}).get("mean")),
                    "crc10_risk": _safe_float(crc10.get("marginal_selective_risk", {}).get("mean")),
                    "crc10_ans": _safe_float(crc10.get("answer_rate", {}).get("mean")),
                }
        if out:
            return out

    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for p in sorted(s3a_dir.glob("stage3a_*.json")):
        if p.name == "stage3a_summary.json":
            continue
        rec = _load_json(p)
        if not rec or "family" not in rec or "variant" not in rec:
            continue
        if not isinstance(rec.get("closed_set"), dict) or not isinstance(rec.get("open_set"), dict):
            continue
        grouped.setdefault((str(rec["family"]), str(rec["variant"])), []).append(rec)

    for (fam, var), cells in sorted(grouped.items()):
        accs = [_safe_float(c["closed_set"].get("accuracy")) for c in cells]
        eces = [_safe_opt_float(c["closed_set"].get("top1_ece")) for c in cells]
        valid_eces = [e for e in eces if e is not None]
        aurocs = [_safe_float(c["open_set"].get("miss_detection_auroc_full")) for c in cells]
        crc_risks = [
            _safe_float(
                c["open_set"].get("by_alpha", {}).get("alpha_0.10", {}).get("os_crc_1d_full", {}).get("marginal_selective_risk")
            )
            for c in cells
        ]
        crc_ans = [
            _safe_float(
                c["open_set"].get("by_alpha", {}).get("alpha_0.10", {}).get("os_crc_1d_full", {}).get("answer_rate")
            )
            for c in cells
        ]
        single_ns = [int(c["closed_set"].get("n_eval") or 0) for c in cells if int(c["closed_set"].get("n_eval") or 0) > 0]
        mean_acc_val = float(np.mean(accs))
        if single_ns:
            n_single = int(round(float(np.mean(single_ns))))
            k_single = max(0, min(n_single, int(round(mean_acc_val * n_single))))
            ci_pair = clopper_pearson_ci(k_single, n_single)
        else:
            ci_pair = (None, None)
        out.setdefault(fam, {})[var] = {
            "mean_acc": mean_acc_val,
            "acc_ci95": ci_pair,
            "mean_top1_ece": float(np.mean(valid_eces)) if valid_eces else None,
            "mean_os_auroc_full": float(np.mean(aurocs)),
            "crc10_risk": float(np.mean(crc_risks)),
            "crc10_ans": float(np.mean(crc_ans)),
        }
    return out


def _plot_fig1_h1_paradox(results_dir: Path, fig_dir: Path, plt: Any) -> Optional[str]:
    """Figure 1: Stage 0 PhraseTable Recall vs Accuracy + Closed-Set Clopper-Pearson CI."""
    fw_path = results_dir / "stage0" / "firewall" / "stage0_firewall_summary.json"
    fw = _load_json(fw_path)
    if not fw:
        return None

    pt_rows = [
        r
        for r in fw.get("phrasetable_results", [])
        if isinstance(r, dict) and isinstance(r.get("variants"), dict)
    ]

    # Collect Stage 0 Closed-Set candid_firewall vs k1_baseline comparison
    closed_by_fam: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for row in fw.get("closed_results", []) if isinstance(fw.get("closed_results"), list) else []:
        if not isinstance(row, dict):
            continue
        fam = str(row.get("family", ""))
        var = str(row.get("variant", ""))
        if fam and var in ("k1_baseline", "candid_firewall"):
            closed_by_fam.setdefault(fam, {})[var] = row
    closed_fams = [
        f
        for f in ALL_FAMILIES
        if f in closed_by_fam and "k1_baseline" in closed_by_fam[f] and "candid_firewall" in closed_by_fam[f]
    ]
    for f in sorted(set(closed_by_fam.keys()) - set(ALL_FAMILIES)):
        if "k1_baseline" in closed_by_fam[f] and "candid_firewall" in closed_by_fam[f]:
            closed_fams.append(f)

    if not pt_rows and not closed_fams:
        return None

    n_panels = len(pt_rows) + (1 if closed_fams else 0)
    if len(pt_rows) == 1 and closed_fams:
        fig, axes = plt.subplots(
            1,
            2,
            figsize=(12.0, 4.5),
            gridspec_kw={"width_ratios": [1.48, 1.0]},
        )
        axes_list = list(axes)
    else:
        fig, axes = plt.subplots(1, n_panels, figsize=(5.8 * n_panels, 4.5), squeeze=False)
        axes_list = list(axes[0])

    ax_idx = 0
    order = [
        ("phase1_control", "P1 Control\n(K=8)"),
        ("phase1_diverse", "P1 Diverse\n(Paradox)"),
        ("candid_firewall_k1", "Firewall\n(K=1)"),
        ("candid_firewall_k8", "Firewall\n(K=8, Ours)"),
        ("wo_stop_grad_k8", "w/o stop_grad\n(K=8)"),
    ]
    for entry in pt_rows:
        ax = axes_list[ax_idx]
        ax_idx += 1
        fam = _fam_label(str(entry.get("family", "unknown")))
        vars_d = entry["variants"]
        x = np.arange(len(order))
        recalls = [_safe_float(vars_d.get(k, {}).get("recall")) for k, _ in order]
        accs = [_safe_float(vars_d.get(k, {}).get("accuracy")) for k, _ in order]
        w = 0.36
        b_rec = ax.bar(
            x - w / 2,
            recalls,
            w,
            label="Option Recall R@K",
            color=OKABE_ITO["blue"],
            edgecolor="#FFFFFF",
            linewidth=0.6,
            zorder=3,
        )
        b_acc = ax.bar(
            x + w / 2,
            accs,
            w,
            label="Top-1 Accuracy",
            color=OKABE_ITO["green"],
            edgecolor="#FFFFFF",
            linewidth=0.6,
            zorder=3,
        )
        for b, v in zip(b_rec, recalls):
            ax.text(
                b.get_x() + b.get_width() / 2,
                v + 0.018,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.0,
                color=OKABE_ITO["black"],
            )
        for b, v in zip(b_acc, accs):
            ax.text(
                b.get_x() + b.get_width() / 2,
                v + 0.018,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.0,
                color=OKABE_ITO["black"],
            )

        # Annotate Recall-vs-Alignment paradox gap cleanly in open space above P1 Diverse Acc bar
        div_rec = recalls[1]
        div_acc = accs[1]
        if div_rec - div_acc > 0.25:
            gap_pp = 100.0 * (div_rec - div_acc)
            ax.annotate(
                f"−{gap_pp:.1f}pp\ngap",
                xy=(1 + w / 2, div_acc + 0.080),
                xytext=(1 + w / 2 + 0.02, min(0.95, div_acc + 0.29)),
                ha="center",
                va="bottom",
                fontsize=7.2,
                fontweight="bold",
                color=OKABE_ITO["vermilion"],
                bbox=dict(facecolor="#FFFFFF", edgecolor="none", alpha=0.88, pad=0.4),
                arrowprops=dict(arrowstyle="->", color=OKABE_ITO["vermilion"], lw=1.0),
                zorder=6,
            )

        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in order], fontsize=8.5)
        ax.set_ylim(0.0, 1.15)
        ax.set_ylabel("Score")
        panel_prefix = "(a) " if n_panels > 1 else ""
        ax.set_title(f"{panel_prefix}Regime 0-PhraseTable ({fam}, T=1)", pad=22, fontweight="bold")
        ax.legend(
            frameon=False,
            fontsize=8.5,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.005),
            ncol=2,
        )

    if closed_fams:
        ax = axes_list[ax_idx]
        x = np.arange(len(closed_fams))
        w = 0.34
        k1_accs, fw_accs = [], []
        k1_cis, fw_cis = [], []
        x_labels = []
        for f in closed_fams:
            r_k1 = closed_by_fam[f]["k1_baseline"]
            r_fw = closed_by_fam[f]["candid_firewall"]
            a_k1 = _safe_float(r_k1.get("accuracy"))
            a_fw = _safe_float(r_fw.get("accuracy"))
            k1_accs.append(a_k1)
            fw_accs.append(a_fw)

            ci_k1 = _parse_ci95(r_k1.get("accuracy_ci95"))
            if ci_k1 == (None, None) and int(r_k1.get("n_eval") or 0) > 0:
                n1 = int(r_k1["n_eval"])
                ci_k1 = clopper_pearson_ci(int(round(a_k1 * n1)), n1)
            ci_fw = _parse_ci95(r_fw.get("accuracy_ci95"))
            if ci_fw == (None, None) and int(r_fw.get("n_eval") or 0) > 0:
                n2 = int(r_fw["n_eval"])
                ci_fw = clopper_pearson_ci(int(round(a_fw * n2)), n2)
            k1_cis.append(ci_k1)
            fw_cis.append(ci_fw)

            n_eval = int(r_fw.get("n_eval") or r_k1.get("n_eval") or 0)
            x_labels.append(f"{_fam_label(f)}\n(n={n_eval:,})" if n_eval > 0 else _fam_label(f))

        yerr_k1 = _ci_to_yerr(k1_accs, k1_cis)
        yerr_fw = _ci_to_yerr(fw_accs, fw_cis)
        err_kw = dict(capsize=3.5, elinewidth=1.15, ecolor=OKABE_ITO["black"], capthick=1.15)

        b_k1 = ax.bar(
            x - w / 2,
            k1_accs,
            w,
            yerr=yerr_k1,
            error_kw=err_kw,
            label="K=1 Baseline",
            color=OKABE_ITO["orange"],
            hatch="///",
            edgecolor="#FFFFFF",
            linewidth=0.6,
            zorder=3,
        )
        b_fw = ax.bar(
            x + w / 2,
            fw_accs,
            w,
            yerr=yerr_fw,
            error_kw=err_kw,
            label="CANDID-Firewall (Ours)",
            color=OKABE_ITO["green"],
            edgecolor="#FFFFFF",
            linewidth=0.6,
            zorder=3,
        )

        for b, v, (_, hi) in zip(b_k1, k1_accs, k1_cis):
            top = hi if hi is not None else v
            ax.text(
                b.get_x() + b.get_width() / 2,
                top + 0.020,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                color=OKABE_ITO["black"],
            )
        for b, v, (_, hi) in zip(b_fw, fw_accs, fw_cis):
            top = hi if hi is not None else v
            ax.text(
                b.get_x() + b.get_width() / 2,
                top + 0.020,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
                color=OKABE_ITO["black"],
            )

        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, fontsize=8.8)
        ax.set_ylim(0.0, 1.15)
        ax.set_ylabel("Closed-Set Top-1 Accuracy (95% CP CI)")
        panel_prefix = "(b) " if len(pt_rows) == 1 else ""
        ax.set_title(f"{panel_prefix}Regime 0-Closed: Firewall vs. K=1 Baseline", pad=22, fontweight="bold")
        ax.legend(
            frameon=False,
            fontsize=8.5,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.005),
            ncol=2,
        )

    rep = _load_json(results_dir / "phase2_final_report.json")
    h1_status = ((rep or {}).get("hypotheses") or {}).get("H1", {}).get("status")
    if h1_status == "KILLED":
        fig1_title = "CANDID Phase 2 (H1 = KILLED): Recall-vs-Alignment Paradox & Closed-Set Parity"
    elif h1_status in ("PASS", "PARTIAL"):
        fig1_title = f"CANDID Phase 2 (H1 = {h1_status}): Resolving the Recall-vs-Alignment Paradox & Closed-Set Parity"
    else:
        fig1_title = "CANDID Phase 2 (H1): Resolving the Recall-vs-Alignment Paradox & Closed-Set Parity"

    fig.suptitle(
        fig1_title,
        fontsize=11.5,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()
    out_p = fig_dir / "fig1_h1_paradox_resolution.png"
    res = _save_figure(fig, out_p, dpi=300)
    plt.close(fig)
    return res


def _plot_fig2_h2_latency(results_dir: Path, fig_dir: Path, plt: Any) -> Optional[str]:
    """Figure 2: Matched 7.62B Latency Parity (T4 NF4) + Transparent L4 BF16 vLLM Ceiling."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    lp = _load_json(results_dir / "stage1" / "latency_parity_pytorch.json")
    if lp is None:
        lp = _load_json(results_dir / "s0s1_bundle" / "stage1" / "latency_parity_pytorch.json")
    if not lp:
        return None

    lv = _load_json(results_dir / "stage1_vllm" / "latency_ceiling_vllm.json") or {}
    lv_manifest = _load_json(results_dir / "stage1_vllm" / "manifest.json") or {}

    parity_gpu = str(lp.get("gpu_name") or "Parity GPU")
    prec_raw = str(lp.get("dream_precision_mode") or "").lower()
    parity_prec = "NF4" if "nf4" in prec_raw else ("BF16" if "bf16" in prec_raw else "FP16")
    vllm_gpu = str(
        lv.get("gpu_name")
        or (lv_manifest.get("hardware") or {}).get("gpu_name")
        or "NVIDIA L4"
    )
    vllm_prec_raw = str(lv.get("precision") or "bfloat16").lower()
    vllm_prec = (
        "BF16"
        if ("bf16" in vllm_prec_raw or "bfloat16" in vllm_prec_raw)
        else ("FP16" if ("fp16" in vllm_prec_raw or "float16" in vllm_prec_raw) else vllm_prec_raw.upper())
    )
    vllm_gpu_short = vllm_gpu.replace("NVIDIA ", "").strip()

    # Determine unit cleanly (seconds when live T4/L4 >= 5,000 ms; ms for small synthetic tests)
    all_raw_ms: List[float] = []
    for max_tok in (64, 256):
        for T in (4, 8, 16):
            rec = lp.get("dream_fast_dllm_d5p4", {}).get(f"tok{max_tok}_T{T}")
            if isinstance(rec, dict) and rec.get("bs1_bo8_p50_ms") is not None:
                all_raw_ms.append(_safe_float(rec["bs1_bo8_p50_ms"]))
        ar_rec = lp.get("qwen25_pytorch_sdpa_ar", {}).get(f"tok{max_tok}")
        if isinstance(ar_rec, dict) and ar_rec.get("bs1_bo8_p50_ms") is not None:
            all_raw_ms.append(_safe_float(ar_rec["bs1_bo8_p50_ms"]))
        vl_rec = lv.get(f"tok{max_tok}")
        if isinstance(vl_rec, dict) and vl_rec.get("bs1_bo8_p50_ms") is not None:
            all_raw_ms.append(_safe_float(vl_rec["bs1_bo8_p50_ms"]))

    if not all_raw_ms:
        return None

    use_sec = max(all_raw_ms) >= 5000.0
    scale = 1000.0 if use_sec else 1.0
    unit_label = "bs=1 Bo8 p50 Latency (s)" if use_sec else "bs=1 Bo8 p50 Latency (ms)"

    def _fmt_val(v: float) -> str:
        if use_sec:
            return f"{v:.2f}s" if v < 10.0 else f"{v:.1f}s"
        return f"{v:.0f}ms"

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.7))
    any_panel = False
    has_vllm_any = False

    dream_specs = [
        (4, OKABE_ITO["green"]),
        (8, OKABE_ITO["blue"]),
        (16, OKABE_ITO["purple"]),
    ]

    for panel_idx, (ax, max_tok) in enumerate(zip(axes, (64, 256))):
        labels: List[str] = []
        vals: List[float] = []
        colors: List[str] = []
        hatches: List[str] = []
        edge_cols: List[str] = []
        alphas: List[float] = []
        speedups: List[Optional[float]] = []

        ar_rec = lp.get("qwen25_pytorch_sdpa_ar", {}).get(f"tok{max_tok}")
        ar_ms = _safe_opt_float(ar_rec.get("bs1_bo8_p50_ms")) if isinstance(ar_rec, dict) else None
        ar_val = ar_ms / scale if ar_ms is not None else None

        for T, col in dream_specs:
            k = f"tok{max_tok}_T{T}"
            rec = lp.get("dream_fast_dllm_d5p4", {}).get(k)
            if isinstance(rec, dict) and rec.get("bs1_bo8_p50_ms") is not None:
                v_ms = _safe_float(rec["bs1_bo8_p50_ms"])
                labels.append(f"Dream-7B\nD5P4\n(T={T})")
                vals.append(v_ms / scale)
                colors.append(col)
                hatches.append("")
                edge_cols.append("#FFFFFF")
                alphas.append(0.95)
                sp_dict = (lp.get("speedup_vs_pytorch_sdpa_ar") or {}).get(k) or {}
                sp = _safe_opt_float(sp_dict.get("bs1_speedup_vs_pytorch_ar"))
                if sp is None and ar_ms and v_ms > 0:
                    sp = ar_ms / v_ms
                speedups.append(sp)

        if ar_val is not None:
            labels.append("Qwen2.5-7B\nPyTorch-SDPA\n(AR Bo8)")
            vals.append(ar_val)
            colors.append(OKABE_ITO["vermilion"])
            hatches.append("")
            edge_cols.append("#FFFFFF")
            alphas.append(0.95)
            speedups.append(None)

        n_parity = len(labels)
        vl_rec = lv.get(f"tok{max_tok}")
        has_vllm = isinstance(vl_rec, dict) and vl_rec.get("bs1_bo8_p50_ms") is not None
        if has_vllm:
            has_vllm_any = True
            labels.append(f"Qwen2.5-7B\nvLLM Ceiling*\n({vllm_gpu_short} {vllm_prec})")
            vals.append(_safe_float(vl_rec["bs1_bo8_p50_ms"]) / scale)
            colors.append(OKABE_ITO["gray"])
            hatches.append("///")
            edge_cols.append(OKABE_ITO["black"])
            alphas.append(0.55)
            speedups.append(None)

        if labels:
            any_panel = True
            x = np.arange(len(labels), dtype=float)
            # Slight extra gap before the cross-hardware vLLM ceiling bar
            if has_vllm and n_parity > 0:
                x[-1] = x[-1] + 0.25

            bars = []
            for xi, v, col, h, ec, al in zip(x, vals, colors, hatches, edge_cols, alphas):
                b = ax.bar(
                    xi,
                    v,
                    width=0.62,
                    color=col,
                    hatch=h,
                    edgecolor=ec,
                    linewidth=0.85 if h else 0.6,
                    alpha=al,
                    zorder=3,
                )[0]
                bars.append(b)

            ymax = max(vals) * 1.24 if max(vals) > 0 else 1.0
            ax.set_ylim(0.0, ymax)

            # Horizontal dashed reference line across matched parity bars
            if ar_val is not None and n_parity > 0:
                ax.hlines(
                    ar_val,
                    xmin=-0.42,
                    xmax=x[n_parity - 1] + 0.42,
                    colors=OKABE_ITO["vermilion"],
                    linestyles="--",
                    linewidth=1.25,
                    alpha=0.80,
                    zorder=4,
                )

            # Vertical dotted separator between matched parity and cross-hardware vLLM ceiling
            if has_vllm and n_parity > 0:
                sep_x = 0.5 * (x[n_parity - 1] + x[-1])
                ax.axvline(sep_x, color=OKABE_ITO["gray"], linestyle=":", linewidth=1.15, zorder=2)

            # Value labels & speedup callout badge when Dream beats PyTorch-SDPA AR
            for idx_b, (b, v, sp) in enumerate(zip(bars, vals, speedups)):
                cx = b.get_x() + b.get_width() / 2
                ax.text(
                    cx,
                    v + ymax * 0.018,
                    _fmt_val(v),
                    ha="center",
                    va="bottom",
                    fontsize=8.3,
                    fontweight="bold" if (sp is not None and sp > 1.0) else "normal",
                    color=OKABE_ITO["black"],
                    zorder=5,
                )
                if sp is not None and sp > 1.0:
                    badge_y = min(ymax * 0.87, v + ymax * 0.145)
                    ax.annotate(
                        f"{sp:.2f}× faster\nvs. PyTorch AR",
                        xy=(cx, v + ymax * 0.075),
                        xytext=(cx, badge_y),
                        ha="center",
                        va="bottom",
                        fontsize=7.8,
                        fontweight="bold",
                        color=OKABE_ITO["green"],
                        bbox=dict(
                            boxstyle="round,pad=0.25",
                            facecolor="#FFFFFF",
                            edgecolor=OKABE_ITO["green"],
                            linewidth=1.0,
                        ),
                        arrowprops=dict(arrowstyle="->", color=OKABE_ITO["green"], lw=1.0),
                        zorder=6,
                    )

            ax.set_xticks(x)
            ax.set_xticklabels(labels, fontsize=8.1)
            ax.set_ylabel(unit_label)
        else:
            ax.text(0.5, 0.5, "PENDING", ha="center", va="center", transform=ax.transAxes, color=OKABE_ITO["gray"])
            ax.set_xticks([])
            ax.set_yticks([])

        prefix = "(a)" if panel_idx == 0 else "(b)"
        ax.set_title(
            f"{prefix} Matched 7.62B Parity (max_new_tokens={max_tok})",
            pad=10,
            fontweight="bold",
        )

    if any_panel:
        legend_handles = [
            Patch(
                facecolor="#FFFFFF",
                edgecolor=OKABE_ITO["black"],
                linewidth=1.1,
                label=f"Matched Parity: {parity_gpu}, {parity_prec} (PyTorch-SDPA)",
            ),
            Line2D(
                [0],
                [0],
                color=OKABE_ITO["vermilion"],
                linestyle="--",
                linewidth=1.3,
                label="Qwen2.5-7B PyTorch-SDPA AR Baseline",
            ),
        ]
        if has_vllm_any:
            legend_handles.append(
                Patch(
                    facecolor=OKABE_ITO["gray"],
                    alpha=0.55,
                    hatch="///",
                    edgecolor=OKABE_ITO["black"],
                    label=f"*Reference Ceiling: {vllm_gpu}, {vllm_prec} (vLLM) — different hardware/precision",
                )
            )

        fig.suptitle(
            "CANDID Phase 2 (H2 = KILLED): Exact Parameter-Matched 7.62B Latency Parity",
            fontsize=11.5,
            fontweight="bold",
            y=1.01,
        )
        fig.legend(
            handles=legend_handles,
            loc="lower center",
            bbox_to_anchor=(0.5, -0.07),
            ncol=2 if len(legend_handles) <= 2 else 3,
            frameon=False,
            fontsize=8.3,
        )
        fig.tight_layout()
        out_p = fig_dir / "fig2_h2_latency_parity.png"
        res = _save_figure(fig, out_p, dpi=300)
        plt.close(fig)
        return res

    plt.close(fig)
    return None


def _plot_fig3_h4_calibration(results_dir: Path, fig_dir: Path, plt: Any) -> Optional[str]:
    """Figure 3: H4 Open-Set Calibration across all measured families (alpha=0.10)."""
    rep = _load_json(results_dir / "phase2_final_report.json")
    if not rep:
        return None
    cal_by_fam = rep.get("calibration_by_family", {})
    if not isinstance(cal_by_fam, dict) or not cal_by_fam:
        return None

    raw_fams = [
        f
        for f in cal_by_fam.keys()
        if isinstance(cal_by_fam[f], dict)
        and isinstance(cal_by_fam[f].get("os_crc_1d_alpha_0.10"), dict)
        and isinstance(cal_by_fam[f].get("legacy_closed_split_cp_alpha_0.10"), dict)
        and isinstance(cal_by_fam[f].get("baseline_1d_maxprob_alpha_0.10"), dict)
    ]
    fams = [f for f in ALL_FAMILIES if f in raw_fams] + sorted(set(raw_fams) - set(ALL_FAMILIES))
    if not fams:
        return None

    x = np.arange(len(fams))
    w = 0.36
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7))

    marg_crc = [_safe_float(cal_by_fam[f]["os_crc_1d_alpha_0.10"].get("marginal_selective_risk")) for f in fams]
    marg_scp = [_safe_float(cal_by_fam[f]["legacy_closed_split_cp_alpha_0.10"].get("marginal_selective_risk")) for f in fams]
    ci_crc = [_parse_ci95(cal_by_fam[f]["os_crc_1d_alpha_0.10"].get("marginal_selective_risk_ci95")) for f in fams]
    ci_scp = [_parse_ci95(cal_by_fam[f]["legacy_closed_split_cp_alpha_0.10"].get("marginal_selective_risk_ci95")) for f in fams]

    ans_crc = [_safe_float(cal_by_fam[f]["os_crc_1d_alpha_0.10"].get("answer_rate")) for f in fams]
    ans_mp = [_safe_float(cal_by_fam[f]["baseline_1d_maxprob_alpha_0.10"].get("answer_rate")) for f in fams]
    ci_ans_crc = [_parse_ci95(cal_by_fam[f]["os_crc_1d_alpha_0.10"].get("answer_rate_ci95")) for f in fams]
    ci_ans_mp = [_parse_ci95(cal_by_fam[f]["baseline_1d_maxprob_alpha_0.10"].get("answer_rate_ci95")) for f in fams]

    err_kw = dict(capsize=2.8, elinewidth=1.0, ecolor=OKABE_ITO["black"], capthick=1.0)
    disp_fams = [_fam_label(f) for f in fams]

    # Panel A: Empirical Marginal Selective Risk
    b1 = ax1.bar(
        x - w / 2,
        marg_crc,
        w,
        yerr=_ci_to_yerr(marg_crc, ci_crc),
        error_kw=err_kw,
        label="OS-CRC-1D (Ours)",
        color=OKABE_ITO["green"],
        edgecolor="#FFFFFF",
        linewidth=0.6,
        zorder=3,
    )
    b2 = ax1.bar(
        x + w / 2,
        marg_scp,
        w,
        yerr=_ci_to_yerr(marg_scp, ci_scp),
        error_kw=err_kw,
        label="Closed Split-CP",
        color=OKABE_ITO["vermilion"],
        hatch="///",
        edgecolor="#FFFFFF",
        linewidth=0.6,
        zorder=3,
    )
    ax1.axhline(
        0.10,
        color=OKABE_ITO["black"],
        linestyle="--",
        linewidth=1.3,
        label=r"Target $\alpha = 0.10$",
        zorder=3,
    )

    risk_tops = [
        max(v, hi) if hi is not None else v
        for v, (_, hi) in zip(marg_crc + marg_scp, ci_crc + ci_scp)
    ]
    ymax_risk = min(1.08, max(max(risk_tops, default=0.15) * 1.24, 0.16))
    ax1.set_ylim(0.0, ymax_risk)
    ax1.set_xticks(x)
    ax1.set_xticklabels(disp_fams, rotation=16, ha="right", fontsize=8.8)
    ax1.set_ylabel("Empirical Marginal Selective Risk")
    ax1.set_title(r"(a) Open-Set Risk Control at $\alpha = 0.10$", pad=24, fontweight="bold")
    ax1.legend(
        frameon=False,
        fontsize=8.3,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.005),
        ncol=3,
        columnspacing=1.0,
        handletextpad=0.5,
    )
    for b, v, (_, hi) in zip(list(b1) + list(b2), marg_crc + marg_scp, ci_crc + ci_scp):
        top = max(v, hi) if hi is not None else v
        y_pos = top + ymax_risk * 0.018
        est_y_center = y_pos + ymax_risk * 0.016
        # Avoid y=0.10 dashed-line collision on any label whose center falls within 0.10 +/- 0.018
        if abs(est_y_center - 0.10) <= 0.018:
            y_pos = max(y_pos, 0.109)
        ax1.text(
            b.get_x() + b.get_width() / 2,
            y_pos,
            f"{v:.3f}",
            ha="center",
            va="bottom",
            fontsize=7.1,
            color=OKABE_ITO["black"],
            bbox=dict(facecolor="#FFFFFF", edgecolor="none", alpha=1.0, pad=0.8),
            zorder=7,
        )

    # Panel B: Answer Rate vs 1D MaxProb Baseline
    b3 = ax2.bar(
        x - w / 2,
        ans_crc,
        w,
        yerr=_ci_to_yerr(ans_crc, ci_ans_crc),
        error_kw=err_kw,
        label="OS-CRC-1D (Ours)",
        color=OKABE_ITO["blue"],
        edgecolor="#FFFFFF",
        linewidth=0.6,
        zorder=3,
    )
    sym_baseline = any(
        str(cal_by_fam[f].get("baseline_1d_mode") or "") == "symmetric_freq_exp_mean_log_conf"
        for f in fams
    )
    baseline_label = "1D Sym. Conf. Baseline" if sym_baseline else "1D MaxProb Baseline"
    b4 = ax2.bar(
        x + w / 2,
        ans_mp,
        w,
        yerr=_ci_to_yerr(ans_mp, ci_ans_mp),
        error_kw=err_kw,
        label=baseline_label,
        color=OKABE_ITO["orange"],
        hatch="///",
        edgecolor="#FFFFFF",
        linewidth=0.6,
        zorder=3,
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(disp_fams, rotation=16, ha="right", fontsize=8.8)
    ax2.set_ylim(0.0, 1.15)
    ax2.set_ylabel("Answer Rate (1 − Abstention)")
    ax2.set_title(r"(b) Answer-Rate Efficiency at $\alpha = 0.10$", pad=24, fontweight="bold")
    ax2.legend(
        frameon=False,
        fontsize=8.3,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.005),
        ncol=2,
        columnspacing=1.2,
    )
    for b, v, (_, hi) in zip(list(b3) + list(b4), ans_crc + ans_mp, ci_ans_crc + ci_ans_mp):
        top = max(v, hi) if hi is not None else v
        ax2.text(
            b.get_x() + b.get_width() / 2,
            top + 0.018,
            f"{v:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.6,
            color=OKABE_ITO["black"],
        )

    # Dynamic average answer-rate delta/gain badge in clean headroom
    diffs = [c - m for c, m in zip(ans_crc, ans_mp)]
    mean_gain_pp = 100.0 * float(np.mean(diffs))
    n_wins = sum(1 for d in diffs if d > 0.0)
    if mean_gain_pp >= 0.0:
        badge_txt = f"Mean Answer-Rate Gain: {mean_gain_pp:+.1f}pp ({n_wins}/{len(fams)} families)"
        badge_col = OKABE_ITO["blue"]
    else:
        badge_txt = f"Mean Answer-Rate Delta: {mean_gain_pp:+.1f}pp ({n_wins}/{len(fams)} > 0)"
        badge_col = OKABE_ITO["vermilion"]
    ax2.text(
        0.50,
        0.955,
        badge_txt,
        transform=ax2.transAxes,
        ha="center",
        va="top",
        fontsize=8.2,
        fontweight="bold",
        color=badge_col,
        bbox=dict(
            boxstyle="round,pad=0.30",
            facecolor="#FFFFFF",
            edgecolor=badge_col,
            linewidth=1.0,
            alpha=0.95,
        ),
        zorder=5,
    )

    sources = {str(cal_by_fam[f].get("source", "stage3b_generative")) for f in fams}
    hyps = rep.get("hypotheses") or {}
    h4_fw_obj = hyps.get("H4_firewall_open_set") or {}
    h4_fw_status = h4_fw_obj.get("status")
    h4_gen_status = (hyps.get("H4_generative_open_set") or {}).get("status")
    h4_status = (hyps.get("H4") or {}).get("status")
    viols_2se = h4_fw_obj.get("large_cal_2se_violations") or []

    if sources == {"stage3a_firewall"}:
        if h4_fw_status == "KILLED":
            if "hellaswag" in viols_2se:
                title = (
                    f"CANDID Phase 2 (H4 Firewall = KILLED on HellaSwag Shift): "
                    f"Open-Set Calibration ({len(fams)}/{len(ALL_FAMILIES)} Families)"
                )
            else:
                title = (
                    f"CANDID Phase 2 (H4 Firewall = KILLED): "
                    f"Open-Set Calibration ({len(fams)}/{len(ALL_FAMILIES)} Families)"
                )
        elif h4_fw_status in ("PASS", "PARTIAL"):
            title = (
                f"CANDID Phase 2 (H4 Firewall = {h4_fw_status}): "
                f"Dual-Certified Open-Set Calibration ({len(fams)}/{len(ALL_FAMILIES)} Families)"
            )
        else:
            title = f"CANDID Phase 2 (H4 — Stage 3a Firewall Open-Set): Dual-Certified Calibration ({len(fams)}/{len(ALL_FAMILIES)} Families)"
    elif len(sources) > 1:
        status_tag = f" = {h4_status}" if h4_status else ""
        title = f"CANDID Phase 2 (H4{status_tag}): Dual-Certified Open-Set Calibration ({len(fams)} Families, Stage 3b + 3a)"
    else:
        status_tag = f" = {h4_gen_status}" if h4_gen_status else ""
        title = f"CANDID Phase 2 (H4{status_tag}): Dual-Certified Open-Set Calibration ({len(fams)}/{len(ALL_FAMILIES)} Families)"

    fig.suptitle(title, fontsize=11.5, fontweight="bold", y=1.03)
    fig.tight_layout()
    out_p = fig_dir / "fig3_h4_open_set_calibration.png"
    res = _save_figure(fig, out_p, dpi=300)
    plt.close(fig)
    return res


def _plot_fig4_stage3a_ablation(results_dir: Path, fig_dir: Path, plt: Any) -> Optional[str]:
    """Figure 4: Stage 3a Firewall Ablation (2x2 clean Okabe-Ito layout across 6 families)."""
    from matplotlib.patches import Patch

    s3a_map = _load_stage3a_ablation_map(results_dir)
    if not s3a_map:
        return None
    fams = [f for f in ALL_FAMILIES if f in s3a_map] + sorted(set(s3a_map.keys()) - set(ALL_FAMILIES))
    if not fams:
        return None

    x = np.arange(len(fams))
    w = 0.36
    disp_fams = [_fam_label(f) for f in fams]
    err_kw = dict(capsize=2.8, elinewidth=1.0, ecolor=OKABE_ITO["black"], capthick=1.0)

    def _get(var: str, key: str) -> List[float]:
        vals = []
        for f in fams:
            v = s3a_map[f].get(var, {}).get(key)
            vals.append(float(v) if v is not None and np.isfinite(float(v)) else np.nan)
        return vals

    def _get_ci(var: str) -> List[Tuple[Optional[float], Optional[float]]]:
        return [s3a_map[f].get(var, {}).get("acc_ci95", (None, None)) for f in fams]

    fw_ece = _get("candid_firewall", "mean_top1_ece")
    ns_ece = _get("wo_stop_grad", "mean_top1_ece")
    fw_auc = _get("candid_firewall", "mean_os_auroc_full")
    ns_auc = _get("wo_stop_grad", "mean_os_auroc_full")
    fw_acc = _get("candid_firewall", "mean_acc")
    ns_acc = _get("wo_stop_grad", "mean_acc")
    fw_acc_ci = _get_ci("candid_firewall")
    ns_acc_ci = _get_ci("wo_stop_grad")
    fw_risk = _get("candid_firewall", "crc10_risk")
    ns_risk = _get("wo_stop_grad", "crc10_risk")

    fig, ((ax_ece, ax_acc), (ax_auc, ax_risk)) = plt.subplots(2, 2, figsize=(12.8, 7.6))

    def _draw_pair(
        ax: Any,
        v_fw: List[float],
        v_ns: List[float],
        *,
        ci_fw: Optional[List[Tuple[Optional[float], Optional[float]]]] = None,
        ci_ns: Optional[List[Tuple[Optional[float], Optional[float]]]] = None,
        fmt: str = "{:.2f}",
        y_pad_frac: float = 0.022,
        ymax: float = 1.15,
        label_fontsize: float = 7.4,
        white_halo: bool = False,
        avoid_hline: Optional[float] = None,
    ) -> None:
        yerr_f = _ci_to_yerr(v_fw, ci_fw) if ci_fw is not None else None
        yerr_n = _ci_to_yerr(v_ns, ci_ns) if ci_ns is not None else None
        b_fw = ax.bar(
            x - w / 2,
            np.nan_to_num(v_fw, nan=0.0),
            w,
            yerr=yerr_f,
            error_kw=err_kw,
            color=OKABE_ITO["blue"],
            edgecolor="#FFFFFF",
            linewidth=0.6,
            zorder=3,
        )
        b_ns = ax.bar(
            x + w / 2,
            np.nan_to_num(v_ns, nan=0.0),
            w,
            yerr=yerr_n,
            error_kw=err_kw,
            color=OKABE_ITO["vermilion"],
            hatch="///",
            edgecolor="#FFFFFF",
            linewidth=0.6,
            zorder=3,
        )
        ax.set_ylim(0.0, ymax)
        ax.set_xticks(x)
        ax.set_xticklabels(disp_fams, rotation=16, ha="right", fontsize=8.7)

        cis_f = ci_fw if ci_fw is not None else [(None, None)] * len(v_fw)
        cis_n = ci_ns if ci_ns is not None else [(None, None)] * len(v_ns)
        halo_kw: Dict[str, Any] = (
            {"bbox": dict(facecolor="#FFFFFF", edgecolor="none", alpha=1.0, pad=0.8)}
            if white_halo
            else {}
        )
        for bars_grp, vals_grp, cis_grp in ((b_fw, v_fw, cis_f), (b_ns, v_ns, cis_n)):
            for b, rv, (_, hi) in zip(bars_grp, vals_grp, cis_grp):
                if not np.isfinite(rv):
                    continue
                top = max(rv, hi) if hi is not None else rv
                y_pos = top + ymax * y_pad_frac
                va = "bottom"
                if avoid_hline is not None:
                    est_y_center = y_pos + ymax * 0.022
                    if abs(est_y_center - avoid_hline) <= 0.018:
                        if hi is None and rv >= 0.065:
                            # Place cleanly inside the bar below the dashed line
                            y_pos = rv - ymax * 0.065
                            va = "top"
                        else:
                            y_pos = max(y_pos, avoid_hline + 0.009)
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    y_pos,
                    fmt.format(rv),
                    ha="center",
                    va=va,
                    fontsize=label_fontsize,
                    color=OKABE_ITO["black"],
                    zorder=7,
                    **halo_kw,
                )

    # Panel A1: Top-1 ECE (lower is better; highlights 6/6 strict calibration wins)
    valid_ece_vals = [v for v in fw_ece + ns_ece if np.isfinite(v)]
    ymax_ece = max(max(valid_ece_vals, default=0.10) * 1.32, 0.08)
    _draw_pair(ax_ece, fw_ece, ns_ece, fmt="{:.3f}", ymax=ymax_ece, label_fontsize=7.0)
    ax_ece.set_ylabel("Top-1 ECE (↓ better)")
    ax_ece.set_title("Panel A1: Top-1 Calibration Error (ECE)", pad=8, fontweight="bold")
    ece_pairs = [(a, b) for a, b in zip(fw_ece, ns_ece) if np.isfinite(a) and np.isfinite(b)]
    if ece_pairs:
        ece_wins = sum(1 for a, b in ece_pairs if a < b)
        ax_ece.text(
            0.03,
            0.94,
            f"Firewall lower ECE: {ece_wins}/{len(ece_pairs)} families",
            transform=ax_ece.transAxes,
            ha="left",
            va="top",
            fontsize=8.2,
            fontweight="bold",
            color=OKABE_ITO["blue"],
            bbox=dict(
                boxstyle="round,pad=0.28",
                facecolor="#FFFFFF",
                edgecolor=OKABE_ITO["blue"],
                linewidth=1.0,
                alpha=0.95,
            ),
            zorder=5,
        )

    # Panel A2: Open-Set Miss Detection AUROC
    _draw_pair(ax_auc, fw_auc, ns_auc, fmt="{:.2f}", ymax=1.16, label_fontsize=7.5)
    ax_auc.axhline(
        0.50,
        color=OKABE_ITO["gray"],
        linestyle=":",
        linewidth=1.25,
        zorder=2,
        label="Chance AUROC (0.50)",
    )
    ax_auc.legend(frameon=False, fontsize=8.0, loc="upper right")
    ax_auc.set_ylabel("Open-Set Miss AUROC (↑ better)")
    ax_auc.set_title("Panel A2: Open-Set Miss Detection AUROC", pad=8, fontweight="bold")

    # Panel B1: Closed-Set Top-1 Accuracy with Clopper-Pearson 95% CIs
    _draw_pair(ax_acc, fw_acc, ns_acc, ci_fw=fw_acc_ci, ci_ns=ns_acc_ci, fmt="{:.2f}", ymax=1.14, label_fontsize=7.5)
    ax_acc.set_ylabel("Closed-Set Top-1 Acc (95% CP CI)")
    ax_acc.set_title("Panel B1: Closed-Set Top-1 Accuracy", pad=8, fontweight="bold")

    # Panel B2: OS-CRC-1D Empirical Selective Risk vs alpha=0.10
    valid_risks = [v for v in fw_risk + ns_risk if np.isfinite(v)]
    ymax_risk = max(max(valid_risks, default=0.14) * 1.32, 0.16)
    _draw_pair(
        ax_risk,
        fw_risk,
        ns_risk,
        fmt="{:.3f}",
        ymax=ymax_risk,
        label_fontsize=7.0,
        white_halo=True,
        avoid_hline=0.10,
    )
    ax_risk.axhline(
        0.10,
        color=OKABE_ITO["black"],
        linestyle="--",
        linewidth=1.3,
        zorder=3,
        label=r"Target $\alpha = 0.10$",
    )
    ax_risk.legend(frameon=False, fontsize=8.0, loc="upper right")
    ax_risk.set_ylabel("OS-CRC-1D Marginal Risk")
    ax_risk.set_title(r"Panel B2: OS-CRC-1D Empirical Risk ($\alpha = 0.10$)", pad=8, fontweight="bold")

    shared_handles = [
        Patch(facecolor=OKABE_ITO["blue"], edgecolor="#FFFFFF", label="CANDID-Firewall (with stop_grad)"),
        Patch(
            facecolor=OKABE_ITO["vermilion"],
            hatch="///",
            edgecolor="#FFFFFF",
            label="w/o stop_grad Ablation",
        ),
    ]
    fig.suptitle(
        f"CANDID Phase 2 (Stage 3a, H4 Firewall = KILLED): Gradient-Firewall Ablation Across {len(fams)}/{len(ALL_FAMILIES)} Families",
        fontsize=11.6,
        fontweight="bold",
        y=1.01,
    )
    fig.legend(
        handles=shared_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.975),
        ncol=2,
        frameon=False,
        fontsize=9.2,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.935), h_pad=1.8, w_pad=1.6)
    out_p = fig_dir / "fig4_stage3a_firewall_ablation.png"
    res = _save_figure(fig, out_p, dpi=300)
    plt.close(fig)
    return res


def _summarize_dream_rollout(
    results_dir: Path,
    family: str,
    steps_per_block: int,
    summary_cache: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Load exact R@8, maj@1, and Clopper-Pearson 95% CIs for a Dream-7B Stage 1 run."""
    s1_dir = results_dir / "stage1"
    jsonl_path = s1_dir / f"dream_base_{family}_eval_T{steps_per_block}_d5p4_s0.jsonl"
    rows = _load_jsonl(jsonl_path)
    if rows:
        n = len(rows)
        k_r8 = sum(1 for r in rows if bool(r.get("hit_at_8")))
        k_maj = sum(1 for r in rows if bool(r.get("hit_at_1_maj")))
        return {
            "n": n,
            "r8": k_r8 / n,
            "r8_ci95": clopper_pearson_ci(k_r8, n),
            "maj1": k_maj / n,
            "maj1_ci95": clopper_pearson_ci(k_maj, n),
        }

    rollouts = summary_cache.get("rollouts", {}) if isinstance(summary_cache, dict) else {}
    rec = rollouts.get(f"{family}_T{steps_per_block}_d5p4_s0")
    if isinstance(rec, dict) and int(rec.get("n_completed") or 0) > 0:
        n = int(rec["n_completed"])
        r8 = _safe_float(rec.get("R@8"))
        maj1 = _safe_float(rec.get("top1_maj"))
        r8_ci = _parse_ci95(rec.get("R@8_ci95"))
        if r8_ci == (None, None):
            r8_ci = clopper_pearson_ci(max(0, min(n, int(round(r8 * n)))), n)
        maj1_ci = clopper_pearson_ci(max(0, min(n, int(round(maj1 * n)))), n)
        return {
            "n": n,
            "r8": r8,
            "r8_ci95": r8_ci,
            "maj1": maj1,
            "maj1_ci95": maj1_ci,
        }
    return None


def _summarize_qwen_rollout(
    results_dir: Path,
    family: str,
    qwen_summary: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Aggregate multi-seed Qwen2.5-7B AR Bo8 R@8, maj@1, and single-split Clopper-Pearson 95% CIs.

    Prefers exact unrounded counts from serialized JSONLs when present so cross-model
    percentage-point gaps avoid double-rounding drift (e.g. HumanEval -50.79 pp exact).
    """
    s1v_dir = results_dir / "stage1_vllm"
    if s1v_dir.is_dir():
        jsonl_paths = sorted(s1v_dir.glob(f"qwen25_vllm_{family}_eval_s*.jsonl"))
        if jsonl_paths:
            per_seed_r8: List[float] = []
            per_seed_maj: List[float] = []
            per_seed_ns: List[int] = []
            for p in jsonl_paths:
                rows = _load_jsonl(p)
                if not rows:
                    continue
                n_row = len(rows)
                per_seed_ns.append(n_row)
                per_seed_r8.append(sum(1 for r in rows if bool(r.get("hit_at_8"))) / n_row)
                per_seed_maj.append(sum(1 for r in rows if bool(r.get("hit_at_1_maj"))) / n_row)
            if per_seed_ns:
                n_per_seed = int(round(float(np.mean(per_seed_ns))))
                mean_r8 = float(np.mean(per_seed_r8))
                mean_maj = float(np.mean(per_seed_maj))
                k_r8_single = max(0, min(n_per_seed, int(round(mean_r8 * n_per_seed))))
                k_maj_single = max(0, min(n_per_seed, int(round(mean_maj * n_per_seed))))
                return {
                    "n_per_seed": n_per_seed,
                    "n_seeds": len(per_seed_ns),
                    "tot_n": sum(per_seed_ns),
                    "r8": mean_r8,
                    "r8_ci95": clopper_pearson_ci(k_r8_single, n_per_seed),
                    "maj1": mean_maj,
                    "maj1_ci95": clopper_pearson_ci(k_maj_single, n_per_seed),
                }

    rollouts = qwen_summary.get("rollouts", {}) if isinstance(qwen_summary, dict) else {}
    seed_recs = [
        rec
        for rec in rollouts.values()
        if isinstance(rec, dict) and rec.get("family") == family and int(rec.get("n") or 0) > 0
    ]
    if seed_recs:
        n_per_seed = int(round(float(np.mean([int(r["n"]) for r in seed_recs]))))
        mean_r8 = float(np.mean([_safe_float(r.get("R@8")) for r in seed_recs]))
        mean_maj = float(np.mean([_safe_float(r.get("top1_maj")) for r in seed_recs]))
        k_r8_single = max(0, min(n_per_seed, int(round(mean_r8 * n_per_seed))))
        k_maj_single = max(0, min(n_per_seed, int(round(mean_maj * n_per_seed))))
        return {
            "n_per_seed": n_per_seed,
            "n_seeds": len(seed_recs),
            "tot_n": sum(int(r["n"]) for r in seed_recs),
            "r8": mean_r8,
            "r8_ci95": clopper_pearson_ci(k_r8_single, n_per_seed),
            "maj1": mean_maj,
            "maj1_ci95": clopper_pearson_ci(k_maj_single, n_per_seed),
        }
    return None


def _rolling_mean(vals: List[float], window: int = 10, min_periods: int = 5) -> List[float]:
    arr = np.asarray(vals, dtype=float)
    eff_min = min_periods if len(arr) >= min_periods else 1
    out: List[float] = []
    for i in range(len(arr)):
        if i + 1 < eff_min:
            out.append(float("nan"))
        else:
            out.append(float(np.mean(arr[max(0, i - window + 1) : i + 1])))
    return out


def _plot_fig5_h2_h3_rollouts_and_dqo(results_dir: Path, fig_dir: Path, plt: Any) -> Optional[str]:
    """Figure 5: Parameter-Matched 7.62B Rollout Frontier (H2) & Stage 2a DQO RL Curve (H3)."""
    dream_summary = _load_json(results_dir / "stage1" / "summary_dream_base_s0.json")
    qwen_summary = _load_json(results_dir / "stage1_vllm" / "qwen25_vllm_eval_summary.json")

    # Panel (a) verified rollout entries
    he_d_t4 = _summarize_dream_rollout(results_dir, "humaneval", 4, dream_summary)
    he_d_t8 = _summarize_dream_rollout(results_dir, "humaneval", 8, dream_summary)
    he_qwen = _summarize_qwen_rollout(results_dir, "humaneval", qwen_summary)
    cx_d_t8 = _summarize_dream_rollout(results_dir, "cruxeval", 8, dream_summary)
    cx_qwen = _summarize_qwen_rollout(results_dir, "cruxeval", qwen_summary)
    gsm_qwen = _summarize_qwen_rollout(results_dir, "gsm8k", qwen_summary)
    sst_qwen = _summarize_qwen_rollout(results_dir, "sst2", qwen_summary)

    clusters: List[Tuple[str, List[Tuple[str, str, Dict[str, Any]]]]] = []
    he_items: List[Tuple[str, str, Dict[str, Any]]] = []
    if he_d_t4 is not None:
        he_items.append(("he_d_t4", "Dream-7B\nD5P4 (T=4)", he_d_t4))
    if he_d_t8 is not None:
        he_items.append(("he_d_t8", "Dream-7B\nD5P4 (T=8)", he_d_t8))
    if he_qwen is not None:
        he_items.append(("he_qwen", f"Qwen2.5-7B\nAR Bo8 ({he_qwen['n_seeds']}s)", he_qwen))
    if he_items:
        he_n = he_d_t8["n"] if he_d_t8 else (he_d_t4["n"] if he_d_t4 else he_qwen["n_per_seed"])
        clusters.append((f"HumanEval (n={he_n})", he_items))

    cx_items: List[Tuple[str, str, Dict[str, Any]]] = []
    if cx_d_t8 is not None:
        cx_items.append(("cx_d_t8", f"Dream-7B\nT=8 (n={cx_d_t8['n']})", cx_d_t8))
    if cx_qwen is not None:
        cx_items.append(("cx_qwen", f"Qwen2.5-7B\nAR ({cx_qwen['n_seeds']}s, n={cx_qwen['n_per_seed']})", cx_qwen))
    if cx_items:
        clusters.append(("CRUXEval", cx_items))

    exact_items: List[Tuple[str, str, Dict[str, Any]]] = []
    if gsm_qwen is not None:
        exact_items.append(("gsm_qwen", f"GSM8K\n(n={gsm_qwen['n_per_seed']:,})", gsm_qwen))
    if sst_qwen is not None:
        exact_items.append(("sst_qwen", f"SST-2\n(n={sst_qwen['n_per_seed']:,})", sst_qwen))
    if exact_items:
        n_s_exact = gsm_qwen["n_seeds"] if gsm_qwen else sst_qwen["n_seeds"]
        clusters.append((f"Qwen2.5 {n_s_exact}-Seed Exact", exact_items))

    # Panel (b) verified Stage 2a DQO (+ optional unmasked GRPO overlay) logs
    dqo_log = _load_jsonl(results_dir / "stage2" / "train_log_reward_masked_dqo_s0.jsonl")
    dqo_summary = _load_json(results_dir / "stage2" / "stage2_dqo_reward_masked_dqo_s0_summary.json")

    grpo_log: List[Dict[str, Any]] = []
    grpo_summary: Optional[Dict[str, Any]] = None
    for grpo_dir in (results_dir / "stage2", results_dir / "stage2_grpo"):
        cand_log = _load_jsonl(grpo_dir / "train_log_unmasked_grpo_s0.jsonl")
        if cand_log:
            grpo_log = cand_log
            grpo_summary = _load_json(grpo_dir / "stage2_dqo_unmasked_grpo_s0_summary.json")
            break

    has_panel_a = len(clusters) > 0
    has_panel_b = len(dqo_log) > 0 or len(grpo_log) > 0
    if not has_panel_a and not has_panel_b:
        return None

    if has_panel_a and has_panel_b:
        fig, (ax_a, ax_b) = plt.subplots(
            1,
            2,
            figsize=(14.4, 5.35),
            gridspec_kw={"width_ratios": [1.38, 1.0]},
        )
    elif has_panel_a:
        fig, ax_a = plt.subplots(1, 1, figsize=(8.8, 5.1))
        ax_b = None
    else:
        fig, ax_b = plt.subplots(1, 1, figsize=(6.8, 5.1))
        ax_a = None

    # ---------------------------------------------------------------- Panel (a)
    if ax_a is not None:
        xs: List[float] = []
        keys: List[str] = []
        labels: List[str] = []
        r8_vals: List[float] = []
        r8_cis: List[Tuple[Optional[float], Optional[float]]] = []
        maj_vals: List[float] = []
        maj_cis: List[Tuple[Optional[float], Optional[float]]] = []
        cluster_spans: List[Tuple[str, float, float]] = []
        dividers: List[float] = []

        cursor = 0.0
        for c_idx, (c_title, items) in enumerate(clusters):
            if c_idx > 0:
                dividers.append(cursor - 0.15)
                cursor += 0.40
            start_x = cursor
            for key, lbl, rec in items:
                xs.append(cursor)
                keys.append(key)
                labels.append(lbl)
                r8_vals.append(_safe_float(rec["r8"]))
                r8_cis.append(rec["r8_ci95"])
                maj_vals.append(_safe_float(rec["maj1"]))
                maj_cis.append(rec["maj1_ci95"])
                cursor += 1.0
            end_x = cursor - 1.0
            cluster_spans.append((c_title, start_x, end_x))

        x_arr = np.asarray(xs, dtype=float)
        key_to_x = dict(zip(keys, xs))
        key_to_r8 = dict(zip(keys, r8_vals))
        key_to_r8_hi = {k: (hi if hi is not None else v) for k, v, (_, hi) in zip(keys, r8_vals, r8_cis)}

        w = 0.36
        err_kw = dict(capsize=2.8, elinewidth=1.0, ecolor=OKABE_ITO["black"], capthick=1.0)

        b_r8 = ax_a.bar(
            x_arr - w / 2,
            r8_vals,
            w,
            yerr=_ci_to_yerr(r8_vals, r8_cis),
            error_kw=err_kw,
            label="Proposal Recall R@8",
            color=OKABE_ITO["blue"],
            edgecolor="#FFFFFF",
            linewidth=0.6,
            zorder=3,
        )
        b_maj = ax_a.bar(
            x_arr + w / 2,
            maj_vals,
            w,
            yerr=_ci_to_yerr(maj_vals, maj_cis),
            error_kw=err_kw,
            label="Majority Vote maj@1",
            color=OKABE_ITO["green"],
            hatch="///",
            edgecolor="#FFFFFF",
            linewidth=0.6,
            zorder=3,
        )

        # Value labels placed cleanly above upper 95% CI caps
        for b, v, (_, hi) in zip(b_r8, r8_vals, r8_cis):
            top = max(v, hi) if hi is not None else v
            ax_a.text(
                b.get_x() + b.get_width() / 2,
                top + 0.016,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold",
                color=OKABE_ITO["black"],
                zorder=5,
            )
        for b, v, (_, hi) in zip(b_maj, maj_vals, maj_cis):
            top = max(v, hi) if hi is not None else v
            ax_a.text(
                b.get_x() + b.get_width() / 2,
                top + 0.016,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                color=OKABE_ITO["black"],
                zorder=5,
            )

        # Cluster dividers and top cluster headers
        for div_x in dividers:
            ax_a.axvline(div_x, color=OKABE_ITO["gray"], linestyle=":", linewidth=1.1, alpha=0.85, zorder=2)

        for c_title, sx, ex in cluster_spans:
            mid = 0.5 * (sx + ex)
            ax_a.text(
                mid,
                1.115,
                c_title,
                ha="center",
                va="center",
                fontsize=8.3,
                fontweight="bold",
                color=OKABE_ITO["black"],
                bbox=dict(
                    boxstyle="round,pad=0.22",
                    facecolor="#F5F7FA",
                    edgecolor=OKABE_ITO["gray"],
                    linewidth=0.65,
                ),
                zorder=5,
            )

        # Callout 1: Dream T=8 vs T=4 lift on HumanEval
        if "he_d_t4" in key_to_x and "he_d_t8" in key_to_x:
            lift_pp = 100.0 * (key_to_r8["he_d_t8"] - key_to_r8["he_d_t4"])
            t8_bar_x = key_to_x["he_d_t8"] - w / 2
            t8_top = key_to_r8_hi["he_d_t8"]
            ax_a.annotate(
                f"{lift_pp:+.2f}pp\n(T=8 vs. T=4)",
                xy=(t8_bar_x, t8_top + 0.068),
                xytext=(0.5 * (key_to_x["he_d_t4"] + key_to_x["he_d_t8"]) - 0.05, 0.575),
                ha="center",
                va="bottom",
                fontsize=7.4,
                fontweight="bold",
                color=OKABE_ITO["blue"],
                bbox=dict(
                    boxstyle="round,pad=0.24",
                    facecolor="#FFFFFF",
                    edgecolor=OKABE_ITO["blue"],
                    linewidth=0.95,
                    alpha=0.96,
                ),
                arrowprops=dict(arrowstyle="->", color=OKABE_ITO["blue"], lw=1.0),
                zorder=6,
            )

        # Callout 2: Candid H2 gap on HumanEval (Dream T=8 vs Qwen2.5 AR Bo8, explicitly labeled with seed count)
        if "he_d_t8" in key_to_x and "he_qwen" in key_to_x and he_qwen is not None:
            gap_he_pp = 100.0 * (key_to_r8["he_d_t8"] - key_to_r8["he_qwen"])
            gap_he_lbl = f"{gap_he_pp:+.2f}".replace("-", "\u2212")
            q_bar_x = key_to_x["he_qwen"] - w / 2
            q_r8 = key_to_r8["he_qwen"]
            he_q_seeds = int(he_qwen.get("n_seeds", 3))
            he_anchor_x = (
                0.5 * (key_to_x["he_d_t4"] + key_to_x["he_d_t8"]) + 0.05
                if "he_d_t4" in key_to_x
                else key_to_x["he_d_t8"]
            )
            ax_a.annotate(
                f"H2 gap: {gap_he_lbl}pp\nvs. {he_q_seeds}s AR Bo8",
                xy=(q_bar_x - 0.16, q_r8),
                xytext=(he_anchor_x, 0.875),
                ha="center",
                va="center",
                fontsize=7.4,
                fontweight="bold",
                color=OKABE_ITO["vermilion"],
                bbox=dict(
                    boxstyle="round,pad=0.24",
                    facecolor="#FFFFFF",
                    edgecolor=OKABE_ITO["vermilion"],
                    linewidth=0.95,
                    alpha=0.96,
                ),
                arrowprops=dict(arrowstyle="->", color=OKABE_ITO["vermilion"], lw=1.0),
                zorder=6,
            )

        # Callout 3: Candid H2 gap on CRUXEval (Dream T=8 vs Qwen2.5 AR Bo8, explicitly labeled with seed count)
        if "cx_d_t8" in key_to_x and "cx_qwen" in key_to_x and cx_qwen is not None:
            gap_cx_pp = 100.0 * (key_to_r8["cx_d_t8"] - key_to_r8["cx_qwen"])
            gap_cx_lbl = f"{gap_cx_pp:+.2f}".replace("-", "\u2212")
            d_cx_x = key_to_x["cx_d_t8"] - w / 2
            d_cx_top = key_to_r8_hi["cx_d_t8"]
            mid_cx = 0.5 * (key_to_x["cx_d_t8"] + key_to_x["cx_qwen"])
            cx_q_seeds = int(cx_qwen.get("n_seeds", 3))
            ax_a.annotate(
                f"H2 gap: {gap_cx_lbl}pp\nvs. {cx_q_seeds}s AR Bo8",
                xy=(d_cx_x + 0.06, d_cx_top + 0.068),
                xytext=(mid_cx, 0.575),
                ha="center",
                va="bottom",
                fontsize=7.4,
                fontweight="bold",
                color=OKABE_ITO["vermilion"],
                bbox=dict(
                    boxstyle="round,pad=0.24",
                    facecolor="#FFFFFF",
                    edgecolor=OKABE_ITO["vermilion"],
                    linewidth=0.95,
                    alpha=0.96,
                ),
                arrowprops=dict(arrowstyle="->", color=OKABE_ITO["vermilion"], lw=1.0),
                zorder=6,
            )

        ax_a.set_xlim(xs[0] - 0.58, xs[-1] + 0.58)
        ax_a.set_ylim(0.0, 1.19)
        ax_a.set_xticks(x_arr)
        ax_a.set_xticklabels(labels, fontsize=7.9)
        ax_a.set_ylabel("Exact-Verified Score (95% Clopper-Pearson CI)")
        prefix_a = "(a) " if has_panel_b else ""
        ax_a.set_title(
            f"{prefix_a}Parameter-Matched 7.62B Rollout Recall (R@8) & maj@1 Frontier (H2)",
            pad=38 if grpo_log else 24,
            fontweight="bold",
            fontsize=9.8,
        )
        ax_a.legend(
            frameon=False,
            fontsize=8.3,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.005),
            ncol=2,
            columnspacing=1.4,
        )

    # ---------------------------------------------------------------- Panel (b)
    if ax_b is not None:
        ax_r = ax_b.twinx()
        ax_r.spines["top"].set_visible(False)
        ax_r.spines["right"].set_visible(True)
        ax_r.spines["right"].set_color(OKABE_ITO["gray"])
        ax_r.grid(False)

        left_handles: List[Any] = []
        right_handles: List[Any] = []
        max_left_y = 0.0
        max_ent_y = 0.0
        max_step = 0

        if dqo_log:
            steps = [int(r.get("step", i)) for i, r in enumerate(dqo_log)]
            r8_raw = [_safe_float(r.get("R@8")) for r in dqo_log]
            p1_raw = [_safe_float(r.get("pass@1_mean")) for r in dqo_log]
            r8_roll = _rolling_mean(r8_raw, window=10, min_periods=5)
            p1_roll = _rolling_mean(p1_raw, window=10, min_periods=5)

            h_r8 = ax_b.plot(
                steps,
                r8_roll,
                color=OKABE_ITO["blue"],
                linestyle="-",
                linewidth=2.1,
                label="DQO R@8 (roll-10)",
                zorder=4,
            )[0]
            h_p1 = ax_b.plot(
                steps,
                p1_roll,
                color=OKABE_ITO["green"],
                linestyle="--",
                linewidth=1.9,
                label="DQO pass@1 (roll-10)",
                zorder=4,
            )[0]
            left_handles.extend([h_r8, h_p1])
            finite_dqo = [v for v in r8_roll + p1_roll if np.isfinite(v)]
            max_left_y = max(max_left_y, max(finite_dqo, default=0.0))
            max_step = max(max_step, max(steps, default=0))

            nz_pts = [
                (int(r.get("step", i)), _safe_float(r.get("entropy")))
                for i, r in enumerate(dqo_log)
                if _safe_float(r.get("entropy")) > 0.0
            ]
            if nz_pts:
                ent_x, ent_y = zip(*nz_pts)
                ax_r.plot(
                    ent_x,
                    ent_y,
                    color=OKABE_ITO["orange"],
                    linestyle=":",
                    linewidth=1.0,
                    alpha=0.55,
                    zorder=3,
                )
                h_ent = ax_r.scatter(
                    ent_x,
                    ent_y,
                    color=OKABE_ITO["orange"],
                    edgecolors="#FFFFFF",
                    linewidths=0.6,
                    s=38,
                    marker="o",
                    label="DQO Entropy (updated)",
                    zorder=5,
                )
                right_handles.append(h_ent)
                max_ent_y = max(max_ent_y, max(ent_y))

        if grpo_log:
            g_steps = [int(r.get("step", i)) for i, r in enumerate(grpo_log)]
            g_r8_roll = _rolling_mean([_safe_float(r.get("R@8")) for r in grpo_log], window=10, min_periods=5)
            h_gr8 = ax_b.plot(
                g_steps,
                g_r8_roll,
                color=OKABE_ITO["vermilion"],
                linestyle="-.",
                linewidth=1.9,
                label="Unmasked GRPO R@8",
                zorder=4,
            )[0]
            left_handles.append(h_gr8)
            finite_grpo = [v for v in g_r8_roll if np.isfinite(v)]
            max_left_y = max(max_left_y, max(finite_grpo, default=0.0))
            max_step = max(max_step, max(g_steps, default=0))

            g_nz = [
                (int(r.get("step", i)), _safe_float(r.get("entropy")))
                for i, r in enumerate(grpo_log)
                if _safe_float(r.get("entropy")) > 0.0
            ]
            if g_nz:
                gx, gy = zip(*g_nz)
                ax_r.plot(
                    gx,
                    gy,
                    color=OKABE_ITO["purple"],
                    linestyle=":",
                    linewidth=0.9,
                    alpha=0.55,
                    zorder=3,
                )
                h_gent = ax_r.scatter(
                    gx,
                    gy,
                    color=OKABE_ITO["purple"],
                    edgecolors="#FFFFFF",
                    linewidths=0.6,
                    s=38,
                    marker="^",
                    label="GRPO Entropy (updated)",
                    zorder=5,
                )
                right_handles.append(h_gent)
                max_ent_y = max(max_ent_y, max(gy))

        # Summary callout badge built strictly from verified summary/log stats
        badge_lines: List[str] = []
        n_steps_title = len(dqo_log) if dqo_log else len(grpo_log)
        he_rl_rows = 0
        if dqo_summary:
            r8_f20 = _safe_float(dqo_summary.get("mean_R@8_first20"))
            r8_l20 = _safe_float(dqo_summary.get("mean_R@8_last20"))
            ent_l20 = _safe_float(
                dqo_summary.get("mean_entropy_updated_steps")
                if dqo_summary.get("mean_entropy_updated_steps") is not None
                else (
                    dqo_summary.get("mean_entropy_last20_steps")
                    if dqo_summary.get("mean_entropy_last20_steps") is not None
                    else dqo_summary.get("mean_entropy_last20")
                )
            )
            collapsed = bool(dqo_summary.get("entropy_collapsed", False))
            he_rl_rows = int((dqo_summary.get("pool_meta") or {}).get("humaneval_rl_rows") or 0)
            n_steps_title = int(dqo_summary.get("steps_completed") or n_steps_title)
            badge_lines.append(
                f"DQO R@8 (first20→last20): {r8_f20:.2f} → {r8_l20:.2f} ({100.0 * (r8_l20 - r8_f20):+.1f}pp)"
            )
            collapse_str = "collapsed" if collapsed else "zero collapse"
            badge_lines.append(f"Mean updated entropy: {ent_l20:.2f} ({collapse_str})")
        elif dqo_log:
            r8_vals_all = [_safe_float(r.get("R@8")) for r in dqo_log]
            r8_f20 = float(np.mean(r8_vals_all[:20]))
            r8_l20 = float(np.mean(r8_vals_all[-20:]))
            nz_all = [_safe_float(r.get("entropy")) for r in dqo_log if _safe_float(r.get("entropy")) > 0.0]
            ent_l20 = float(np.mean(nz_all[-20:])) if nz_all else 0.0
            badge_lines.append(
                f"DQO R@8 (first20→last20): {r8_f20:.2f} → {r8_l20:.2f} ({100.0 * (r8_l20 - r8_f20):+.1f}pp)"
            )
            badge_lines.append(f"Mean updated entropy: {ent_l20:.2f}")

        if grpo_log:
            if grpo_summary:
                g_f20 = _safe_float(grpo_summary.get("mean_R@8_first20"))
                g_l20 = _safe_float(grpo_summary.get("mean_R@8_last20"))
                g_ent = _safe_float(
                    grpo_summary.get("mean_entropy_updated_steps")
                    if grpo_summary.get("mean_entropy_updated_steps") is not None
                    else (
                        grpo_summary.get("mean_entropy_last20_steps")
                        if grpo_summary.get("mean_entropy_last20_steps") is not None
                        else grpo_summary.get("mean_entropy_last20")
                    )
                )
                g_col = bool(grpo_summary.get("entropy_collapsed", False))
                badge_lines.append(
                    f"GRPO R@8: {g_f20:.2f} → {g_l20:.2f} ({100.0 * (g_l20 - g_f20):+.1f}pp); ent={g_ent:.2f} ({'collapsed' if g_col else 'zero collapse'})"
                )
            else:
                g_nz_all = [_safe_float(r.get("entropy")) for r in grpo_log if _safe_float(r.get("entropy")) > 0.0]
                g_ent = float(np.mean(g_nz_all[-20:])) if g_nz_all else 0.0
                badge_lines.append(f"GRPO updated entropy: {g_ent:.2f}")

        ax_b.set_xlim(-1.0, max(max_step + 1.5, 10.0))
        upper_prob_y = min(1.05, max(0.68, max_left_y * 1.42))
        ax_b.set_ylim(0.0, upper_prob_y)
        valid_prob_ticks = [t for t in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0) if t <= upper_prob_y + 1e-9]
        ax_b.set_yticks(valid_prob_ticks)
        ax_r.set_ylim(0.0, max(2.35, max_ent_y * 1.42))

        if badge_lines:
            ax_b.text(
                0.03,
                0.96,
                "\n".join(badge_lines),
                transform=ax_b.transAxes,
                ha="left",
                va="top",
                fontsize=7.6,
                fontweight="bold",
                color=OKABE_ITO["black"],
                bbox=dict(
                    boxstyle="round,pad=0.30",
                    facecolor="#FFFFFF",
                    edgecolor=OKABE_ITO["blue"],
                    linewidth=0.95,
                    alpha=0.95,
                ),
                zorder=7,
            )

        ax_b.set_xlabel("RL Training Step")
        ax_b.set_ylabel("Rolling-10 Metric (R@8, pass@1)")
        ax_r.set_ylabel("Updated-Step Token Entropy (nats)", color=OKABE_ITO["orange"])
        ax_r.tick_params(axis="y", colors=OKABE_ITO["orange"])

        prefix_b = "(b) " if has_panel_a else ""
        if grpo_log:
            _grpo_s = _load_json(results_dir / "stage2_grpo" / "stage2_dqo_unmasked_grpo_s0_summary.json") or {}
            grpo_prec = str(_grpo_s.get("precision_mode") or "").lower()
            grpo_gpu = str((_grpo_s.get("hardware") or {}).get("gpu_name") or "")
            if "bf16" in grpo_prec or "l4" in grpo_gpu.lower():
                hw_label = "DQO vs. GRPO (Matched L4 BF16)"
            elif "a100" in grpo_gpu.lower():
                hw_label = "DQO (L4 BF16) vs. GRPO (A100 BF16)"
            else:
                hw_label = "DQO (L4 BF16) vs. GRPO (T4 NF4)"
            title_b = f"{prefix_b}Stage 2a RL: {hw_label}, {n_steps_title} steps, {he_rl_rows} HE rows"
        else:
            title_b = f"{prefix_b}Stage 2a DQO RL (Dream-7B, L4 BF16, {n_steps_title} steps, {he_rl_rows} HumanEval rows)"
        ax_b.set_title(
            title_b,
            pad=38 if len(left_handles) + len(right_handles) > 3 else 24,
            fontweight="bold",
            fontsize=9.3,
        )

        all_handles = left_handles + right_handles
        ax_b.legend(
            handles=all_handles,
            frameon=False,
            fontsize=7.3 if len(all_handles) > 3 else 7.8,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.005),
            ncol=3,
            columnspacing=0.8,
            handletextpad=0.4,
        )

    fig.suptitle(
        "CANDID Phase 2 (H2 = KILLED, H3 = PARTIAL): Matched 7.62B Rollout Frontier & Stage 2a RL Trajectory"
        if grpo_log
        else "CANDID Phase 2 (H2 = KILLED, H3 = PARTIAL): Matched 7.62B Rollout Frontier & Stage 2a DQO Trajectory",
        fontsize=11.4,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    out_p = fig_dir / "fig5_h2_h3_rollouts_and_dqo.png"
    res = _save_figure(fig, out_p, dpi=300)
    plt.close(fig)
    return res


def generate_all_figures(results_dir: Path, fig_dir: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.linestyle": ":",
            "grid.alpha": 0.35,
            "grid.color": OKABE_ITO["gray"],
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "svg.fonttype": "none",
        }
    )

    fig_dir.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []

    for plot_fn in (
        _plot_fig1_h1_paradox,
        _plot_fig2_h2_latency,
        _plot_fig3_h4_calibration,
        _plot_fig4_stage3a_ablation,
        _plot_fig5_h2_h3_rollouts_and_dqo,
    ):
        out_p = plot_fn(results_dir, fig_dir, plt)
        if out_p is not None:
            generated.append(out_p)

    return generated


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results/phase2")
    ap.add_argument("--fig-dir", default="paper/figures")
    args = ap.parse_args()
    out = generate_all_figures(Path(args.results_dir), Path(args.fig_dir))
    print(
        json.dumps(
            {
                "generated_figures": out,
                "generated_svgs": [str(Path(p).with_suffix(".svg")) for p in out],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
