"""Pure-CPU unit tests for hardened audits in experiments/phase2/verify_paper_numbers.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.phase2 import verify_paper_numbers as vpn  # noqa: E402


def _failed_names(receipt: vpn.AuditReceipt) -> List[str]:
    return [c["name"] for c in receipt.checks if not c["passed"]]


def _make_rollout_row(k: int, *, with_genrm: bool = False, flags_k: int | None = None) -> Dict[str, Any]:
    fk = k if flags_k is None else flags_k
    row: Dict[str, Any] = {
        "sid": "item_0",
        "raw_candidates": [f"cand_{i}" for i in range(k)],
        "correct_flags": [i == 0 for i in range(fk)],
        "extracted": [f"ext_{i}" for i in range(k)],
        "hit_at_8": True,
        "hit_at_1_conf": True,
        "hit_at_1_maj": True,
        "unique_extracted": k,
    }
    if with_genrm:
        row["genrm_logits"] = [0.5] * k
        row["hit_at_1_genrm"] = True
    return row


def _make_stage3a_cell(
    family: str,
    variant: str,
    seed: int,
    *,
    train_cap: int = 2000,
    epochs: int = 2,
    miss_mode: str | None = None,
    top1_ece: float = 0.025,
) -> Dict[str, Any]:
    if miss_mode is None:
        miss_mode = "constant_k_donor_replacement" if family == "sst2" else "distractor_replace"
    return {
        "family": family,
        "variant": variant,
        "seed": seed,
        "effective_train_cap": train_cap,
        "hyperparams": {"epochs": epochs, "batch_size": 32, "micro_bs": 32, "grad_accum": 1},
        "closed_set": {
            "accuracy": 0.80,
            "brier": 0.20,
            "top1_ece": top1_ece,
            "debiased_ece": max(0.0, top1_ece - 0.005),
            "n_eval": 100,
        },
        "open_set": {
            "miss_injection_mode": miss_mode,
            "miss_detection_auroc_full": 0.85,
            "miss_detection_auroc_null_only": 0.80,
            "by_alpha": {
                "alpha_0.10": {
                    "os_crc_1d_full": {"marginal_selective_risk": 0.08, "answer_rate": 0.70},
                    "os_crc_1d_null_only": {"marginal_selective_risk": 0.09, "answer_rate": 0.65},
                    "baseline_1d_maxprob": {"marginal_selective_risk": 0.07, "answer_rate": 0.50},
                    "legacy_closed_split_cp": {"marginal_selective_risk": 0.22, "answer_rate": 0.90},
                    "os_ltt_1d_bonf5": {"conditional_selective_risk": 0.04, "answer_rate": 0.50, "n_answered": 50},
                    "os_ltt_2d_bonf25": {"conditional_selective_risk": 0.04, "answer_rate": 0.45, "n_answered": 45},
                }
            },
        },
    }


# ------------------------------------------------------------------ 1. Zero [PENDING_LIVE_RUN]
def test_zero_pending_markers_strict_and_allow_override(tmp_path: Path) -> None:
    (tmp_path / "paper").mkdir(parents=True)
    (tmp_path / "docs").mkdir(parents=True)
    (tmp_path / "paper/candid_phase2.md").write_text("Clean manuscript [PENDING_LIVE_RUN: stage3c].\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("Clean README.\n", encoding="utf-8")
    (tmp_path / "docs/novelty-claim.md").write_text("Clean novelty claim.\n", encoding="utf-8")
    (tmp_path / "journal.md").write_text("Clean journal.\n", encoding="utf-8")

    strict_receipt = vpn.AuditReceipt(allow_pending=False)
    vpn.verify_zero_pending_markers(strict_receipt, repo_root=tmp_path, allow_pending=False)
    assert "paper/candid_phase2.md_zero_pending_live_run" in _failed_names(strict_receipt)
    assert "all_docs_zero_pending_live_run" in _failed_names(strict_receipt)

    allow_receipt = vpn.AuditReceipt(allow_pending=True)
    vpn.verify_zero_pending_markers(allow_receipt, repo_root=tmp_path, allow_pending=True)
    assert _failed_names(allow_receipt) == []

    # Remove marker -> strict mode passes
    (tmp_path / "paper/candid_phase2.md").write_text("Final manuscript with zero pending tags.\n", encoding="utf-8")
    clean_receipt = vpn.AuditReceipt(allow_pending=False)
    vpn.verify_zero_pending_markers(clean_receipt, repo_root=tmp_path, allow_pending=False)
    assert _failed_names(clean_receipt) == []


# ------------------------------------------------------------------ 2. Rollout JSONL K=8 Cardinality
def test_rollout_jsonl_cardinality_rejects_k16_and_passes_k8(tmp_path: Path) -> None:
    s1 = tmp_path / "results/phase2/stage1"
    s2 = tmp_path / "results/phase2/stage2"
    s2g = tmp_path / "results/phase2/stage2_genrm"
    s1.mkdir(parents=True)
    s2.mkdir(parents=True)
    s2g.mkdir(parents=True)

    # Non-rollout train log (no raw_candidates) must be cleanly skipped
    (s2 / "train_log_reward_masked_dqo_s0.jsonl").write_text(
        json.dumps({"step": 0, "R@8": 0.125, "entropy": 0.9}) + "\n", encoding="utf-8"
    )
    # Valid K=8 Dream rollout
    (s1 / "dream_base_cruxeval_eval_T8_d5p4_s0.jsonl").write_text(
        "\n".join(json.dumps(_make_rollout_row(8)) for _ in range(3)) + "\n", encoding="utf-8"
    )
    # Invalid K=16 Dream rollout (early-EOS D5P4 skip bug)
    bad_dream = s1 / "dream_base_humaneval_eval_T8_d5p4_s0.jsonl"
    bad_dream.write_text(
        "\n".join(json.dumps(_make_rollout_row(16)) for _ in range(4)) + "\n", encoding="utf-8"
    )
    # Invalid K=16 GenRM scored JSONL
    bad_genrm = s2g / "genrm_scored_dream_base_humaneval_eval_T8_d5p4_s0.jsonl"
    bad_genrm.write_text(
        "\n".join(json.dumps(_make_rollout_row(16, with_genrm=True)) for _ in range(2)) + "\n", encoding="utf-8"
    )

    rec_fail = vpn.AuditReceipt()
    vpn.verify_rollout_jsonl_cardinality(rec_fail, repo_root=tmp_path, expected_k=8)
    failed = _failed_names(rec_fail)
    assert "k8_cardinality_results/phase2/stage1/dream_base_humaneval_eval_T8_d5p4_s0.jsonl" in failed
    assert "k8_cardinality_results/phase2/stage2_genrm/genrm_scored_dream_base_humaneval_eval_T8_d5p4_s0.jsonl" in failed
    assert "all_rollout_jsonls_exact_k8" in failed
    assert "k8_cardinality_results/phase2/stage1/dream_base_cruxeval_eval_T8_d5p4_s0.jsonl" not in failed

    # Mismatched correct_flags length on a K=8 raw_candidates row must also fail
    bad_dream.write_text(json.dumps(_make_rollout_row(8, flags_k=7)) + "\n", encoding="utf-8")
    bad_genrm.write_text(json.dumps(_make_rollout_row(8, with_genrm=True)) + "\n", encoding="utf-8")
    rec_mismatch = vpn.AuditReceipt()
    vpn.verify_rollout_jsonl_cardinality(rec_mismatch, repo_root=tmp_path, expected_k=8)
    assert "k8_cardinality_results/phase2/stage1/dream_base_humaneval_eval_T8_d5p4_s0.jsonl" in _failed_names(rec_mismatch)

    # Fix all rows to exact K=8 -> passes cleanly
    bad_dream.write_text("\n".join(json.dumps(_make_rollout_row(8)) for _ in range(4)) + "\n", encoding="utf-8")
    rec_pass = vpn.AuditReceipt()
    vpn.verify_rollout_jsonl_cardinality(rec_pass, repo_root=tmp_path, expected_k=8)
    assert _failed_names(rec_pass) == []


# ------------------------------------------------------------------ 3. Stage 3a Integrity, Confounds & Constant-K
def test_stage3a_integrity_catches_confound_sst2_drop_and_incomplete_cells(tmp_path: Path) -> None:
    s3dir = tmp_path / "results/phase2/stage3/stage3a_firewall"
    s3dir.mkdir(parents=True)

    # Populate all 36 cells cleanly first, then inject targeted defects
    for fam in vpn.ALL_FAMILIES:
        for var in ("candid_firewall", "wo_stop_grad"):
            for seed in (0, 1, 2):
                cell = _make_stage3a_cell(fam, var, seed)
                (s3dir / f"stage3a_{fam}_{var}_s{seed}.json").write_text(json.dumps(cell), encoding="utf-8")

    clean_report = {
        "stage_status": {"stage3a_firewall": "COMPLETE"},
        "stage3a_firewall": {"complete": True, "n_cells": 36, "paired_variant_confounds": []},
    }
    rec_clean = vpn.AuditReceipt()
    vpn.verify_stage3a_integrity(rec_clean, repo_root=tmp_path, allow_pending=False, report=clean_report)
    assert _failed_names(rec_clean) == []

    # Defect A: gsm8k_s0 effective_train_cap mismatch (1200 vs 2000)
    bad_gsm = _make_stage3a_cell("gsm8k", "candid_firewall", 0, train_cap=1200)
    (s3dir / "stage3a_gsm8k_candid_firewall_s0.json").write_text(json.dumps(bad_gsm), encoding="utf-8")
    rec_cap = vpn.AuditReceipt()
    vpn.verify_stage3a_integrity(rec_cap, repo_root=tmp_path, allow_pending=False, report=clean_report)
    assert "stage3a_paired_variant_cap_and_epochs_parity" in _failed_names(rec_cap)

    # Restore gsm8k cap; Defect B: sst2 uses cardinality_balanced_drop instead of constant_k_donor_replacement
    (s3dir / "stage3a_gsm8k_candid_firewall_s0.json").write_text(
        json.dumps(_make_stage3a_cell("gsm8k", "candid_firewall", 0, train_cap=2000)), encoding="utf-8"
    )
    bad_sst = _make_stage3a_cell("sst2", "candid_firewall", 0, miss_mode="cardinality_balanced_drop")
    (s3dir / "stage3a_sst2_candid_firewall_s0.json").write_text(json.dumps(bad_sst), encoding="utf-8")
    rec_sst = vpn.AuditReceipt()
    vpn.verify_stage3a_integrity(rec_sst, repo_root=tmp_path, allow_pending=False, report=clean_report)
    assert "stage3a_sst2_constant_k_donor_replacement" in _failed_names(rec_sst)

    # Restore sst2; Defect C: remove 1 cell (< 36) -> fails strict, passes with allow_pending
    (s3dir / "stage3a_sst2_candid_firewall_s0.json").write_text(
        json.dumps(_make_stage3a_cell("sst2", "candid_firewall", 0, miss_mode="constant_k_donor_replacement")),
        encoding="utf-8",
    )
    (s3dir / "stage3a_humaneval_wo_stop_grad_s2.json").unlink()

    partial_report = {
        "stage_status": {"stage3a_firewall": "PARTIAL"},
        "stage3a_firewall": {"complete": False, "n_cells": 35, "paired_variant_confounds": []},
    }
    rec_inc = vpn.AuditReceipt(allow_pending=False)
    vpn.verify_stage3a_integrity(rec_inc, repo_root=tmp_path, allow_pending=False, report=partial_report)
    assert "stage3a_36_cells_complete" in _failed_names(rec_inc)

    rec_allow = vpn.AuditReceipt(allow_pending=True)
    vpn.verify_stage3a_integrity(rec_allow, repo_root=tmp_path, allow_pending=True, report=partial_report)
    assert _failed_names(rec_allow) == []


# ------------------------------------------------------------------ 4. docs/novelty-claim.md Contradiction Gate
def test_novelty_claim_contradiction_gate(tmp_path: Path) -> None:
    (tmp_path / "docs").mkdir(parents=True)
    killed_report = {
        "hypotheses": {
            "H1": {"status": "KILLED"},
            "H2": {"status": "KILLED"},
            "H3": {"status": "PARTIAL"},
            "H4_firewall_open_set": {"status": "KILLED"},
        }
    }

    # Contradictory novelty-claim.md (all 3 falsified claims + missing KILLED references)
    (tmp_path / "docs/novelty-claim.md").write_text(
        "## Phase 2 Sharpened Novelty Claims\n\n"
        "1. CANDID-Firewall resolves Phase 1's Recall-vs-Alignment Paradox without degrading Top-1 accuracy.\n"
        "2. Dream-7B achieved >= 2x end-to-end speedup over Qwen2.5-7B.\n"
        "3. OS-CRC-1D guarantees marginal_selective_risk <= alpha across all 6 families and Firewall passed HellaSwag shift.\n",
        encoding="utf-8",
    )
    rec_bad = vpn.AuditReceipt()
    vpn.verify_novelty_claim_consistency(rec_bad, repo_root=tmp_path, report=killed_report)
    failed = set(_failed_names(rec_bad))
    assert "novelty_claim_no_h1_contradiction" in failed
    assert "novelty_claim_no_h2_contradiction" in failed
    assert "novelty_claim_no_h4_firewall_contradiction" in failed
    assert "novelty_claim_references_phase2_adjudication" in failed

    # Honest adjudicated novelty-claim.md passes cleanly
    (tmp_path / "docs/novelty-claim.md").write_text(
        "## Phase 2 Adjudicated Claims (2026-12-06)\n\n"
        "1. H1 is KILLED: CANDID-Firewall did not resolve PhraseTable without degrading Top-1 accuracy (-8.33 pp vs K=1).\n"
        "2. H2 is KILLED: Dream-7B failed to achieve >= 2x speedup over Qwen2.5-7B (1.123x max at T=4) and trailed on R@8.\n"
        "3. H4_firewall_open_set is KILLED: OS-CRC-1D breached > 2 SE on non-exchangeable HellaSwag split shift while passing exchangeable splits.\n",
        encoding="utf-8",
    )
    rec_good = vpn.AuditReceipt()
    vpn.verify_novelty_claim_consistency(rec_good, repo_root=tmp_path, report=killed_report)
    assert _failed_names(rec_good) == []


# ------------------------------------------------------------------ 5. SVG Figure Label & Axis Parity Audit
def _write_test_svgs(
    fig_dir: Path,
    *,
    fig1_title: str,
    fig3_title: str,
    fig4_crux_ece: str,
    fig5a_gap_text: str,
    fig5b_prob_ticks: List[str],
) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    (fig_dir / "fig1_h1_paradox_resolution.svg").write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg"><g id="figure_1"><text>{fig1_title}</text></g></svg>',
        encoding="utf-8",
    )
    (fig_dir / "fig2_h2_latency_parity.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg"><g id="figure_1"><text>Fig 2</text></g></svg>',
        encoding="utf-8",
    )
    (fig_dir / "fig3_h4_open_set_calibration.svg").write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg"><g id="figure_1"><text>{fig3_title}</text></g></svg>',
        encoding="utf-8",
    )
    (fig_dir / "fig4_stage3a_firewall_ablation.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg"><g id="axes_1">'
        f'<g id="text_1"><text>{fig4_crux_ece}</text></g>'
        '<g id="text_2"><text>0.046</text></g>'
        '</g></svg>',
        encoding="utf-8",
    )
    prob_ticks_xml = "".join(
        f'<g id="ytick_{i}"><text>{t}</text></g>' for i, t in enumerate(fig5b_prob_ticks, 1)
    )
    gap_lines_xml = "".join(f"<text>{ln}</text>" for ln in fig5a_gap_text.splitlines())
    (fig_dir / "fig5_h2_h3_rollouts_and_dqo.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg">'
        f'<g id="axes_1"><g id="text_36">{gap_lines_xml}</g></g>'
        '<g id="axes_2">'
        f'<g id="matplotlib.axis_4">{prob_ticks_xml}<text>Rolling-10 Metric (R@8, pass@1)</text></g>'
        '<g id="matplotlib.axis_5"><g id="ytick_15"><text>0.0</text></g><g id="ytick_16"><text>2.5</text></g>'
        '<text>Updated-Step Token Entropy (nats)</text></g>'
        '</g></svg>',
        encoding="utf-8",
    )


def test_svg_figure_audit_catches_title_ece_gap_and_yaxis_defects(tmp_path: Path) -> None:
    s3dir = tmp_path / "results/phase2/stage3/stage3a_firewall"
    s3dir.mkdir(parents=True)
    # Two CRUXEval seeds whose unrounded mean is 0.021514 -> formats as 0.022 (not double-rounded 0.021!)
    (s3dir / "stage3a_cruxeval_candid_firewall_s0.json").write_text(
        json.dumps(_make_stage3a_cell("cruxeval", "candid_firewall", 0, top1_ece=0.020700)), encoding="utf-8"
    )
    (s3dir / "stage3a_cruxeval_candid_firewall_s1.json").write_text(
        json.dumps(_make_stage3a_cell("cruxeval", "candid_firewall", 1, top1_ece=0.022328)), encoding="utf-8"
    )
    (s3dir / "stage3a_cruxeval_wo_stop_grad_s0.json").write_text(
        json.dumps(_make_stage3a_cell("cruxeval", "wo_stop_grad", 0, top1_ece=0.046200)), encoding="utf-8"
    )

    # Dream T=8 HumanEval (0.20) vs Qwen 3s mean (0.80) -> -60.00pp; Qwen s0 (0.85) -> -65.00pp
    s1 = tmp_path / "results/phase2/stage1"
    s1v = tmp_path / "results/phase2/stage1_vllm"
    s1.mkdir(parents=True)
    s1v.mkdir(parents=True)
    dream_rows = [_make_rollout_row(8) for _ in range(10)]
    for i in range(2, 10):
        dream_rows[i]["hit_at_8"] = False
    (s1 / "dream_base_humaneval_eval_T8_d5p4_s0.jsonl").write_text(
        "\n".join(json.dumps(r) for r in dream_rows) + "\n", encoding="utf-8"
    )
    (s1v / "qwen25_vllm_eval_summary.json").write_text(
        json.dumps(
            {
                "rollouts": {
                    "humaneval_s0": {"family": "humaneval", "seed": 0, "R@8": 0.85},
                    "humaneval_s1": {"family": "humaneval", "seed": 1, "R@8": 0.775},
                    "humaneval_s2": {"family": "humaneval", "seed": 2, "R@8": 0.775},
                }
            }
        ),
        encoding="utf-8",
    )

    report = {
        "hypotheses": {
            "H1": {"status": "KILLED"},
            "H4": {"status": "KILLED"},
            "H4_firewall_open_set": {"status": "KILLED"},
        },
        "calibration_by_family": {"sst2": {"source": "stage3a_firewall"}},
    }

    fig_dir = tmp_path / "paper/figures"
    # Failing SVGs: missing KILLED on fig1/fig3, double-rounded 0.021 on fig4, unqualified/mismatched gap on fig5A, 1.2 tick on fig5B
    _write_test_svgs(
        fig_dir,
        fig1_title="CANDID Phase 2 (H1): Paradox Resolution",
        fig3_title="CANDID Phase 2 (H4): Dual-Certified Calibration",
        fig4_crux_ece="0.021",
        fig5a_gap_text="H2 gap: \u221260.0pp\nAR Bo8",
        fig5b_prob_ticks=["0.0", "0.5", "1.0", "1.2"],
    )
    rec_bad = vpn.AuditReceipt()
    vpn.verify_svg_figures(rec_bad, repo_root=tmp_path, fig_dir=fig_dir, report=report)
    failed = set(_failed_names(rec_bad))
    assert "fig1_title_qualifies_h1_killed" in failed
    assert "fig3_title_qualifies_h4_killed" in failed
    assert "fig4_panel_a1_unrounded_ece_parity" in failed
    assert "fig5_panel_a_vs_ar_bo8_qualifier" in failed
    assert "fig5_panel_a_h2_gap_matches_json" in failed
    assert "fig5_panel_b_prob_yaxis_le_1" in failed

    # Passing SVGs: KILLED titles, exact unrounded 0.022, qualified -60.00pp vs. 3s AR Bo8, prob ticks <= 1.0 (while entropy right axis has 2.5!)
    _write_test_svgs(
        fig_dir,
        fig1_title="CANDID Phase 2 (H1 = KILLED): Paradox Resolution",
        fig3_title="CANDID Phase 2 (H4 Firewall = KILLED on HellaSwag Shift): Open-Set Calibration",
        fig4_crux_ece="0.022",
        fig5a_gap_text="H2 gap: \u221260.00pp\nvs. 3s AR Bo8",
        fig5b_prob_ticks=["0.0", "0.2", "0.4", "0.6", "0.8", "1.0"],
    )
    rec_good = vpn.AuditReceipt()
    vpn.verify_svg_figures(rec_good, repo_root=tmp_path, fig_dir=fig_dir, report=report)
    assert _failed_names(rec_good) == []


def test_extract_svg_text_nodes_supports_path_mode_comments(tmp_path: Path) -> None:
    svg_p = tmp_path / "path_mode.svg"
    svg_p.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg">'
        '<!-- Created with matplotlib -->'
        '<!-- CANDID Phase 2 (H1 = KILLED) -->'
        '<!-- 1.2 -->'
        '<path d="M 0 0 L 1 1"/>'
        '</svg>',
        encoding="utf-8",
    )
    parsed = vpn.extract_svg_text_nodes(svg_p)
    assert "CANDID Phase 2 (H1 = KILLED)" in parsed["all_texts"]
    assert "1.2" in parsed["all_texts"]


# ------------------------------------------------------------------ 6. CITATION.cff ORCID, AI Disclosure & Privacy
def _write_valid_citation_and_docs(root: Path) -> None:
    (root / "paper").mkdir(parents=True, exist_ok=True)
    (root / "docs").mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text('[project]\nname = "candid"\nversion = "0.1.0"\n', encoding="utf-8")
    (root / "CITATION.cff").write_text(
        'cff-version: 1.2.0\n'
        'authors:\n'
        '  - family-names: "Mabansag"\n'
        '    given-names: "Vj Formaran"\n'
        '    alias: "M1Vj"\n'
        '    orcid: "https://orcid.org/0009-0003-3716-3129"\n'
        '    affiliation: "Visayas State University, Department of Computer Science and Technology"\n'
        'repository-code: "https://github.com/M1Vj/candid"\n'
        'version: "0.1.0"\n'
        'date-released: "2026-12-07"\n',
        encoding="utf-8",
    )
    (root / "paper/candid_phase2.md").write_text(
        "# Manuscript\n\n## AI Involvement & Transparency Disclosure\n\nDisclosed.\n",
        encoding="utf-8",
    )
    (root / "README.md").write_text(
        "# CANDID\n\n## AI Involvement & Transparency Disclosure\n\nDisclosed.\n",
        encoding="utf-8",
    )


def test_citation_orcid_and_ai_disclosure_enforcement(tmp_path: Path) -> None:
    _write_valid_citation_and_docs(tmp_path)
    rec_ok = vpn.AuditReceipt()
    vpn.verify_citation_and_disclosure(rec_ok, repo_root=tmp_path)
    assert _failed_names(rec_ok) == []

    # Drop affiliation & stale date + drop AI disclosure in README -> all must fail
    (tmp_path / "CITATION.cff").write_text(
        'cff-version: 1.2.0\n'
        'authors:\n'
        '  - family-names: "Mabansag"\n'
        '    given-names: "Vj Formaran"\n'
        '    alias: "M1Vj"\n'
        '    orcid: "https://orcid.org/0009-0003-3716-3129"\n'
        'repository-code: "https://github.com/M1Vj/candid"\n'
        'version: "0.1.0"\n'
        'date-released: "2026-12-05"\n',
        encoding="utf-8",
    )
    (tmp_path / "README.md").write_text("# CANDID\n\nNo disclosure heading here.\n", encoding="utf-8")

    rec_bad = vpn.AuditReceipt()
    vpn.verify_citation_and_disclosure(rec_bad, repo_root=tmp_path)
    failed = set(_failed_names(rec_bad))
    assert "citation_cff_affiliation" in failed
    assert "citation_cff_date_released" in failed
    assert "README.md_ai_involvement_disclosure_present" in failed


def test_privacy_hygiene_allowlists_canonical_urls_and_rejects_leaks(tmp_path: Path) -> None:
    _write_valid_citation_and_docs(tmp_path)
    fig_dir = tmp_path / "paper/figures"
    fig_dir.mkdir(parents=True)
    for fn in (
        "fig1_h1_paradox_resolution.png",
        "fig2_h2_latency_parity.png",
        "fig3_h4_open_set_calibration.png",
        "fig4_stage3a_firewall_ablation.png",
        "fig5_h2_h3_rollouts_and_dqo.png",
    ):
        (fig_dir / fn).write_bytes(b"\x89PNG\r\n")

    rec_ok = vpn.AuditReceipt()
    vpn.verify_pii_and_hygiene(rec_ok, repo_root=tmp_path)
    assert _failed_names(rec_ok) == []

    # Inject forbidden local path and harness token via concatenation so this test file stays clean
    bad_local = "/" + "Us" + "ers/alice/secret"
    bad_harness = "." + "co" + "dex/task-context/colab_" + "lease.py"
    (tmp_path / "journal.md").write_text(f"Leaked {bad_local} and {bad_harness}\n", encoding="utf-8")

    rec_bad = vpn.AuditReceipt()
    vpn.verify_pii_and_hygiene(rec_bad, repo_root=tmp_path)
    failed = set(_failed_names(rec_bad))
    assert "journal.md_local_user_path" in failed
    assert "journal.md_harness_token" in failed


# ------------------------------------------------------------------ 7. Schema Compatibility & Table 8 Stage 3b/3c
def test_schema_helpers_and_stage3bc_table8(tmp_path: Path) -> None:
    # Dual OS-LTT-1D key compatibility (bonf5 preferred, fst5 fallback)
    assert vpn.get_ltt1d_entry({"os_ltt_1d_bonf5": {"conditional_selective_risk": 0.03}})["conditional_selective_risk"] == 0.03
    assert vpn.get_ltt1d_entry({"os_ltt_1d_fst5": {"conditional_selective_risk": 0.05}})["conditional_selective_risk"] == 0.05

    # Dual DQO entropy key compatibility
    assert vpn.get_dqo_entropy({"mean_entropy_updated_steps": 0.91, "mean_entropy_last20": 0.50}) == 0.91
    assert vpn.get_dqo_entropy({"mean_entropy_last20_steps": 0.88}) == 0.88
    assert vpn.get_dqo_entropy({"mean_entropy_last20": 0.9108}) == 0.9108

    # Exact m=4 Holm-Bonferroni
    adj = vpn.compute_holm_bonferroni({"H1": 0.0001, "H2": 1.0, "H3": 0.0746, "H4": 4.7565e-13})
    assert adj["H4"] == pytest.approx(4 * 4.7565e-13, rel=1e-6)
    assert adj["H1"] == pytest.approx(3 * 0.0001, rel=1e-6)
    assert adj["H3"] == pytest.approx(2 * 0.0746, rel=1e-6)
    assert adj["H2"] == pytest.approx(1.0, abs=1e-9)

    # Table 8 + Stage 3b generative calibration + Stage 3c DeBERTa NLI verification
    s1v = tmp_path / "results/phase2/stage1_vllm"
    s1v.mkdir(parents=True)
    (s1v / "qwen25_vllm_eval_summary.json").write_text(
        json.dumps(
            {
                "rollouts": {
                    "arc_challenge_s0": {"family": "arc_challenge", "seed": 0, "R@8": 0.0420, "top1_maj": 0.0300, "top1_conf": 0.0290},
                    "gsm8k_s0": {"family": "gsm8k", "seed": 0, "R@8": 0.8950, "top1_maj": 0.8035, "top1_conf": 0.7590},
                }
            }
        ),
        encoding="utf-8",
    )
    paper_md = (
        "**Table 8: Stage 3b/3c Matrix**\n\n"
        "| Family | Qwen2.5-7B | Dream | GenRM & OS-CRC | DeBERTa NLI |\n"
        "|---|---|---|---|---|\n"
        "| `arc_challenge` (`1164`) | `0.0420` / `0.0300` / `0.0290` | KILLED | OS-CRC `0.0812` / `0.6400`; OS-LTT `0.0450` | `0.7125` (100-item audit) |\n"
        "| `gsm8k` (`1311`) | `0.8950` / `0.8035` / `0.7590` | KILLED | OS-CRC `0.0740` / `0.7820` | N/A |\n"
    )
    report = {
        "stage3_nli": {
            "qwen25_vllm_arc_challenge_eval_s0.jsonl": {"family": "arc_challenge", "R@8_sem": 0.7125, "n": 1164}
        },
        "stage3_nli_audits": {"arc_challenge": {"family": "arc_challenge", "n_items": 100}},
        "calibration_by_family": {
            "arc_challenge": {
                "source": "stage3b_generative",
                "os_crc_1d_alpha_0.10": {"marginal_selective_risk": 0.0812, "answer_rate": 0.6400},
                "os_ltt_1d_bonf5_alpha_0.10": {"conditional_selective_risk": 0.0450, "answer_rate": 0.4000, "n_answered": 40},
            },
            "gsm8k": {
                "source": "stage3b_generative",
                "os_crc_1d_alpha_0.10": {"marginal_selective_risk": 0.0740, "answer_rate": 0.7820},
                "os_ltt_1d_bonf5_alpha_0.10": {"conditional_selective_risk": None, "answer_rate": 0.0, "n_answered": 0, "vacuous": True},
            },
        },
    }
    rec = vpn.AuditReceipt()
    tables = vpn.parse_markdown_tables(paper_md)
    vpn.verify_stage3bc_and_table8(rec, paper_md, tables, repo_root=tmp_path, report=report)
    assert _failed_names(rec) == []


def test_github_chromium_mathjax_p0_rules(tmp_path: Path) -> None:
    _write_valid_citation_and_docs(tmp_path)
    (tmp_path / "paper/figures").mkdir(parents=True, exist_ok=True)
    for fn in [
        "fig1_h1_paradox_resolution.png",
        "fig2_h2_latency_parity.png",
        "fig3_h4_open_set_calibration.png",
        "fig4_stage3a_firewall_ablation.png",
        "fig5_h2_h3_rollouts_and_dqo.png",
    ]:
        (tmp_path / "paper/figures" / fn).write_bytes(b"PNG")
    (tmp_path / "PREREGISTRATION.md").write_text("# Prereg\n", encoding="utf-8")
    (tmp_path / "REPRODUCE.md").write_text("# Repro\n", encoding="utf-8")

    # Violating paper: $$ block + \operatorname + >600 inline math spans
    many_math = " ".join(f"$x_{{{i}}}$" for i in range(605))
    (tmp_path / "paper/candid_phase2.md").write_text(
        "# Manuscript\n\n$$\n\\operatorname{KL}(p \\| q)\n$$\n\n" + many_math + "\n\n"
        "## AI Involvement & Transparency Disclosure\n\nDisclosed.\n",
        encoding="utf-8",
    )
    rec_bad = vpn.AuditReceipt()
    vpn.verify_pii_and_hygiene(rec_bad, repo_root=tmp_path)
    failed = set(_failed_names(rec_bad))
    assert "paper/candid_phase2.md_zero_dollar_display_math" in failed
    assert "paper/candid_phase2.md_zero_operatorname_macro" in failed
    assert "paper/candid_phase2.md_math_renderer_budget_le_600" in failed

    # Clean paper: fenced ```math + \mathrm + <= 600 spans
    (tmp_path / "paper/candid_phase2.md").write_text(
        "# Manuscript\n\n```math\n\\mathrm{KL}(p \\| q) = 0\n```\n\nFormula $\\alpha = 0.10$.\n\n"
        "## AI Involvement & Transparency Disclosure\n\nDisclosed.\n",
        encoding="utf-8",
    )
    rec_good = vpn.AuditReceipt()
    vpn.verify_pii_and_hygiene(rec_good, repo_root=tmp_path)
    assert _failed_names(rec_good) == []


# ------------------------------------------------------------------ 8. Calibration, Provenance & Schema Guards
def test_calibration_and_provenance_guards_catch_defects(tmp_path: Path) -> None:
    (tmp_path / "paper").mkdir(parents=True)
    (tmp_path / "docs").mkdir(parents=True)
    (tmp_path / "results/phase2/stage1").mkdir(parents=True)
    (tmp_path / "results/phase2/stage2_genrm_eval").mkdir(parents=True)
    (tmp_path / "results/phase2/stage3/stage3a_firewall").mkdir(parents=True)
    (tmp_path / "results/phase2/tables").mkdir(parents=True)

    # Inject all calibration, SKU-match, table, EBS, and GPU provenance defects
    bad_paper = "GenRM A100 BF16 overhead 3.98% passes. Effective batch size 36 for gsm8k, 32 for the other 5 families.\n"
    (tmp_path / "paper/candid_phase2.md").write_text(bad_paper, encoding="utf-8")
    (tmp_path / "README.md").write_text("Clean.\n", encoding="utf-8")
    (tmp_path / "docs/novelty-claim.md").write_text("Clean.\n", encoding="utf-8")
    (tmp_path / "journal.md").write_text("Clean.\n", encoding="utf-8")
    (tmp_path / "results/phase2/stage2_genrm_eval/stage2_oof_genrm_eval_s0_summary.json").write_text(
        json.dumps(
            {
                "genrm_eval_sku": "NVIDIA A100-SXM4-40GB (BF16)",
                "passes_15pct_overhead_gate_a100_bf16": True,
                "genrm_overhead_pct_vs_dream_t8_a100": 3.98,
                "eval_scores": {
                    "dream_base_humaneval_eval_T8_d5p4_s0.jsonl": {
                        "ref_gen_sku": "NVIDIA RTX PRO 6000 G4 (BF16)",
                        "sku_matched_for_overhead": True,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "results/phase2/stage3/calibration_gsm8k.json").write_text(
        json.dumps(
            {
                "family": "gsm8k",
                "has_genrm_logits": False,
                "prob_aggregation_mode": "raw_slot_unaggregated",
                "baseline_1d_mode": "asymmetric_raw_softmax",
                "r_geo_alignment_mode": "unsorted_raw_slot",
                "calibration_metrics": {
                    "baseline_maxprob_correct_corr": -0.25,
                    "fused_score_correct_corr": -0.10,
                    "top1_brier": 0.62,
                    "top1_ece": 0.68,
                    "max_baseline_score_eval": 1.0000000000000002,
                },
                "by_alpha": {
                    "alpha_0.10": {
                        "os_crc_1d_full": {"top1_accuracy": 0.80},
                        "baseline_1d_maxprob": {"lambda_hat": 1.0, "answer_rate": 0.005},
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "results/phase2/tables/stage2_h3_dqo_genrm.md").write_text(
        "| component | variant |\n| --- | --- |\n| dqo_heldout_eval | null | family=unknown |\n",
        encoding="utf-8",
    )
    (tmp_path / "results/phase2/tables/stage3a_open_set_calibration.md").write_text(
        "| family | n_eval_pooled |\n| --- | --- |\n| sst2 | 864 |\n",
        encoding="utf-8",
    )
    (tmp_path / "results/phase2/tables/stage3_h4_calibration.md").write_text(
        "| family | os_ltt1d_cond_risk_0.10 | os_ltt1d_vacuous |\n| --- | --- | --- |\n| arc | 0.0000 | true |\n",
        encoding="utf-8",
    )
    (tmp_path / "results/phase2/stage3/stage3a_firewall/stage3a_arc_challenge_candid_firewall_s2.json").write_text(
        json.dumps({"family": "arc_challenge", "variant": "candid_firewall", "seed": 2, "hyperparams": {"micro_bs": 3, "grad_accum": 11}}),
        encoding="utf-8",
    )
    (tmp_path / "results/phase2/stage3/stage3a_firewall/stage3a_arc_challenge_wo_stop_grad_s2.json").write_text(
        json.dumps({"family": "arc_challenge", "variant": "wo_stop_grad", "seed": 2, "hyperparams": {"micro_bs": 3, "grad_accum": 11}}),
        encoding="utf-8",
    )
    (tmp_path / "results/phase2/stage1/manifest.json").write_text(
        json.dumps({"stage": "stage1", "hardware": {"cuda_available": False, "gpu_name": "cpu"}}),
        encoding="utf-8",
    )

    rec_bad = vpn.AuditReceipt()
    vpn.verify_calibration_and_provenance_guards(rec_bad, bad_paper, "Clean.\n", repo_root=tmp_path)
    failed = set(_failed_names(rec_bad))
    assert "no_cross_sku_genrm_overhead_in_docs" in failed
    assert "no_cross_sku_genrm_overhead_in_summaries" in failed
    assert "genrm_sku_matched_flag_strict_sku_equality" in failed
    assert "stage3b_no_consensus_inversion_or_brier_collapse" in failed
    assert "stage3b_strict_unit_interval_no_lam1_overflow" in failed
    assert "stage3b_r_geo_permutation_invariance" in failed
    assert "stage3b_symmetric_1d_baseline_unanimous_parity" in failed
    assert "generated_tables_schema_integrity" in failed
    assert "stage3a_effective_batch_size_prose_parity" in failed
    assert "gpu_stage_manifests_non_cpu_provenance" in failed

    # Fix all defects -> all 10 guards pass cleanly
    good_paper = "Cross-SKU same-precision (A100 BF16 vs. G4 BF16) reference 15.06%. Effective batch size: gsm8k 36; arc_challenge 36 (s0/s1) and 33 (s2); other 4 families 32.\n"
    (tmp_path / "paper/candid_phase2.md").write_text(good_paper, encoding="utf-8")
    (tmp_path / "results/phase2/stage2_genrm_eval/stage2_oof_genrm_eval_s0_summary.json").write_text(
        json.dumps(
            {
                "genrm_eval_sku": "NVIDIA A100-SXM4-40GB (BF16)",
                "passes_15pct_overhead_gate_a100_bf16": False,
                "genrm_overhead_pct_vs_dream_t8_a100": None,
                "eval_scores": {
                    "dream_base_humaneval_eval_T8_d5p4_s0.jsonl": {
                        "ref_gen_sku": "NVIDIA RTX PRO 6000 G4 (BF16)",
                        "sku_matched_for_overhead": False,
                        "precision_class_matched_for_overhead": True,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "results/phase2/stage3/calibration_gsm8k.json").write_text(
        json.dumps(
            {
                "family": "gsm8k",
                "has_genrm_logits": False,
                "prob_aggregation_mode": "normalized_equivalence_class_sum",
                "baseline_1d_mode": "symmetric_freq_exp_mean_log_conf",
                "r_geo_alignment_mode": "equivalence_class_aligned",
                "calibration_metrics": {
                    "baseline_maxprob_correct_corr": 0.7247,
                    "fused_score_correct_corr": 0.7347,
                    "top1_brier": 0.1476,
                    "top1_ece": 0.0099,
                    "max_baseline_score_eval": 0.9917,
                },
                "by_alpha": {
                    "alpha_0.10": {
                        "os_crc_1d_full": {"top1_accuracy": 0.7994},
                        "baseline_1d_maxprob": {"lambda_hat": 0.33809, "answer_rate": 0.8909},
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "results/phase2/tables/stage2_h3_dqo_genrm.md").write_text(
        "| component | variant | n_or_steps |\n| --- | --- | --- |\n| dqo_heldout_eval | reward_masked_dqo | 168 |\n",
        encoding="utf-8",
    )
    (tmp_path / "results/phase2/tables/stage3a_open_set_calibration.md").write_text(
        "| family | n_eval |\n| --- | --- |\n| sst2 | 864 |\n",
        encoding="utf-8",
    )
    (tmp_path / "results/phase2/tables/stage3_h4_calibration.md").write_text(
        "| family | os_crc_cond_risk_0.10 | os_ltt1d_cond_risk_0.10 | os_ltt1d_vacuous |\n| --- | --- | --- | --- |\n| arc | 0.6000 | null | true |\n",
        encoding="utf-8",
    )
    (tmp_path / "results/phase2/stage1/manifest.json").write_text(
        json.dumps({"stage": "stage1", "hardware": {"cuda_available": True, "gpu_name": "Tesla T4"}}),
        encoding="utf-8",
    )

    rec_good = vpn.AuditReceipt()
    vpn.verify_calibration_and_provenance_guards(rec_good, good_paper, "Clean.\n", repo_root=tmp_path)
    assert _failed_names(rec_good) == []
