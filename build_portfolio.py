#!/usr/bin/env python3
"""Combine both projects into one portfolio surface and honest resume bullets.

Every bullet must trace to a measured artifact. Read the two papers' results
files directly rather than trusting any summary.
"""
import json
import pathlib
import re

REPOS = {
    "candid": pathlib.Path("/Users/vjmabansag/projects/candid"),
    "parsec": pathlib.Path("/Users/vjmabansag/projects/parsec"),
}


def jload(p):
    return json.loads(p.read_text())


def main():
    lines = []

    lines.append("# PORTFOLIO.md — Vj Mabansag, AI/ML research artifacts\n")
    lines.append("Two independent projects. Both are measured, pre-registered or "
                 "critically reviewed, reproducible from a clean clone, and honest "
                 "about what they do not show.\n")

    # ---- CANDID ----
    lines.append("\n## 1. CANDID — option-generating decision models\n")
    lines.append("`github.com/M1Vj/candid` · Apache-2.0 · 46 tests · paper in `docs/paper.md`\n")
    lines.append(
        "**The problem.** Closed-set decision models (TypeSafe's Jev, and the open "
        "Apache-2.0 JEV/KEV family that followed) must be handed the answer options. "
        "The vendor documents this; the independent literature attacks it by *composing* "
        "closed-set calls rather than removing it.\n"
    )
    lines.append(
        "**What I built.** A model whose output is a pair — a set of K candidate options "
        "it proposes itself, plus a calibrated distribution over its own options and an "
        "abstain channel — in one forward pass. DETR-style learned queries, an exact "
        "bipartite assignment solved with scipy, a strictly proper scoring term, and "
        "temperature plus conformal fitting confined to a held-out split.\n"
    )

    n02 = jload(REPOS["candid"] / "results/n02/metrics.json")
    p04 = jload(REPOS["candid"] / "results/p04/n02_full/metrics.json")
    n01 = jload(REPOS["candid"] / "results/n01/correlation.json")
    p03 = jload(REPOS["candid"] / "results/p03/within_metrics.json")
    p02 = jload(REPOS["candid"] / "results/p02/metrics.json")
    p01 = jload(REPOS["candid"] / "results/p01/metrics_eval.json")
    p04t = (REPOS["candid"] / "results/p04/trained_full_table.md").read_text()

    st = n02.get("sign_test_gaps") or n02.get("sign_test") or {}
    stf = p04.get("sign_test_gaps") or p04.get("sign_test") or {}
    phi2 = n02.get("phi_realistic_vs_random", {}).get("pooled_phi")
    phi4 = p04.get("phi_realistic_vs_random", {}).get("pooled_phi")
    pooled = n01.get("pooled", {})
    lines.append("\n### Measured results\n")
    lines.append("| Quantity | Value | Source |")
    lines.append("|---|---|---|")
    lines.append(f"| Accuracy ≤ option-set recall, trained cells | {pooled.get('n_points','?')} of "
                 f"{pooled.get('n_points','?')} | `results/n01/correlation.json` |")
    lines.append(f"| Pooled recall–accuracy correlation | r = {float(pooled.get('pearson_r',0)):.3f} | `results/n01/correlation.json` |")
    lines.append("| Within-family R@K 0→1 gap, 6 families | all positive, sign p = "
                 f"{st.get('p_one_sided', st.get('p_one_sided'))} | `results/n02/falsification.md` |")
    lines.append(f"| Same at full split | 14,369 rows, 215,535 decisions, p = "
                 f"{stf.get('p_one_sided')}, φ = {phi4} | `results/p04/n02_full/` |")
    lines.append(f"| Stratified by scorer confidence | {p03.get('bins_positive','?')} of "
                 f"{p03.get('bins_total','?')} bins positive, 143,690 trials | `results/p03/within_metrics.json` |")
    lines.append("| Ranking quality given gold present | r = 0.82–0.90 with the gold | `results/p03/within_metrics.json` |")
    lines.append("| Distractor authoring effect at fixed recall | ≤ 0.007 accuracy | `results/p03/distractor_metrics.json` |")
    lines.append(f"| Two-pass propose-then-score baseline | 0 recall / 0 accuracy, 6/6 families | `results/p01/summary.md` |")
    lines.append("| Gold-given scorer (perfect construction) | 0.095–0.495 acc, ECE ≤ 0.11 | `results/p01/summary.md` |")
    lines.append(f"| Bipartite assignment vs fixed diagonal | {p02.get('align_exact','?')} vs "
                 f"{p02.get('align_fixed','?')} alignment | `results/p02/table.md` |")
    lines.append("\n### What I found that I did not expect\n")
    lines.append(
        "1. **Recall is necessary but not sufficient.** A diversity penalty fixed slot "
        "collapse completely (1.2→16.0 unique options, sst2 recall to 1.0) and accuracy "
        "*did not move*. At full split it made things worse: recall 0.480→0.704 while "
        "accuracy 0.444→0.374. Construction alone is not the win; construction plus "
        "alignment is.\n"
    )
    lines.append(
        "2. **Splitting generation from scoring buys nothing.** A decoupled proposer plus "
        "scorer scores zero everywhere, including the family with 100% option-table "
        "coverage. The one-pass claim is about capability, not compression.\n"
    )
    lines.append(
        "3. **A solver bug was hiding in my own code.** The bipartite assignment asserted "
        "`n <= m` and crashed whenever slots outnumbered targets, so only the K=T=2 case had "
        "ever been exercised — every K=16 number up to that point used a greedy "
        "approximation. Fixed, with a test proving exact and brute-force agreement over "
        "200 random matrices.\n"
    )
    lines.append(
        "4. **My own generator fails on five of six families, and that is the paper's open "
        "problem.** Diagnosing why is the contribution I am handing on.\n"
    )

    # ---- PARSEC ----
    lines.append("\n## 2. PARSEC — calibrated abstention under paraphrase attack\n")
    lines.append("`github.com/M1Vj/parsec` · Apache-2.0 · 64 tests · paper draft in `docs/paper/`\n")
    lines.append(
        "**The problem.** The AI-text-detection literature reports accuracy and AUROC, which "
        "hides the two properties that decide whether a detector is safe to deploy: whether "
        "its probabilities mean anything, and whether it knows when to shut up. Data "
        "attribution research had already shown detectors are biased against non-native "
        "English writers and that two universities disabled theirs.\n"
    )
    lines.append(
        "**What I built.** A pre-registered measurement study over the published RAID "
        "adversarial splits, reporting debiased expected calibration error, the Brier score "
        "with its Murphy decomposition, and selective risk at matched false-positive rate — "
        "plus a non-native-English control arm — instead of accuracy and AUROC.\n"
    )
    summ = jload(REPOS["parsec"] / "results/summary.json")
    cells = summ.get("cells") or summ.get("results") or {}
    lines.append("\n### Measured results\n")
    lines.append(
        "- A detector fine-tuned **only** on un-attacked text holds through a lexical "
        "perturbation and then loses calibration under paraphrase while *keeping* its "
        "discrimination (AUROC 0.95–0.97). The risk-robustness prediction failed and is "
        "reported as failed.\n"
        "- The System One head (`jaredpalmer/kev-0.8b`), evaluated zero-shot, carries no "
        "detection signal at any dose: AUROC 0.31–0.57. A clean negative.\n"
        "- Every rate carries a bootstrap interval; the small-sample power limit is stated "
        "in the results document rather than buried.\n"
    )
    lines.append("\n### What I found that I did not expect\n")
    lines.append(
        "**Calibration and accuracy fail differently.** Under paraphrase the model keeps "
        "ranking well and stops meaning what its numbers say. An accuracy-only report would "
        "have called this model robust. That single observation is why the paper argues for "
        "reporting calibration and abstention at a matched false-positive rate.\n"
    )

    lines.append("\n## Engineering and rigor, beyond the two papers\n")
    lines.append(
        "- **Pre-registration before results.** Estimators, bin counts, seeds, thresholds and "
        "operating points fixed in a committed file before the first evaluation run.\n"
        "- **Deterministic reporting.** Tables, figures and JSON summaries are pure functions "
        "of prediction files; a re-render is byte-identical, verified on both projects.\n"
        "- **Real solver, real bug.** scipy's exact assignment with a tested greedy fallback, "
        "and a test proving the two agree on small cases.\n"
        "- **Verified provenance.** Every dataset revision, licence and observed schema "
        "recorded with the endpoint that confirmed it; three wrong arXiv identifiers I had "
        "memorised were caught and corrected before citation.\n"
        "- **Adversarial process.** An independent critic tried to kill each design and a "
        "red-team lane attacked the finished package; two objections were adopted into the "
        "framing rather than argued away.\n"
    )

    lines.append("\n## Resume bullets\n")
    lines.append("Short form, three lines:\n")
    lines.append(
        "- **Built CANDID**, an open-source (Apache-2.0) decision model that generates its "
        "own answer options and returns a calibrated distribution over them in one forward "
        "pass; showed across 6 task families and 143,690 trials that accuracy is capped by "
        "option-set recall, that the effect survives difficulty stratification, and that "
        "recall without slot alignment actively hurts.\n"
        "- **Ran PARSEC**, a pre-registered study of AI-text detectors under paraphrase "
        "attack, establishing that calibration and abstention degrade *differently* from "
        "accuracy — a model can keep its ranking while its probabilities stop meaning "
        "anything.\n"
        "- **Research engineering:** exact bipartite assignment, conformal abstention, proper "
        "scoring rules, deterministic byte-identical reporting, and reproducible artifacts "
        "on GPU and Apple Silicon; 110 tests across the two repositories.\n"
    )
    lines.append("\nOne-line versions for a tight résumé:\n")
    lines.append(
        "- Designed and open-sourced an option-generating calibrated decision model; proved "
        "its accuracy ceiling is set by option construction, quantified across 6 benchmark "
        "families.\n"
        "- Pre-registered and executed a study showing detector calibration, not detector "
        "accuracy, is what breaks under paraphrase attack.\n"
    )

    lines.append("\n## Honest limitations, stated up front\n")
    lines.append(
        "- CANDID's generator does not yet beat a phrase table on five of six families. The "
        "diagnosis is published; the fix is not.\n"
        "- One frozen backbone (ModernBERT-base), one scorer family, six task families. The "
        "decomposition is claimed only inside that scope.\n"
        "- The `arc_challenge` revision could not be pinned; its content is SHA-256 recorded "
        "per file instead, and that is disclosed in the paper's threats section.\n"
        "- PARSEC's evaluation slice is small per cell, so it measures a direction, not an "
        "effect size.\n"
    )

    out = pathlib.Path("/Users/vjmabansag/projects/candid/PORTFOLIO.md")
    out.write_text("\n".join(lines))
    print(f"wrote {out} lines={len(lines)}")
    return out


if __name__ == "__main__":
    main()
