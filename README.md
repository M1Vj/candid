# CANDID: Option-Generating Decision Models

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Specification: Phase 2 v2.1](https://img.shields.io/badge/Phase_2_Spec-v2.1_Pre--Registered-brightgreen.svg)](PREREGISTRATION.md)
[![Artifact Status: Research](https://img.shields.io/badge/Status-Complete_Research_Artifact-informational.svg)](journal.md)

CANDID is an open-source and pre-registered research codebase. It includes decision models which autonomously generate candidate option sets, assign calibrated probabilities and certify selective abstention under open-set proposal misses. No Hugging Face model weights have been uploaded. No production model release is claimed.

- Phase 1 (Frozen, 2026-10-05): A two-factor option-construction decomposition is defined for 14,369 full-split rows and 143,690 intervention trials ([Phase 1 paper](docs/paper.md), [portfolio summary](PORTFOLIO.md), frozen `results/n01..n03` and `results/p01..p04`).
- Phase 2 v2.1 (Adjudicated, 2026-12-04 to 2026-12-07): Four architectural and statistical approaches are investigated for tackling Phase 1 issues. One-pass ($T=1$) and few-step ($`T \in \{4, 8, 16\}`$) inferences are separately analysed ([Phase 2 manuscript](paper/candid_phase2.md), [pre-registration](PREREGISTRATION.md), [prior-art register](docs/prior-art.md), [novelty claims](docs/novelty-claim.md), [citation metadata](CITATION.cff)).
- **Maintenance & live handoff state:** Start with the [project journal](journal.md).

---

## AI Involvement & Transparency Disclosure

This repository, its codebase, and its accompanying manuscripts were produced with **heavy AI involvement** across creation, execution, analysis, auditing, and writing. AI coding and research agents participated extensively in ideation and literature review, experimental design and software implementation, remote GPU experiment orchestration, statistical verification, publication figure generation, adversarial auditing, and manuscript/documentation drafting and editing.

All work was performed under the human author's direction, oversight, and release approval. Every reported metric is backed by deterministic code, SHA-256 stage manifests (`experiments/phase2/verify_manifests.py`), and automated number-to-artifact verification (`experiments/phase2/verify_paper_numbers.py`); negative and killed hypotheses are reported candidly without suppression.

---

## Executive Summary: Phase 1 + Phase 2 v2.1

### The Core Question (Phase 1)

Whilst System One decision models produce calibrated probability distributions over options, an externally supplied candidate option set is still required. Does the published evaluation/simulation boundary (strong judgement performance and collapse on calculation-required decision tasks) reflect an option-construction bottleneck? Can we measure a system’s pre-decision option-proposal recall `R@K`?

`R@K` is the proportion of K-length candidate option sets which include the gold answer after lowercasing, whitespace collapsing, and numeric normalization (`bench/metrics.py:20-35`).

Phase 1 established that accuracy is constrained by `R@K` for six benchmark families (14,369 full-split rows and 143,690 two-arm decisions). Notably, (1) the Recall-vs-Alignment Paradox existed for $T=1$. Increasing `sst2` phrase-table recall (`0.480 -> 0.704`) reduced accuracy by `-7.06 pp` (`0.444 -> 0.374`), whilst 5/6 families remained at `R@K ≈ 0`, and (2) an Open-Set Miss occurred as non-inclusion of the gold answer within the candidate option set ($`y \notin \mathcal{S}_K`$) meant that closed-set split conformal prediction could not hold target selective risk.

### Four Pillars of Phase 2 v2.1

1. Pillar 1 (`CANDID-Firewall`, Strict $T=1$, H1): Parallel option generation components (`OptionQueryModuleV2`, annealed MCL `aMCL` and batch-utilization balance) are separated from context-conditioned verification components (`CrossCandidateVerifier` with explicitly trained Null-Slot $`\varnothing`$) using a strict `stop_gradient` firewall ($`\nabla_{\theta_{\text{prop}}}\mathcal{L}_{\text{ver}} \equiv 0`$) and detached token cross-attention (`src/candid/firewall.py`).
2. Pillar 2 (7.62B Block Diffusion vs. AR Frontier, Few-Step $`T \in \{4, 8, 16\}`$, H2): Vectorized multi-batch `Fast-dLLM` Prefix-Cache decoding and global $O(K^2 M)$ incremental Cholesky `D5P4` pruning (`16 -> 8`) are used to compare parameter-matched `Dream-v0-Instruct-7B` (`7,615,616,512` parameters) and `Qwen2.5-7B-Instruct` (`7,615,616,512` parameters) AR Best-of-8 (`src/candid/dpp.py`, `experiments/phase2/dream_fast_dllm.py`).
3. Pillar 3 (Reward-Masked `DQO` RL & Strictly Out-of-Fold 1-Token `GenRM`, H3): Log-determinant diversity bonuses are masked to execution-verified correct rollouts. Exact leave-one-out credit assignment is used. `0` HumanEval rows were used for RL. Duplicates were additionally filtered out from the `MBPP` data set (`974 -> 903`). This was compared to `"Masked-Diffusion GRPO (single-mask)"` on matched hardware. A shared-backbone 1-token `"Yes"/"No"` `GenRM` was also trained strictly on out-of-fold trajectories (`experiments/phase2/stage2_dqo_rl.py`, `experiments/phase2/stage2_oof_genrm.py`).
4. Pillar 4 (Dual-Certified Open-Set Calibration: `OS-CRC-1D` & `OS-LTT`, H4): A trained Null-Slot and 4-feature `dev`-fitted matchability model are Bayes-factorised to produce a single 1D fused score. Selective risk is thereby controlled both marginally and conditionally on finite samples (Theorem 1, `OS-CRC-1D`; Theorem 2, `OS-LTT-1D/2D` with `Bonf-5`/`Bonf-25`). Post-hoc zero-leakage attribution to `ABSTAIN_MISS` and `ABSTAIN_AMBIG` then occurs (Proposition 3, `src/candid/open_conformal.py`).

---

## Phase 2 v2.1 Live Verified Results Summary

All metrics below are programmatically audited against disk JSON artifacts stored in `results/phase2/`. `16/16` SHA-256 manifests were verified for `322` file checks. The verification process is executed by [`experiments/phase2/verify_paper_numbers.py`](experiments/phase2/verify_paper_numbers.py). All pre-registered stages (Stages 0–3c) are complete. No placeholder entries were entered. Killed and partial hypotheses have also been candidly adjudicated.

| Stage / Hypothesis | Status | Hardware / Precision | Key Verified Metrics (Exact Disk Artifacts) | Honest Limitations / Kill Grounds |
|---|---|---|---|---|
| **Stage 0-Smoke** | **PASSED** | `Tesla T4` (`479.6s`) | `smoke_passed = True`; `MBPP` dedup `974 -> 903` clean (`71` removed); exact `7,615,616,512` Dream/Qwen param parity; `Dream LoRA r=16` VRAM `6.28 GB < 45 GB` gate (`results/phase2/stage0/smoke/stage0_smoke_report.json`) | Pre-flight integrity & VRAM gate only |
| **Stage 0 Firewall / H1** | **KILLED** | `Tesla T4` (`2712.8s`) | Unconfounded PhraseTable (`ver_mem_attn` on both arms): `candid_firewall_k8` `acc = 0.7419` (**+23.26 pp** over `phase1_diverse 0.5093`, `R@8 = 1.0000`, `raw_p = 9.999e-05`, Holm-adj. `4.000e-04` [`0.0004`] across `m=4` on recall-lift sub-null, `OS-CRC-1D` risk `0.1308`, `ans = 0.7164`) vs. `wo_stop_grad_k8` `acc = 0.7998` (`OS-CRC-1D` risk `0.1019`, `ans = 0.7523`); closed `arc_challenge` `candid_firewall = 0.4888` (**+5.15 pp** over `k1_baseline 0.4373`), closed `sst2` `0.9213` (`-0.0243` vs. `k1_baseline 0.9456`) (`results/phase2/stage0/firewall/stage0_firewall_summary.json`) | `phrasetable_sst2` `k8` (`0.7419`) vs. `k1` (`0.8090`) delta `-0.0671` and closed `sst2` `-0.0243` both breach the pre-registered `-0.015` kill floor -> **H1 KILLED** |
| **Stage 1 Latency Parity & Rollouts / H2** | **KILLED** (`raw_p = 1.0`, `adj_p = 1.0000`) | `T4 NF4` (`venv_dream`) & `L4`/`A100` `BF16` (`venv_vllm`) | **T4 NF4 PyTorch-SDPA:** `tok256 T=4 = 26062.28 ms` vs. `Qwen2.5-7B 29259.13 ms` (**`1.123x`** `< 2.0x`); `tok64 T=4 = 8357.49 ms` vs. `7805.01 ms` (`0.934x`). **L4 BF16 vLLM ceiling (separate SKU/prec.):** `tok64 = 3778.08 ms`, `tok256 = 14905.97 ms`. **All 21 rollouts verified:** `18/18` `Qwen2.5-7B` BF16 AR Bo8 across 6/6 families $`\times`$ 3 seeds (`sst2` `0.9398/0.9387/0.9410`; `gsm8k` `0.9001/0.8924/0.8917`, `maj@1 = 0.8047/0.8055/0.8002`; `humaneval` `0.8810/0.8690/0.8810`; `cruxeval` `0.2850/0.2750/0.2825`; exact-string `arc_challenge` `0.0421/0.0421/0.0395`; `hellaswag` `0.0000`) + 3 fixed `K=8` `Dream-7B + Fast-dLLM + D5P4` runs (`humaneval T=4` `0.2738 [0.1821, 0.3820]`, `T=8` `0.3690 [0.2663, 0.4813]` [**`+9.52 pp`**]; `cruxeval T=8` `n=114` `0.0965 [0.0492, 0.1661]`) (`results/phase2/stage1/`, `results/phase2/stage1_vllm/qwen25_vllm_eval_summary.json`) | **H2 KILLED:** `tok256 T=4` `1.123x < 2.0x` and fixed `K=8` `Dream-7B` trails `Qwen2.5-7B` by `-51.19 pp` on `humaneval s0` (`-50.79 pp` vs. 3-seed mean `0.8770`) and `-18.85 pp` vs. full `cruxeval s0` (`-18.43 pp` vs. 3-seed mean `0.2808`; matched `n=198` `R@8` gap `-0.3030 < -0.15`, `raw_p = 1.0`). Semantic `R@8_sem` for open-ended `arc_challenge`/`hellaswag` measured in Stage 3c (`0.2732` / `0.0413`) |
| **Stage 2 DQO RL & OOF GenRM / H3** | **PARTIAL** (pooled `n=398`; **KILLED** strict per-family) | `NVIDIA L4` (`BF16`), `Tesla T4` (`NF4`), & `A100` (`BF16`) | **`reward_masked_dqo` (`s0`, `L4 BF16`, `379.37s` train + `633.39s` eval = `1012.76s` total):** `60/60` steps (`15` updates, `8/15` with `>=2` hits), `16.63 GB` peak VRAM, `R@8` `0.1500 -> 0.2000` (`+0.0500`, peak rolling-20 `0.4000`), `pass@1` `0.0437 -> 0.0563`, `mean_entropy_updated_steps = 0.9108`, `last20_steps = 1.1511`, `entropy_collapsed = false`, zero HumanEval leak (`humaneval_rl_rows = 0`, `mbpp_rl = 707`, `mbpp_oof_ver = 200`, `mbpp_removed_dedup = 67`). **Matched `L4 BF16` `unmasked_grpo` (`"Masked-Diffusion GRPO (single-mask)"`, `s0`, `1024.73s` train + eval combined, `16.62 GB`):** `60/60` steps (`16` updates), `R@8` `0.1500 -> 0.2000`, `pass@1` `0.0437 -> 0.0500`, `mean_entropy_updated_steps = 0.7979`, `last20_steps = 0.5524`, `entropy_collapsed = false`. **Held-out `eval` (`n=168`, `L4 BF16`):** `reward_masked_dqo` `0.1964` vs. `unmasked_grpo` `0.2024` (McNemar `p_2s = 1.0000`). **Full `K=8` OOF 1-Token `GenRM` (`s0`, trained `T4` `1691.72s`, `13.14 GB`; eval `A100 BF16`):** `129` OOF rollouts (`129/129` `gsm8k`, `0` MBPP/CRUXEval; `natural_oof_miss_rate = 0.5349`), `344` balanced OOF pairs; `n = 84` HumanEval **`0.2619`** vs. `0.1548` maj (**`+10.71 pp`**, McNemar `p_1s = 0.0059`) & `0.2024` conf; `n = 114` CRUXEval `0.0439` vs. `0.0263` maj (`+1.75 pp`); `n = 200` Qwen GSM8K `0.8200` vs. `0.7500` conf (`+7.00 pp`) & `0.8150` maj (`+0.50 pp`); pooled `n = 398` **`0.4799`** `[0.4299, 0.5302]`, `+3.02 pp` vs. maj (`raw_p = 0.0170`, Holm-adj. `0.0510` across `m=4`, `reject_null = false`) & `+5.03 pp` vs. conf (`p = 0.0010`). True matched-SKU overhead: `T4 NF4` `2164.18 ms` (`30.29%` vs. `T4` CRUXEval `T=8`, `15.54%` vs. `tok64_T8`, `6.56%` vs. `tok256_T8`); cross-SKU same-precision reference: `A100 BF16` `245.16 ms` (`15.06%` vs. `G4 BF16` HumanEval `T=8`) (`results/phase2/stage2/`, `stage2_dqo_eval/`, `stage2_grpo/`, `stage2_genrm/`, `stage2_genrm_eval/`) | **H3 = PARTIAL (pooled) / KILLED (strict per-family):** `DQO` (`+0.05` vs. `+0.06`) ties `unmasked_grpo` on held-out `eval` (`0.1964` vs. `0.2024`, `p_2s = 1.0000`), per-family `gsm8k` (`+0.50 pp`) and `cruxeval` (`+1.75 pp`) miss `+3 pp`, Holm `adj_p = 0.0510` misses `0.05`, and true matched-SKU `T4 NF4` overhead exceeds `< 15%` (`30.29%` T4 CX, `15.54%` T4 `tok64_T8`; cross-SKU same-precision `A100 BF16` vs. `G4 BF16` HE ref `15.06%`) |
| **Stage 3a Firewall Matrix / `H4_firewall_open_set`** | **KILLED** (strict `> 2 SE` large-cal `n_cal >= 299` gate; complete `36/36` cells, `0` confounds) | `A100-40GB` / `L4` / `T4` (`gsm8k` matched `cap=2000`, constant-`K=2` `sst2`) | **5/6 families lower Top-1 ECE** for `candid_firewall` vs. `wo_stop_grad` (`sst2` `0.0143` vs. `0.0242`; `hellaswag` `0.1101` vs. `0.1668`; `gsm8k` `0.0499` vs. `0.0581`; `cruxeval` `0.0224` vs. `0.0446`; `humaneval` `0.1782` vs. `0.1955`; `arc_challenge` `0.0792` vs. `0.0722`). Open-set ($`\alpha=0.10`$, 25% miss, `Bonf-5` LTT): **`mean_marg_risk = 0.1052`**, **`+8.33 pp`** 6-family mean answer-rate gain (**`+8.03 pp`** across 5 constant-`K` families) vs. 1D MaxProb, Holm-Bonferroni rejected **`5/6`**, Fisher `p = 5.01e-15` (`results/phase2/phase2_final_report.json`) | **Strict `> 2 SE` large-cal kill gate breached on `hellaswag` (`mr = 0.1463`, `z = +3.37`):** `s2` (`0.3412` acc, `0.3001` risk) matchability calibration instability compounded by non-exchangeable `cal = train[4500:5000]` vs. `eval = val[8:10042]` split/domain shift pushes pooled `hellaswag` above `alpha + 2 SE` (`s0/s1 <= 0.10`; `sst2`/`humaneval <= 0.10`) -> **`H4_firewall_open_set = KILLED`** |
| **Stage 3b Generative Calibration & Stage 3c DeBERTa NLI / `H4_generative_open_set` (`H4`)** | **PARTIAL** (`raw_p = 0.0722`, `adj_p = 0.1443` across `m=4`, `reject_null = false`; complete `6/6` families, `s0` heuristic proxy) | `A100`/`L4` (`BF16`, `Qwen2.5-7B` + `DeBERTa-v3-large-mnli`) | **Stage 3b** equivalence-class-deduplicated, `r_geo`-aligned `s0` generative open-set calibration (`6/6` families, heuristic consensus/logprob proxy, `has_genrm_logits = False`): `6/6` positive fused correlation, `6/6` `top1_ece <= 0.08`, `4/4` large-cal families within `alpha + 2 SE` (`sst2` `0.0648`, `arc_challenge` `0.0808`, `hellaswag` `0.0447`, `gsm8k` `0.1281`), `cruxeval` `0.1700 [0.1345, 0.2105]`, `humaneval` `0.0476`, mean marginal risk `0.0893`, mean answer-rate delta **`-1.32 pp`** vs. symmetric 1D confidence baseline (`raw_p = 0.0722`, Holm-adj. `0.1443`, `reject_null = false`), non-vacuous `OS-LTT-1D` on `sst2` (`0.0470`) & `gsm8k` (`0.0154` / 2D `0.0129`). **Stage 3c** `DeBERTa-v3-large-mnli` `R@8_sem`: `arc_challenge = 0.2732` (`n=1164`), `hellaswag = 0.0413` (`n=1500`), verified by a 200-item stratified audit (`100` per family) (`results/phase2/stage3/`, `stage3_nli/`) | **0 kill gates tripped, fails PASS bar -> `H4_generative_open_set = PARTIAL` (`H4 = PARTIAL`):** single-seed `s0` heuristic proxy (`has_genrm_logits = False`, no trained Null-Slot) does not beat symmetric 1D confidence baseline (`-1.32 pp`, Holm `adj_p = 0.1443`), soft `CI95 > 0.10` (`gsm8k`/`cruxeval`), vacuous LTT on `2/4` large-cal, non-sim miss AUROC `< 0.65`, and `hellaswag` `0.9853` (`67/68` wrong) conditional risk under `10.3×` split/length shift |

### Visual Summary (Deterministic Figures Matching Manuscript Sequence 1–5)

| Figure 1: Stage 0 H1 Paradox Resolution (`H1 = KILLED`) | Figure 2: Stage 3a Strict $T=1$ Firewall Ablation (`H4 Firewall = KILLED`) |
|---|---|
| ![Figure 1: Stage 0 H1 Paradox Resolution](paper/figures/fig1_h1_paradox_resolution.png) | ![Figure 2: Stage 3a Firewall Ablation](paper/figures/fig4_stage3a_firewall_ablation.png) |

| Figure 3: Stage 1 H2 Latency Parity (`T4 NF4` & `L4 BF16`, `H2 = KILLED`) | Figure 4: Stage 1 Fixed `K=8` Rollouts & Stage 2a DQO vs. GRPO |
|---|---|
| ![Figure 3: Stage 1 H2 Latency Parity](paper/figures/fig2_h2_latency_parity.png) | ![Figure 4: Stage 1 H2 Rollouts and Stage 2a DQO vs. Masked-Diffusion GRPO](paper/figures/fig5_h2_h3_rollouts_and_dqo.png) |

**Figure 5: Stage 3b Dual-Certified Generative Open-Set Calibration (`6/6` Families, `H4 = PARTIAL`)**

![Figure 5: Stage 3b H4 Open-Set Calibration](paper/figures/fig3_h4_open_set_calibration.png)

---

## Quickstart & Reproducibility

All verification, aggregation, plotting, and manuscript-auditing commands below run locally on CPU with zero GPU training or model downloads:

```bash
# 1. Run the full CPU unit & integration test suite (Phase 1 + Phase 2)
python3 -m pytest tests bench/tests -q

# 2. Re-aggregate Phase 2 verified JSON artifacts into tables and phase2_final_report.json
python3 experiments/phase2/aggregate_results.py

# 3. Regenerate publication figures deterministically from verified artifacts
python3 experiments/phase2/generate_figures.py

# 4. Verify SHA-256 stage manifests and artifact integrity
python3 experiments/phase2/verify_manifests.py

# 5. Strictly audit every reported number in paper/candid_phase2.md & README.md against disk JSONs (+ PII & GFM hygiene)
python3 experiments/phase2/verify_paper_numbers.py
```

For frozen Phase 1 offline checks and historical CPU reproduction:

- **Verify Phase 1 without rewriting results:** follow the [offline portfolio export and CLI checks](REPRODUCE.md#export-the-reviewed-portfolio-offline).
- **Reproduce the historical Phase 1 headline table (CPU):** follow the [disposable-checkout instructions](REPRODUCE.md#4-historical-headline-table-run-cpu). The command needs no GPU or downloads, but it rewrites the tracked files in `results/n02/` (about 0.6 s in the original run).

*(Note: The original Phase 1 research release recorded 46 passes on October 5, 2026 in [REPRODUCE.md](REPRODUCE.md); the current Phase 1 + Phase 2 tree passes 504 tests with 1 skipped under `pytest tests bench/tests -q`, or 515 passed and 1 skipped including `experiments/p01/test_p01_logic.py`.)*

---

## Phase 1 Frozen Results (Preserved Provenance, 2026-10-05)

Of the six benchmark families, 3 are of evaluation type, and 3 are of simulation type. Gold option sets are also recorded so that `R@K` may be calculated ([`bench/SOURCES.md`](bench/SOURCES.md)).

| family | type | source split | fixture K | full-split n |
|---|---|---|---|---|
| sst2 | evaluation | `stanfordnlp/sst2` validation | 2 | 872 |
| arc_challenge | evaluation | `allenai/ai2_arc` ARC-Challenge test | 4 | 1172 |
| hellaswag | evaluation | `Rowan/hellaswag` validation | 4 | 10042 |
| gsm8k | simulation | `openai/gsm8k` socratic test | 5 | 1319 |
| cruxeval | simulation | `cruxeval-org/cruxeval` test | 4 | 800 |
| humaneval | simulation | `openai/openai_humaneval` test | 4 | 164 |

Summary of kill experiment results (same assessor, equal K values, 5 seeds; see `results/n02/table.md` and `results/n02/metrics.json`).

| family | realistic acc (R@K=1) | random acc (R@K=0) | gap |
|---|---|---|---|
| sst2 | 0.575±0.112 | 0.000±0.000 | +0.575 |
| arc_challenge | 0.275±0.163 | 0.000±0.000 | +0.275 |
| hellaswag | 0.200±0.068 | 0.000±0.000 | +0.200 |
| gsm8k | 0.150±0.105 | 0.000±0.000 | +0.150 |
| cruxeval | 0.325±0.068 | 0.000±0.000 | +0.325 |
| humaneval | 0.375±0.125 | 0.000±0.000 | +0.375 |

6/6 gaps were positive (one-sided sign test p = 0.015625; `results/n02/metrics.json:sign_test_gaps`). An observed descriptive φ = 0.434 for the 480 decisions in the realistic vs. random comparison (`results/n02/metrics.json:phi_realistic_vs_random`). Assessors are unable to choose a gold answer if it is not in the candidate option set. With `K=1`, the oracle arm (with `R@K=1`) obtains perfect accuracy (1.000) for all 6/6 families. This represents a harness integrity ceiling, not a performance outcome.

Full-split evaluation confirms that the positive recall-accuracy relationship is maintained for 14,369 rows and 215,535 decisions (`results/p04/SUMMARY.md`, `results/p04/n02_full/table.md`). Whilst bit-wise outputs reproduce identically, different computers will experience varying wall-clock runtimes. Accuracy increases by +0.488 / +0.244 / +0.260 / +0.201 / +0.358 / +0.324 (6/6 positive; one-sided sign test p = 0.0156). There was a descriptive φ value of 0.398 for the 143,690 two-arm decisions. Please note this does not pool over all 215,535 decisions (see [full-split metrics](results/p04/n02_full/metrics.json)).

Concerning trained models (see `results/n03/summary.md`, `results/p04/trained_full_table.md`): Although a diversity-regularised approach effectively addressed slot convergence (mean number of distinct proposals increased 1.2-2.7 -> 16.0), and improved recall on sst2 (fixture 0.665 -> 1.000; full 0.480 -> 0.704), accuracy was negatively affected (fixture 0.59 -> 0.57; full 0.444 -> 0.374). Recall for the remaining 5 families continued to be roughly zero. Whilst good recall is required, this is not quite enough. Although end-to-end open-vocabulary proposal (input→prototype→phrase) generates highly diverse proposals (≈16.0 distinct proposals), recall is generally near-zero (cruxeval R@16 = 0.035) and conditional accuracy is 0.0.

Whilst evaluation is important, it is the option proposals which pose difficulties (see `results/p01/summary.md`). An isolated two-stage process (first nearest-neighbour short-listing then the same assessor) produces 0 recall / 0 accuracy for all 6 families and all K. However, when assessment is informed by gold answers, accuracies between 0.095-0.495 can be achieved with ECE values ≤ 0.11. Assessors work well when gold answers are available.

### What Phase 1 Does and Does Not Show

As demonstrated, for matched K values, supplying candidate option sets which include the gold answer enhanced assessment accuracy for all 6 families for both fixture and full-split rows. Moreover, accuracy was higher for decisions with access to gold answers in comparison to those without for all 18 confidence thirds (across the 6 families) and 50 confidence tenths (across the 5 eligible families) (143,690 trials; [per-bin aggregates](results/p03/within_metrics.json)). See also [Phase 1 paper §5.3](docs/paper.md#53-answering-the-tautology-objection-p03). By definition, zero is the minimum accuracy for decisions without access to gold answers. Despite alterations made to the distractors, during the separate gsm8k distractor analysis, accuracy was no more than 0.007 away from its initial level. Furthermore, R@K=1 remained unaltered throughout ([distractor aggregates](results/p03/distractor_metrics.json)). Assignment is also load-bearing. Whilst the best alignment obtainable by fixed diagonal matching is just 0.278, real assignment values range from 0.85–0.93. Additionally, idf-weighted intersection (0.929) outperforms embedding-based cosine similarity (0.849) (`results/p02/table.md`).

However, this work does **not** establish:

- **High single-pass ($T=1$) proposal recall across all 6 families:** Although there were 5/6 family failures in Phase 1, Phase 2 Stage 0 H1 was candidly adjudicated `KILLED`. PhraseTable unconfounded results were worse than for matched `K=1` (by `-0.0671 < -0.015`) and closed `sst2` (`-0.0243`) even though there was a `+23.26 pp` lift over Phase 1.
- **A few-step 7.62B diffusion win over autoregressive Best-of-8:** Phase 2 Stage 1 H2 was candidly adjudicated `KILLED`. It attained `raw_p = 1.0`, demonstrated a `1.123x < 2.0x` speedup and showed a `-0.3030` gap in matched `R@8` on fixed `K=8` rollouts.
- **A full H3 pass:** Stage 2a is equal on held-out `eval` (`n = 168`, McNemar `p_2s = 1.0000`) for matched `L4 BF16` `reward_masked_dqo` (training time `379.37s`, eval time `633.39s`, overall time `1012.76s`) and `unmasked_grpo` (`"Masked-Diffusion GRPO (single-mask)"`, overall time `1024.73s`), receiving scores of `0.1964` and `0.2024` respectively. Stage 2b's full `K=8` out-of-fold (OOF) `GenRM` (`129/129` `gsm8k` OOF rollouts) outperforms majority voting by an average `+3.02 pp` (nominal `raw_p = 0.0170`; Holm `adj_p = 0.0510`, `reject_null = false`). It further lifts HumanEval by `+10.71 pp` (`p_1s = 0.0059`), and also beats GSM8K confidence by `+7.00 pp`. Nevertheless, individual family assessments fall short of the `+3 pp` bar (strict per-family `KILLED`) at `+0.50 pp` (`gsm8k`) and `+1.75 pp` (`cruxeval`). True matched-SKU `T4 NF4` overhead exceeds the `< 15%` bar (`30.29%` T4 CRUXEval, `15.54%` T4 `tok64_T8`; only `6.56%` vs. `T4 tok256_T8`), alongside a `15.06%` cross-SKU same-precision `A100 BF16` vs. `G4 BF16` HumanEval reference—so H3 remains `PARTIAL` (pooled).
- **Distribution-free guarantees under shift or heuristic generative calibration:** For Theorems 1 (`OS-CRC-1D`) and 2 (`OS-LTT`), within-family exchangeability and i.i.d. calibration samples are required, respectively. `H4_firewall_open_set` was transparently `KILLED` via the strict (`> 2 SE`) large-cal threshold on `hellaswag` (`mr = 0.1463`; `s2 = 0.3001`), compounded by shift between `train[4500:5000]` and `val[8:10042]`. On equivalence-class-deduplicated, `r_geo`-aligned Stage 3b (`H4_generative_open_set`; `H4`), none of the pre-registered kill thresholds were triggered (`4/4` large-cal within `alpha + 2 SE`). Mean marginal risk was `0.0893`. Moreover, `OS-LTT-1D` was non-vacuous on `sst2` (`0.0470`) and `gsm8k` (`0.0154` / 2D `0.0129`). Importantly, against a symmetric 1D confidence baseline using identical `(freq, mean_log_conf)` inputs, the unlearned heuristic proxy (`has_genrm_logits = False`) averaged `-1.32 pp` (`raw_p = 0.0722`; `adj_p = 0.1443`, `reject_null = false`)—demonstrating no gain over a symmetric 1D baseline without a trained generative Null-Slot. This contrasts sharply with Stage 3a's learned Null-Slot, which lifted results by `+8.33 pp` (`Fisher p = 5.01e-15`). Nevertheless, with soft `CI95 > 0.10` for `gsm8k` and `cruxeval`, `2/4` large-cal families had vacuous LTT, non-sim miss AUROC remained `< 0.65`, and conditional risk was `0.9853` (`67/68` wrong) on shifted `hellaswag`. Consequently, H4 remains `PARTIAL` (not `PASS`).

---

## Repository Map

- [`paper/candid_phase2.md`](paper/candid_phase2.md) — Phase 2 v2.1 empirical manuscript (Theorems 1–2, Proposition 3, Tables 1–9, E1–E24 references, and figures in `paper/figures/`).
- [`PREREGISTRATION.md`](PREREGISTRATION.md) — Pre-registered Phase 2 v2.1 hypotheses (H1–H4), kill gates, P0/P1 engineering contracts, and compute caps.
- [`src/candid/`](src/candid/) — Core models and statistical primitives:
  - Phase 1: learned option queries (`queries.py`), bipartite set loss (`losses.py`), calibrated readout + abstain (`distribution.py`, `model.py:91-99`), phrase-table decoding (`decoding.py`), temperature + split-conformal (`backbone.py`, `conformal.py`).
  - Phase 2: gradient-firewalled proposer/verifier + detached token cross-attention (`firewall.py`), incremental Cholesky `D5P4` & reward-masked `DQO` (`dpp.py`), dual-certified `OS-CRC-1D` & `OS-LTT-1D/2D` + attribution (`open_conformal.py`), exact Clopper-Pearson / paired bootstrap / Holm-Bonferroni (`stats.py`).
- [`bench/`](bench/) — Loaders (`loaders.py`), `R@K` definition (`metrics.py`), provenance (`SOURCES.md`), 8-row dev fixtures (`fixtures/`, 48 rows total).
- [`experiments/`](experiments/) — Phase 1 (`n01..n03`, `p01..p04`) and Phase 2 (`phase2/`: `config.py`, `splits.py`, `dream_fast_dllm.py`, `stage0_smoke.py`, `stage0_firewall.py`, `stage1_bakeoff.py`, `stage1_vllm_latency.py`, `stage2_dqo_rl.py`, `stage2_oof_genrm.py`, `stage3a_firewall_matrix.py`, `stage3_nli_and_calibration.py`, `aggregate_results.py`, `generate_figures.py`, `verify_paper_numbers.py`).
- [`results/`](results/) — Frozen Phase 1 artifacts (`n01..n03`, `p01..p04`; do not edit) and synced Phase 2 artifacts (`phase2/` with SHA-256 manifests, tables, and `phase2_final_report.json`).
- [`docs/`](docs/) — [`paper.md`](docs/paper.md) (Phase 1 draft v0.1), [`prior-art.md`](docs/prior-art.md) (64-entry register including Phase 2 E1–E24), [`novelty-claim.md`](docs/novelty-claim.md) (narrow claims + explicit non-claims), [`cards/`](docs/cards/) (model/dataset cards), [`talkscript.md`](docs/talkscript.md).
- [`PORTFOLIO.md`](PORTFOLIO.md), [`REPRODUCE.md`](REPRODUCE.md), [`journal.md`](journal.md), [`CITATION.cff`](CITATION.cff), [`LICENSE`](LICENSE).

---

## Data Provenance & Licences

Pinned revisions and licences per [`bench/SOURCES.md`](bench/SOURCES.md) (content SHA-256 pins re-verified in `results/p04/fetch_manifest.json` and `results/phase2/stage0/smoke/stage0_smoke_report.json`):

- `sst2` `8d51e7e4…` — licence unknown (recorded as unknown, not assumed).
- `arc_challenge` `210d026f…` — `cc-by-sa-4.0`. Full-split live SHA differs by one hex char (`…5653af…` vs `…5652af…`); row count 1172/1172, drift unassessed (`results/p03/summary.md` §4).
- `hellaswag` `218ec52e…` (`Rowan/hellaswag` mirror) — mirror licence null, recorded unknown; upstream HellaSwag is MIT.
- `gsm8k` `740312ad…` (`socratic` config) — `mit`. Phase 1 distractors synthetic by documented rule `[n, n+1, n−1, 2n, n+10]`.
- `cruxeval` `b96af045…` — `mit`. Phase 1 distractors are cyclic retrieved negatives (real labels only).
- `humaneval` `7dce6050…` — `mit`. Same cyclic-negative construction; strictly `0` rows enter Phase 2 RL/verifier training.
- `mbpp` (`google-research-datasets/mbpp`, `full`, `4bb6404fdc6c`) — Phase 2 code RL/OOF corpus deduplicated `974 -> 903` clean (`71` overlapping tasks removed against `eval+dev+cal+train_fit` in Stage 0-smoke vs. `67` removed strictly against held-out `eval+dev+cal` in Stage 2a; the 4-row delta is `cruxeval train_fit` overlap with zero held-out leakage).

**Pinned Backbones:** Phase 1 frozen encoder `answerdotai/ModernBERT-base` (`results/n01/metrics_eval.json:backbone`; unit tests use `TinyBackbone`). Phase 2 pinned checkpoints: `answerdotai/ModernBERT-large` (`394,781,696` params), `Dream-org/Dream-v0-Instruct-7B` (`7,615,616,512` params), `Qwen/Qwen2.5-7B-Instruct` (`7,615,616,512` params), and `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` (`435,064,835` params).

## Citation & License

Released under the [Apache-2.0 License](LICENSE). See [`CITATION.cff`](CITATION.cff) for citation metadata.
