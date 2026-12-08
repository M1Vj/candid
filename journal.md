# CANDID project journal

A short restart point for code maintenance. Keep the research record in its existing
source files; record material changes here without copying experiment logs.

## Current checkpoint: 2026-12-07

- Active branch: `feat/candid-phase2` (branched from `main` at `40b78d2`, preserving all
  frozen Phase 1 artifacts under `results/n01..n03`, `results/p01..p04`, `docs/paper.md`,
  and `PORTFOLIO.md`).
- **Zero-Pending Finalized Phase 2 v2.1 State:** All pre-registered stages (Stages 0-smoke,
  0-Firewall, 1 Latency/Rollouts, 2a Matched RL + Held-Out Eval, 2b Full `K=8` OOF GenRM,
  3a Complete `36/36` Firewall Matrix, 3b Disjoint `dev+cal` Generative Calibration, and 3c
  DeBERTa NLI Semantic Recall + 200-item Audit) are complete, verified across `16/16`
  SHA-256 stage manifests (`322` file checks across `151` unique files), and synced across
  `results/phase2/phase2_final_report.json`, `paper/candid_phase2.md`, `README.md`,
  `docs/novelty-claim.md`, and `paper/figures/fig1..fig5.{png,svg}`.
- **Final `m=4` Holm-Bonferroni Hypothesis Adjudication (FWER = 0.05):**
  - **H1 = KILLED** (`raw_p = 9.999e-05`, `adj_p = 4.000e-04` on recall-lift sub-null):
    unconfounded PhraseTable `candid_firewall_k8` `acc = 0.7419` (`+23.26 pp` over
    `phase1_diverse`, `-0.0671` vs. `k1`, vs. `wo_stop_grad_k8` `0.7998`); closed `sst2`
    `-0.0243` also breaches the `-0.015` kill floor.
  - **H2 = KILLED** (`raw_p = 1.0`, `adj_p = 1.0000`): fixed `K=8` `Dream-7B + Fast-dLLM +
    D5P4` (`humaneval T=4` `0.2738`, `T=8` `0.3690`, `+9.52 pp`) reaches `1.123x < 2.0x`
    speedup and trails `Qwen2.5-7B` AR Bo8 by `-0.3030` `R@8` on matched `n=198`.
  - **H3 = PARTIAL** (pooled `n=398`, `raw_p = 0.0170`, `adj_p = 0.0510`, `reject_null = false`; **KILLED** under
    strict per-family `gsm8k`/`cruxeval` reading): matched `L4 BF16` Stage 2a
    `reward_masked_dqo` (`379.37s` train + `633.39s` eval = `1012.76s`) and `unmasked_grpo`
    (`"Masked-Diffusion GRPO (single-mask)"`, `1024.73s` combined) tie on held-out `eval`
    (`n=168`: `0.1964` vs. `0.2024`, McNemar `p_2s = 1.0000`); full `K=8` Stage 2b OOF
    `GenRM` (`129/129` `gsm8k` OOF rollouts) lifts HumanEval (`n=84`, `0.2619` vs. `0.1548`
    maj, `+10.71 pp`, `p_1s = 0.0059`), Qwen GSM8K (`n=200`, `0.8200` vs. `0.7500` conf,
    `+7.00 pp`, `+0.50 pp` vs. maj), CRUXEval (`n=114`, `+1.75 pp` vs. maj), and pooled
    `n=398` (`0.4799 [0.4299, 0.5302]`, `+3.02 pp` vs. maj, `+5.03 pp` vs. conf
    `p = 0.0010`), while true matched-SKU `T4 NF4` overhead exceeds `< 15%` (`30.29%`
    `T4 NF4` CRUXEval `T=8`, `15.54%` `T4 NF4 tok64_T8`; only `6.56%` vs. `T4 NF4 tok256_T8`,
    alongside a `15.06%` cross-SKU same-precision `A100 BF16` vs. `G4 BF16` HumanEval `T=8`
    reference).
  - **H4 = PARTIAL** (`raw_p = 0.0722`, `adj_p = 0.1443`, `reject_null = false`): **`H4_firewall_open_set =
    KILLED`** (complete `36/36` Stage 3a matrix, `0` confounds, `5/6` ECE wins, `mr = 0.1052`,
    `+8.33 pp` 6-family / `+8.03 pp` 5-family constant-`K` gain, Fisher `p = 5.01e-15`, killed
    by `hellaswag` `mr = 0.1463`, `z = +3.37`) while **`H4_generative_open_set = PARTIAL`**
    (`6/6` equivalence-class-deduplicated, `r_geo`-aligned Stage 3b `s0` `Qwen2.5-7B` families
    using heuristic consensus/logprob proxy, `has_genrm_logits = False`; `0` kill gates
    tripped, `6/6` positive fused correlation, `6/6` `top1_ece <= 0.08`, `4/4` large-cal within
    `alpha + 2 SE`, mean risk `0.0893`, non-vacuous `OS-LTT-1D` on `sst2` `0.0470` and `gsm8k`
    `0.0154` / 2D `0.0129`, `-1.32 pp` mean delta vs. symmetric 1D confidence baseline; fails
    PASS on heuristic proxy, Holm non-significance, soft `CI95 > 0.10`, `2/4` vacuous
    large-cal LTT, non-sim miss AUROC `< 0.65`, and `hellaswag` `0.9853` conditional risk
    under split shift).
    Stage 3c `DeBERTa-v3-large-mnli` `R@8_sem`: `arc_challenge = 0.2732`, `hellaswag = 0.0413`,
    backed by a 200-item stratified audit.

## November 28 checkpoint

- Main at review: commit `868b37b` (`868b37bab0167ca36626f72276bd224b0d479945`).
  The conformal, AUROC, and fixture validation patches below have merged
  (PR #5, PR #6, PR #7).
  PR #11 also merged to preserve autograd through the set loss.
- The explicit abstention fix (PR #9) and calibration bin fix (PR #10) were open at
  this checkpoint. Check their latest status and test receipts before picking up
  related work.

## November 5 checkpoint

- Inspected main: commit `42f1c2c0e44caefc2087e53f46942fc797a88d7b`.
  Recheck the current head and open PRs before continuing; this is a dated snapshot.
- CANDID remains a research artifact, not a production model release. Start with
  the [research overview](README.md), [Phase 1 paper](docs/paper.md),
  [Phase 2 manuscript](paper/candid_phase2.md), [reproduction guide](REPRODUCE.md),
  and [benchmark provenance](bench/SOURCES.md).
  Code maintenance does not reproduce or improve the frozen scientific results.
- Main includes the merged selective-risk boundary fix (PR #2), tied-score
  average-precision fix (PR #3), and exact numeric answer matching fix (PR #4).
  Their PRs retain the original validation evidence and limitations.
- The README and reproduction guide's October 5 test counts describe that earlier
  release. Do not use those counts as the expected result for a newer revision.

### Open work at the November 5 checkpoint

These were existing, unmerged review branches at the November 5 snapshot (subsequently
merged by the November 28 checkpoint):

- PR #5 (small-calibration conformal rank overflow),
  head `bc9de3beda6ae0c08f6b9c12a3a76e8959eb09e8`.
  Bounded to valid finite probability scores; experimental copies of the helper
  remain outside the patch.
- PR #6 (linear-memory AUROC),
  head `912775c10cb76f9ae8515819aa0b502ab077b0fd`.
  Preserves the existing one-dimensional estimator and nonfinite semantics;
  broader input validation is not part of the change.
- PR #7 (benchmark fixture schema validation),
  head `83ffa0730a3da44cd12397a0cb821922316c79fc`.
  Rejects malformed text fields before normalization; shipped fixtures and
  frozen results remain unchanged.

The November 4 integration-review sections on these PRs report 231 synthetic CPU
tests through ordinary package imports and 3,448 independent checks for their
combined patch, on Python 3.12.14 / NumPy 2.5.4 / Torch 2.9.0+cpu. Those are
historical, exact-head review results, not fresh checks performed for this journal.
They do not establish the full supported-version/platform matrix, hosted CI,
trained-model performance or scientific-result reproduction.

### Resume safely

1. Compare the checkout and live PR heads with the checkpoint above. Preserve
   unrelated edits. Read each relevant PR's latest discussion and validation
   limits before choosing work; do not duplicate or silently combine its patch.
2. For code changes, inspect [package/test configuration](pyproject.toml) and run
   `python3 -m pytest tests bench/tests -q` in an appropriate isolated environment.
   Record the exact revision, versions, command, result and skipped/failed stages.
   A historical test count or empty hosted-check list is not a pass.
3. Keep verification separate from research regeneration. The commands in
   [REPRODUCE.md](REPRODUCE.md) can write under `results/`; use a separate disposable
   checkout for an intentional reproduction. Do not rerun GPU jobs or fetch
   datasets just to validate a documentation change.
4. Before any publication or integration, check the applicable workflow,
   deployment and review side effects. No tracked workflow/deployment configuration
   was found in the inspected tree; that does not establish that external
   integrations are absent.
5. After a material outcome, append a dated entry and refresh this checkpoint
   from verified evidence. Link exact commits and PRs; preserve earlier entries
   and distinguish proposed, tested, published, merged and reproduced.

## History

### 2026-12-06 to 2026-12-07: Phase 2 Zero-Pending Finalization, Deduplicated Calibration & Provenance

Completed all remaining GPU stages, reconciled deduplicated calibration and matched-SKU overhead reporting, and removed all
pending placeholder markers across repository documentation:

- **Stage 1 `D5P4` Early-EOS Fix & Exact `K=8` Rollouts (`H2 = KILLED`, `adj_p = 1.0000`):**
  Patched `D5P4` pruning on early EOS so every `Dream-7B` HumanEval rollout outputs exact
  `K=8` candidates (`T=4` `0.2738 [0.1821, 0.3820]`, `T=8` `0.3690 [0.2663, 0.4813]`,
  `+9.52 pp`, `mean_unique <= 8`), narrowing the matched `n=198` `R@8` gap vs. `Qwen2.5-7B`
  AR Bo8 to `-0.3030` (`< -0.15` kill floor).
- **Stage 0 Unconfounded PhraseTable Ablation (`H1 = KILLED`, `adj_p = 4.000e-04`):**
  Moved detached token cross-attention (`ver_mem_attn`) into `CrossCandidateVerifier` and
  re-ran both PhraseTable arms identically (`candid_firewall_k8` `acc = 0.7419`, `+23.26 pp`
  over `phase1_diverse`, `-0.0671` vs. `k1`, `OS-CRC-1D` risk `0.1308`; `wo_stop_grad_k8`
  `acc = 0.7998`, `OS-CRC-1D` risk `0.1019`), cleanly isolating `stop_gradient` while
  confirming `H1 = KILLED`.
- **Stage 2a Matched `L4 BF16` RL & Held-Out Eval (`H3 = PARTIAL`):**
  Re-ran `unmasked_grpo` (`"Masked-Diffusion GRPO (single-mask)"`) on matched `NVIDIA L4`
  `BF16` (`1024.73s`, `16.62 GB`, `60/60` steps, `R@8` `0.1500 -> 0.2000`, `pass@1`
  `0.0437 -> 0.0500`, `mean_entropy_updated_steps = 0.7979` vs. `reward_masked_dqo`
  `0.9108`, `last20_steps = 0.5524` vs. `1.1511`). Evaluated both saved LoRA adapters on
  held-out `eval` (`n = 168`: `0.1964` vs. `0.2024`, exact two-sided McNemar `p_2s = 1.0000`).
- **Stage 2b Full `K=8` OOF 1-Token `GenRM` on `A100 BF16` (`raw_p = 0.0170`, `adj_p = 0.0510`):**
  Scored all `n = 84` fixed `K=8` HumanEval items (`0.2619` vs. `0.1548` maj, `+10.71 pp`,
  McNemar `p_1s = 0.0059`, `0.2024` conf), `n = 114` CRUXEval (`0.0439` vs. `0.0263` maj),
  and `n = 200` cross-proposer Qwen GSM8K (`0.8200` vs. `0.7500` conf `+7.00 pp`, `0.8150`
  maj). Pooled `n = 398`: `0.4799 [0.4299, 0.5302]`, `+3.02 pp` vs. maj (`raw_p = 0.0170`,
  `adj_p = 0.0510` across `m=4`, `reject_null = false`), `+5.03 pp` vs. conf (`p = 0.0010`).
  True matched-SKU `T4 NF4` overhead: `2164.18 ms` (`30.29%` vs. `T4` CRUXEval `T=8`, `15.54%`
  vs. `tok64_T8`, `6.56%` vs. `tok256_T8`); cross-SKU same-precision reference: `A100 BF16`
  `245.16 ms` (`15.06%` vs. `G4 BF16` HumanEval `T=8`).
- **Stage 3a Complete `36/36` Unconfounded Firewall Matrix (`H4_firewall_open_set = KILLED`):**
  Completed all 36 cells (`0` paired-variant confounds: `gsm8k` matched `L4 BF16` `cap=2000`,
  constant-`K=2` `sst2` donor replacement eliminating the `K=1` shortcut), yielding lower
  Top-1 ECE on `5/6` families, `mean_marg_risk = 0.1052`, `+8.33 pp` 6-family / `+8.03 pp`
  5-family constant-`K` gain, `5/6` Holm-rejected, `Bonf-5` LTT naming, Fisher
  `p = 5.01e-15`; `hellaswag` (`mr = 0.1463`, `z = +3.37`) keeps `H4_firewall_open_set = KILLED`.
- **Stage 3b Disjoint `dev+cal` Deduplicated Generative Calibration (`H4_generative_open_set = PARTIAL`, `H4 = PARTIAL`, `raw_p = 0.0722`, `adj_p = 0.1443`, `reject_null = false`) & Stage 3c DeBERTa NLI:**
  Executed equivalence-class-deduplicated, `r_geo`-aligned `s0` `Qwen2.5-7B` open-set
  calibration across all `6/6` families (heuristic consensus/logprob proxy, `has_genrm_logits
  = False`, strictly clamped `[0, 1]` symmetric 1D confidence baseline; `0` kill gates
  tripped, `6/6` positive fused correlation, `4/4` large-cal within `alpha + 2 SE`, mean risk
  `0.0893`, non-vacuous `OS-LTT-1D` on `sst2` `0.0470` and `gsm8k` `0.0154` / 2D `0.0129`,
  `-1.32 pp` mean delta vs. symmetric 1D baseline; fails PASS bar on heuristic proxy, Holm
  non-significance, soft `CI95 > 0.10`, `2/4` vacuous large-cal LTT, non-sim miss AUROC `<
  0.65`, and `hellaswag` `0.9853` conditional risk under `10.3×` split shift) and
  `DeBERTa-v3-large-mnli` `R@8_sem` (`arc_challenge = 0.2732`, `hellaswag = 0.0413`) with a
  200-item stratified audit (`100` per family).
- **Artifact Integrity & Doc Reconciliation:**
  Restored exact Colab GPU provenance across all 14 GPU-stage manifests (`verify_manifests.py
  --require-gpu-provenance`: `16/16` OK, `322` file checks across `151` unique files, `0`
  mismatches, `0` missing), reconciled `docs/novelty-claim.md`, `README.md`, `paper/candid_phase2.md`,
  and `journal.md` with zero pending markers and zero cross-SKU overhead claims.

### 2026-12-04 to 2026-12-06: Phase 2 v2.1 implementation, adversarial audit fixes (5 P0 + 7 P1), and verified remote Colab execution

- **Core Phase 2 v2.1 Implementation (`f38a4c2`):** Implemented all four pillars in pure
  PyTorch/NumPy (`src/candid/firewall.py`, `src/candid/dpp.py`,
  `src/candid/open_conformal.py`, `src/candid/stats.py`), full Colab stage harnesses
  (`experiments/phase2/*`), pre-registration specification (`PREREGISTRATION.md`),
  Apache-2.0 `LICENSE`, `CITATION.cff`, updated prior-art register (`docs/prior-art.md`
  with E1–E24), and updated novelty boundaries (`docs/novelty-claim.md`), plus CPU unit
  and integration test suites (`tests/test_phase2_core.py`,
  `tests/test_phase2_integration.py`).
- **Adversarial Audit Hardening (5 P0 + 7 P1 Fixes, `6dca8b4` and follow-up sync):**
  - *5 P0 Fixes:* (1) Vectorized multi-batch `Fast-dLLM` Dream-7B decoder
    (`experiments/phase2/dream_fast_dllm.py`) fixing upstream batch-0 hardcoding hangs,
    non-mutating Prefix KV-cache cropping, exact block-position-0 causal logit shift,
    and strict `dual_cache=False` enforcement; (2) Strict `venv_dream` (`transformers==4.49.0`,
    no `vllm`) vs. isolated `venv_vllm` runtime separation; (3) Programmatic five-way
    disjoint split verification and 3-filter MBPP deduplication enforcing zero HumanEval
    training leakage; (4) Explicit separation of `H4_firewall_open_set` (Stage 3a) from
    `H4_generative_open_set` (Stage 3b) so closed-option firewall open-set results are
    never conflated with generative open-set results; (5) Atomic JSON checkpointing,
    SHA-256 stage manifests, and `2400s` internal wall-clock guards across resumable GPU bursts.
  - *7 P1 Fixes:* (1) Live-verified late-2026 prior-art additions E21–E24 (`2611.30406`,
    `2610.34329`, `2606.02955`, `2611.22576`); (2) `openai/gsm8k` pinned to `"socratic"`
    for 100% SHA-256 parity with Phase 1 P04 `eval` splits; (3) Detached token-level
    cross-attention (`ver_mem_attn`) in `CrossCandidateVerifier` preserving
    $`\nabla_{\theta_{\text{prop}}}\mathcal{L}_{\text{ver}} \equiv 0`$ on PhraseTable
    $`K \ge |\mathcal{Y}|`$; (4) Deterministic paired bootstrap (`10,000` resamples, seed
    `20261204`) + Holm-Bonferroni FWER adjudication (`experiments/phase2/aggregate_results.py`);
    (5) Transparent GPU SKU and precision separation between `T4 NF4` PyTorch-SDPA parity
    and `L4 BF16` isolated `venv_vllm` ceilings; (6) Deterministic figure generation
    (`paper/figures/fig1..fig4.png`); (7) Strict programmatic number, PII, and GFM/LaTeX
    auditing (`experiments/phase2/verify_paper_numbers.py`).
- **Verified Remote Colab Runs Synced (`results/phase2/`):**
  - *Stage 0-Smoke (`Tesla T4`, `479.55s`):* `smoke_passed = True`; `MBPP` dedup
    `974 -> 903` clean (`71` removed); exact `7,615,616,512` Dream/Qwen parameter parity;
    `Dream LoRA r=16` peak VRAM `6.28 GB < 45 GB` gate; all 6 P04 eval SHA-256 hashes matched.
  - *Stage 0 Firewall (`Tesla T4`, `2472.32s`):* Detached token cross-attention lifted
    `phrasetable_sst2` `candid_firewall_k8` to `0.7257` (`+21.64 pp` over `phase1_diverse`
    `0.5093`, `R@8 = 1.0000`, `p = 9.999e-05`, `OS-CRC-1D` risk `0.0995`); closed
    `arc_challenge` reached `0.4888` (`+5.15 pp` over `k1_baseline` `0.4373`); **H1**
    honestly adjudicated as **KILLED** because `pt_acc_delta_vs_k1 = -0.0833` breached
    the pre-registered `-0.015` (`> 1.5 pp` drop vs. matched `K=1`) kill floor.
  - *Stage 1 Latency Parity & All 21 Rollouts (`H2 = KILLED`, `raw_p = 1.0`):* `T4 NF4`
    PyTorch-SDPA parity measured `tok256 T=4 = 26062.28 ms` vs. `Qwen2.5-7B 29259.13 ms`
    (`1.123x < 2.0x`) and `tok64 T=4 = 8357.49 ms` vs. `7805.01 ms` (`0.934x`); isolated
    `L4 BF16` `venv_vllm` ceiling measured `3778.08 ms` (`tok64`) / `14905.97 ms` (`tok256`).
    All `18/18` `Qwen2.5-7B-Instruct` BF16 AR Bo8 rollout JSONLs synced across 6/6 families
    x 3 seeds (`sst2` `0.9398/0.9387/0.9410`, `gsm8k` `0.9001/0.8924/0.8917`, `humaneval`
    `0.8810/0.8690/0.8810`, `cruxeval` `0.2850/0.2750/0.2825`, exact-string `arc_challenge`
    `0.0421/0.0421/0.0395`, `hellaswag` `0.0000`) plus 3 `Dream-7B + Fast-dLLM + D5P4`
    rollouts (`Tesla T4`, `1589.85s`, peak VRAM `9.662 GB`: `humaneval T=4` `0.2143`
    `[0.1322, 0.3174]`, `humaneval T=8` `0.2738` `[0.1821, 0.3820]` [+5.95 pp], `cruxeval
    T=8` `n=114` `0.0965` `[0.0492, 0.1661]`). Matched `n=198` `Dream-7B` `R@8` trailed
    `Qwen2.5-7B` AR Bo8 by `-0.3434` (`< -0.15` kill floor; `-60.71 pp` on `humaneval`,
    `-18.85 pp` vs. full `cruxeval s0`), cleanly falsifying **H2**.
  - *Stage 2a Reward-Masked `DQO` vs. `unmasked_grpo` RL & Stage 2b Strictly OOF 1-Token `GenRM` (`H3 = PARTIAL`, `raw_p = 0.0746`, `adj_p = 0.1492` across `m=4`):*
    `reward_masked_dqo` (`s0`, `NVIDIA L4` BF16, `379.37s`) completed `60/60` steps (`15`
    positive-reward updates) at `16.63 GB` peak VRAM (`< 45 GB` gate) with
    `humaneval_rl_rows = 0` (`mbpp_rl = 707`, `mbpp_oof_ver = 200`,
    `mbpp_removed_dedup = 67`, `gsm8k_train_fit = 5973`, `cruxeval_train_fit_rl = 180`),
    lifting `R@8` `0.1500 -> 0.2000` (`+0.0500`, peak rolling-20 `0.4000` steps `20–39`),
    `pass@1` `0.0437 -> 0.0563`, and `mean_entropy_last20 = 0.9108`
    (`entropy_collapsed = false`). The matched `unmasked_grpo` control (`s0`, `Tesla T4`
    NF4 4-bit, `732.40s`, `10.50 GB` peak VRAM, same zero-leakage pool; hardware/precision
    separation noted) completed `60/60` steps (`10` updates), moving `R@8` `0.1000 -> 0.1500`
    (`+0.0500`, trailing DQO by `-5.0 pp` in final 20 steps), `pass@1` `0.0375 -> 0.0250`
    (`-1.25 pp`), and `mean_entropy_last20 = 1.0462` (`entropy_collapsed = false`). Stage 2b
    OOF 1-Token `GenRM` (`Tesla T4`, `1691.72s`, `13.14 GB` peak VRAM) generated `129`
    strictly OOF rollouts with `natural_oof_miss_rate = 0.5349` (solving Phase 1 Zero-Miss
    collapse without synthetic miss injection), trained `genrm_lora_s0` on `344` balanced
    OOF pairs (`genrm_k8_batch_p50_ms = 2164.18 ms`), and scored `n = 31 / 84` HumanEval
    `Dream-7B T=8` items before its `1750s` wall-clock guard: `top1_genrm = 0.1935`
    `[0.0745, 0.3747]` vs. `top1_maj = 0.0968` (`+9.68 pp`, paired bootstrap `raw_p = 0.0746`,
    Holm-adjusted `0.1492` across `m=4`, `reject_null = false`) and `top1_conf = 0.1290`
    (`+6.45 pp`, `p = 0.1407`). Wall-clock truncation leaves H3 underpowered -> **PARTIAL**
    (not PASS); full 282-item GenRM eval remains future GPU scope.
  - *Stage 3a Firewall Matrix (`NVIDIA A100-SXM4-40GB`, `1736.82s`):* `24/36` cells synced
    covering all 6/6 families (including `10,034`-row `hellaswag` and `1,311`-row `gsm8k`),
    achieving a **6/6 (100%) Top-1 ECE win rate** for `candid_firewall` over `wo_stop_grad`
    and `H4_firewall_open_set` `mean_marg_risk = 0.0990 <= 0.10`, `+17.91 pp` answer-rate
    gain over 1D MaxProb, `5/6` Holm-Bonferroni rejected, Fisher `p = 4.76e-13` (Holm-adj.
    `1.90e-12` across `m=4` measured hypotheses; H1 `adj_p = 3.000e-04`, H3 `adj_p = 0.1492`,
    H2 `adj_p = 1.0000`), while candidly adjudicating **`H4_firewall_open_set = KILLED`**
    under the strict `> 2 SE` large-cal kill gate because `hellaswag` (`cal = train[4500:5000]`
    vs. `eval = val[8:10042]`) introduces a non-exchangeable split/domain shift (zero-shot
    unseen validation activity domains + separate distractor pools) causing `s2` (`0.3412`
    acc, `0.3001` risk) and pooled `hellaswag` (`0.1463`, `[0.1423, 0.1503]`) to breach
    `alpha + 2 SE` despite passing on all exchangeable splits (`sst2`/`gsm8k`/`humaneval <= 0.10`
    and `hellaswag s0/s1 <= 0.10`).
- **2 Remaining Live Colab Runs:** `stage3a_remaining_12_cells` and `stage3c_deberta_nli`
  (with full 282-item GenRM evaluation and `H4_generative_open_set` tracked as future/pending
  GPU scope; `stage2_grpo/` and `stage2_genrm/` synced and Figure 5 updated to overlay
  both `reward_masked_dqo` and `unmasked_grpo`).

### 2026-11-05: establish a maintenance entrypoint

Added this journal and its README link to separate the current code-review state
from the October research snapshot. Existing research documents, code, tests and
result files are unchanged. Checked the current main tree, all listed branches
and PRs #2–#7; no competing journal branch was present. Documentation validation
checks paths and the two-file scope only. No application tests, model runs,
dataset downloads or research regeneration were performed for this entry.
