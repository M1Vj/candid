# CANDID Phase 2 v2.1 — Pre-Registered Research Specification

- **Repository:** `candid` (`feat/candid-phase2`, strictly preserving all frozen Phase 1 artifacts & 450+11 baseline tests)
- **Date:** 2026-12-04 (v2.1 — incorporating all 4 v2.1 Spec P0-1/P0-2/P1-1/P1-2 engineering & statistical specifications)
- **Compute Cap:** `<= 270 CU` planned / `350 CU` hard cap across atomic `<= 40-min` resumable bursts (`--timeout 2700`, internal wall-clock guard `2400s`)

---

## 1. Pre-Registered Hypotheses & Confirmatory Statistics (v2.1 Spec P1-2)

All four confirmatory hypotheses (H1–H4) are tested across 3 seeds (`{0, 1, 2}`) with:
- **Exact Clopper-Pearson 95% confidence intervals** (`src/candid/stats.py:clopper_pearson_ci`).
- **Deterministic paired bootstrap** (`10,000` resamples, pinned seed `20261204`, `src/candid/stats.py:paired_bootstrap_test`).
- **Holm-Bonferroni FWER control** (`alpha_FWER = 0.05`, `src/candid/stats.py:holm_bonferroni`) across the confirmatory H1–H4 family.

| ID | Pre-Registered Hypothesis | Primary Threshold | Kill Criterion |
|---|---|---|---|
| **H1 (Paradox Resolution at $T=1$)** | Fixing D3–D7 (`OptionQueryModuleV2` + `aMCL` + `stop_gradient` firewall + `CrossCandidateVerifier` + trained Null-Slot $`\varnothing`$) on unfrozen `ModernBERT-large` eliminates the Recall-vs-Alignment Paradox cleanly when D1 is controlled. | Moving $`K=1 \to K=8`$ lifts `R@8` by `>= +15 pp` with Top-1 delta `>= -0.5 pp` (vs Phase 1 `-7.06 pp` SST-2 collapse); unfrozen `ModernBERT-large` $T=1$ reaches `>= 0.88` on `sst2`. | **KILLED** if $K=8$ collapses to `< 2.5` unique options, OR Top-1 drops `> 1.5 pp` vs matched $K=1$, OR unfrozen `ModernBERT-large` fails `>= 0.85` on `sst2`. |
| **H2 (Matched 7.62B Step-Count Frontier & Latency Parity)** | Vectorized multi-batch `Dream-v0-Instruct-7B` (`7,615,616,512` params) + `Fast-dLLM` Prefix Cache (`dual_cache=False`) + block-level `D5P4` ($`T \in \{4, 8\}`$) breaks D1/D2 across all 6 families and achieves `>= 2.0x` lower p50 latency than PyTorch-SDPA `Qwen2.5-7B-Instruct` (`7,615,616,512` params) AR Best-of-8 at `bs=1` (while transparently reporting isolated `venv_vllm` production AR ceiling). | `sst2 >= 0.90`; `arc_challenge` closed `>= 0.75` / open `R@8_sem >= 0.65`; `hellaswag` closed `>= 0.78` / open (`n=1500`) `R@8_sem >= 0.55`; `gsm8k` `R@8 >= 0.75` / top-1 `>= 0.68`; `cruxeval` `R@8 >= 0.55` / top-1 `>= 0.45`; `humaneval` `exec-R@8 >= 0.70` / top-1 `>= 0.52`; `>= 2.0x` PyTorch-SDPA speedup at `bs=1` for $`T \in \{4, 8\}`$. | **KILLED** if `Dream-7B + Fast-dLLM + D5P4` trails matched `Qwen2.5-7B` AR Bo8 by `> 15 pp` on `gsm8k`/`humaneval`, OR fails to beat PyTorch-SDPA AR Bo8 latency at `bs=1` (drop speed claim if latency fails while accuracy passes). |
| **H3 (Reward-Masked `DQO` + Strictly OOF `GenRM`)** | On simulation families (`gsm8k`, `cruxeval`, `humaneval`), Reward-Masked `DQO` LoRA (trained on `gsm8k train_fit` + deduplicated `MBPP-RL` + `cruxeval train_fit`, **0 HumanEval rows**) lifts `R@8`/`pass@8` without hurting `pass@1`, and strictly OOF shared-backbone 1-token `GenRM` beats majority vote. | `DQO` raises `pass@8`/`R@8` by `>= +6 pp` over unmasked GRPO/base with `pass@1` delta `>= -0.5 pp`; OOF 1-token `GenRM` beats majority vote by `>= +3 pp` Top-1 on `gsm8k` & `cruxeval` with `< 15%` latency overhead. | **KILLED** if RL collapses entropy within 150 steps OR OOF `GenRM` fails `>= +3 pp` over majority vote (retain Stage 1 `D5P4` + Verifier and report honest negative). |
| **H4 (Dual-Certified `OS-CRC-1D` & `OS-LTT`)** | Jointly trained Null-Slot ($`\varnothing`$) + `dev`-fitted $`\hat{M}(x)`$ + right-continuous strict-inequality `OS-CRC-1D` + exact-binomial `OS-LTT` yields calibrated open-set decisions across 6/6 families. | Top-1 ECE `<= 0.06` (eval) / `<= 0.08` (sim); miss AUROC `>= 0.75` when miss rate `>= 5%`; `OS-CRC-1D` `marginal_selective_risk <= alpha + 0.015` on 6/6 families; `>= +8 pp` higher answer rate vs 1D max-prob baseline at `alpha=0.10` on 4 large-cal families and on `cruxeval`/`humaneval` at `alpha in {0.10, 0.20}` ONLY (excluding `humaneval` `alpha=0.05` `k_max=0` boundary); `OS-LTT` `conditional_selective_risk <= alpha` on 4/4 large-cal families at `delta=0.10`. | **KILLED** if $`\hat{M}(x)`$ miss AUROC `< 0.65` on `gsm8k`/`cruxeval`, OR `OS-CRC-1D` violates `alpha` by `> 2 SE` on any large-cal family, OR `> 25%` excess abstention on high-recall `sst2`. |

---

## 2. Mandatory v2.1 Spec Engineering & Statistical Specifications (P0-1, P0-2, P1-1, P1-2)

1. **P0-1 — Vectorized Multi-Batch `Fast-dLLM` Dream-7B Wrapper & Global Block-Level `D5P4` Schedule:**
   - Upstream `NVlabs/Fast-dLLM/v1/dream/model/generation_utils_block.py:517-520` hardcodes batch index `0` only (`transfer_index[0, ...]`), hanging when `batch_size > 1`.
   - Implemented in `experiments/phase2/dream_fast_dllm.py`: vectorized per-row confidence thresholding across all rows `0..B-1`, suppressed `mask_token_id` logits, non-mutating Prefix KV-Cache cropping (`use_cache=True, dual_cache=False`, explicitly rejecting `dual_cache=True` due to `NVlabs/Fast-dLLM#66`), and exact KV-cache survivor gathering (`gather_past_key_values`) after `16 -> 8` pruning.
   - Exact `max_new_tokens` per family (`B_l = 32`): `sst2=32` (1 block, mid-block prune at `floor(0.5*T)`), `arc_challenge=64` (2 blocks, prune after block 0), `hellaswag=64` (2 blocks, prune after block 0), `gsm8k=256` (8 blocks, global prune after block 3 = `floor(0.5*8)`), `cruxeval=64` (2 blocks, prune after block 0), `humaneval=256` (8 blocks, global prune after block 3). Primary speed-frontier comparison uses `T in {4, 8}` steps/block (`T=16` reported transparently as high-step reference).
2. **P0-2 — Isolated Colab Environments (`venv_dream` vs `venv_vllm`):**
   - `venv_dream` pins `transformers==4.49.0` (avoiding `HKUNLP/Dream#83` on `transformers>=5.x`) and **NEVER** installs `vllm`. Runs `ModernBERT-large`, `Dream-v0-Instruct-7B`, `DeBERTa-v3-large` NLI, and `Qwen2.5-7B-Instruct` PyTorch-SDPA parity.
   - `venv_vllm` runs strictly in separate bursts for `Qwen2.5-7B-Instruct` vLLM latency ceiling (Stage 1) and Stage 3c Best-of-8 generation.
3. **P1-1 — Live-Verified Late-2026 Prior-Art Additions (Verified 2026-12-04):**
   - **E21 (`arXiv:2611.30406`, 2026-11-23):** *TAP: Policy Interfaces for Diffusion Language Models* — Evaluates selective-generation policy heads (answer/wait/clarify/refuse) on `Dream-7B` and `LLaDA-8B`. Contrasted with CANDID's parallel $K$-candidate self-generation + firewalled Cross-Candidate Verifier + Null-Slot $`\varnothing`$ + dual conformal certification.
   - **E22 (`arXiv:2610.34329`, 2026-10-25):** *SHIFT-JEV: Certified Abstention and Gain-Gated Continual Adaptation for LLM-Based Decision Models under Distribution Shift* — Uses LTT for certified abstention on closed-option `Jev/Kev` decision models under shift. Contrasted with CANDID's open-set self-generated option sets + combined `OS-CRC-1D` / `OS-LTT`.
   - **E23 (`arXiv:2606.02955`, 2026-06):** *Fast-dLLM++* — Late-2026 block-diffusion acceleration state of the art.
   - **E24 (`arXiv:2611.22576`, 2026-11):** *ReMaRL* — Late-2026 reinforcement learning for masked diffusion language models.
4. **P1-2 — Stage 3b Ablation Scope & Phase 1 P04 `gsm8k` `"socratic"` Parity:**
   - `experiments/phase2/config.py` pins `openai/gsm8k` config **`"socratic"`**, matching `experiments/p04/p04_n03_job.py:262`, ensuring 100% SHA-256 bit-identity on all 6 Phase 1 P04 `eval` splits (`sst2=864`, `arc_challenge=1164`, `hellaswag=10034`, `gsm8k=1311`, `cruxeval=400`, `humaneval=84`).
   - Stage 3b ablation matrix: `full_candid_d5_diff` (6 families × 3 seeds), `wo_d5p4` (6 families × 3 seeds), and `wo_dqo` (**simulation families `{gsm8k, cruxeval, humaneval}` × 3 seeds only**, where DQO RL is trained).
