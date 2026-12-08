"""Stage 2a: Execution-Verified Reward-Masked DQO LoRA Post-Training & Held-Out Eval on Dream-7B.

Runs strictly inside ``venv_dream`` (transformers==4.49.0, NO vllm) on Colab GPU:
  - Trains Proposer LoRA (r=16, ~40.37M params = 0.53%) with gradient checkpointing,
    enable_input_require_grads(), zero-copy reference logprobs via disable_adapter(),
    Dream 1-token logit shift, and masked-position logit slicing (< 35 GB peak VRAM).
  - Policy update uses Masked-Diffusion GRPO (single-mask): one independent random mask
    per rollout (not antithetic (m, 1-m) Coupled-GRPO pairs) with an unscaled squared
    log-ratio reference regularizer ``(pol_lp - ref_lp).pow(2).mean()`` (quadratic
    log-ratio surrogate, not the unbiased Schulman k3 KL estimator).
  - Training corpus: gsm8k train_fit (5,973) + AST/13-gram/token-deduped MBPP-RL (~750)
    + cruxeval train_fit[:180] (180). ZERO HumanEval rows ever enter RL!
  - Variants:
      * ``reward_masked_dqo`` (eta=0.25, gamma=2.0): log-det diversity bonus gated strictly
        by verified execution/exact reward r_k in {0, 1}.
      * ``unmasked_grpo`` (eta=0.0): matched Masked-Diffusion GRPO (single-mask) control
        for causal H3 attribution.
  - Enforces H3 entropy-collapse monitoring (reporting both ``mean_entropy_updated_steps``
    and ``mean_entropy_last20_steps``, plus ``n_updates_ge2_correct``) and supports clean
    held-out ``eval`` evaluation (``--eval-lora`` / ``--eval-only`` / ``--eval-families``)
    with strict K=8 generation and exact Clopper-Pearson 95% CIs.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from candid.dpp import dream_shift_logits, reward_masked_dqo_reward
from candid.stats import clopper_pearson_ci
from experiments.phase2.config import BLOCK_SIZE, MAX_NEW_TOKENS, MBPP_SPEC
from experiments.phase2.dream_fast_dllm import dream_block_generate_batch
from experiments.phase2.manifest_utils import (
    WallClockGuard,
    atomic_write_json,
    gpu_hardware_summary,
    write_stage_manifest,
)
from experiments.phase2.model_loader import load_dream_7b
from experiments.phase2.prompts import (
    build_user_prompt,
    format_chat_prompt,
    majority_vote_index,
    verify_candidate_exact,
)
from experiments.phase2.splits import deduplicate_mbpp_against_eval, load_family_splits


def _build_rl_pool() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Build strictly disjoint RL training pool (ZERO HumanEval rows) and OOF-Ver MBPP split."""
    from datasets import load_dataset

    gsm = load_family_splits("gsm8k")
    crux = load_family_splits("cruxeval")
    he = load_family_splits("humaneval")

    protected = [r["input"] + "\n" + r["gold"] for r in (he["eval"] + he["dev"] + he["cal"])]
    protected += [r["input"] + "\n" + r["gold"] for r in (crux["eval"] + crux["dev"] + crux["cal"])]

    mbpp_ds = load_dataset(MBPP_SPEC["repo_id"], MBPP_SPEC["config"], trust_remote_code=False)
    mbpp_all = []
    for k in mbpp_ds.keys():
        mbpp_all.extend(list(mbpp_ds[k]))
    mbpp_clean, mbpp_removed = deduplicate_mbpp_against_eval(mbpp_all, protected)

    # Split deduped MBPP deterministically: ~750 MBPP-RL, remainder (~200) MBPP-OOF-Ver
    n_rl = min(750, max(len(mbpp_clean) - 200, int(0.78 * len(mbpp_clean))))
    mbpp_rl = mbpp_clean[:n_rl]
    mbpp_oof = mbpp_clean[n_rl:]

    pool: List[Dict[str, Any]] = []
    for r in gsm["train_fit"]:
        pool.append({"family": "gsm8k", "row": r, "max_new_tokens": 192})
    for r in mbpp_rl:
        pool.append({"family": "mbpp", "row": r, "max_new_tokens": 192})
    # Disjoint partition of cruxeval train_fit (Audit P1-1): [:180] for RL, [180:] strictly for OOF-Ver
    crux_rl = crux["train_fit"][:180]
    for r in crux_rl:
        pool.append({"family": "cruxeval", "row": r, "max_new_tokens": 64})

    meta = {
        "gsm8k_train_fit": len(gsm["train_fit"]),
        "mbpp_rl": len(mbpp_rl),
        "mbpp_oof_ver": len(mbpp_oof),
        "mbpp_removed_dedup": len(mbpp_removed),
        "cruxeval_train_fit_rl": len(crux_rl),
        "cruxeval_oof_ver_reserved": len(crux["train_fit"]) - len(crux_rl),
        "humaneval_rl_rows": 0,  # Hard guarantee
    }
    return pool, mbpp_oof, meta


def _token_bag_embeddings(token_seqs: List[torch.Tensor], vocab_hash_dim: int = 256) -> torch.Tensor:
    """Fast deterministic token-bigram feature sketch (K, D) for DQO Gram similarity."""
    K = len(token_seqs)
    mat = torch.zeros((K, vocab_hash_dim), dtype=torch.float32)
    for k, seq in enumerate(token_seqs):
        toks = seq.detach().cpu().tolist()
        if not toks:
            mat[k, 0] = 1.0
            continue
        for i, t in enumerate(toks):
            mat[k, (t * 2654435761) % vocab_hash_dim] += 1.0
            if i + 1 < len(toks):
                bg = ((t * 31 + toks[i + 1]) * 2654435761) % vocab_hash_dim
                mat[k, bg] += 0.5
    return mat


@torch.no_grad()
def run_heldout_eval(
    model: Any,
    tok: Any,
    dream_mode: Dict[str, Any],
    outdir: Path,
    *,
    variant: str,
    seed: int,
    lora_label: str,
    eval_families: List[str],
    eval_limit: int,
    steps_per_block: int,
    use_d5p4: bool,
    guard: WallClockGuard,
) -> Dict[str, Any]:
    """Evaluate a Stage 2a LoRA adapter on held-out eval splits with strict K=8 generation."""
    model.eval()
    mask_id = int(tok.mask_token_id)
    eval_jsonl = outdir / f"stage2_eval_{variant}_s{seed}.jsonl"

    done_by_key: Dict[str, Dict[str, Any]] = {}
    if eval_jsonl.is_file():
        for ln in eval_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rec = json.loads(ln)
                done_by_key[f"{rec['family']}:{rec['sid']}"] = rec

    by_family: Dict[str, Any] = {}
    all_eval_recs: List[Dict[str, Any]] = []

    for fam in eval_families:
        sp = load_family_splits(fam)
        rows = list(sp["eval"])
        if fam == "hellaswag" and "eval_open_gen_indices" in sp:
            rows = [rows[i] for i in sp["eval_open_gen_indices"]]
        if eval_limit > 0:
            rows = rows[:eval_limit]
        max_tok = int(MAX_NEW_TOKENS[fam])
        b_init = 16 if use_d5p4 else 8

        n_already = sum(1 for r in rows if f"{fam}:{r['sid']}" in done_by_key)
        print(
            f"[stage2_eval:{variant}] {fam} eval: {n_already}/{len(rows)} already done "
            f"(K=8, T={steps_per_block}, d5p4={use_d5p4})",
            flush=True,
        )

        with open(eval_jsonl, "a", encoding="utf-8") as fout:
            for idx, row in enumerate(rows):
                sid = str(row["sid"])
                rkey = f"{fam}:{sid}"
                if rkey in done_by_key:
                    continue
                if guard.should_stop(90.0):
                    print(
                        f"[stage2_eval:{variant}] Wall-clock guard at {fam} idx={idx}; exiting cleanly!",
                        flush=True,
                    )
                    break

                prompt = format_chat_prompt(tok, build_user_prompt(fam, row, closed_options=False))
                p_ids = tok(prompt, return_tensors="pt", truncation=True, max_length=1024)["input_ids"].cuda()

                t0 = time.perf_counter()
                gen = dream_block_generate_batch(
                    model,
                    p_ids.expand(b_init, -1).contiguous(),
                    mask_token_id=mask_id,
                    max_new_tokens=max_tok,
                    steps_per_block=steps_per_block,
                    block_size=BLOCK_SIZE,
                    use_cache=True,
                    dual_cache=False,
                    confidence_threshold=0.9,
                    temperature=0.7,
                    gumbel_noise_scale=0.25,
                    use_d5p4=use_d5p4,
                    d5p4_keep_k=8 if use_d5p4 else None,
                    seed=seed * 100_003 + idx,
                    eos_token_id=tok.eos_token_id,
                )
                wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                raw_texts = tok.batch_decode(gen.generated_tokens, skip_special_tokens=True)
                assert len(raw_texts) == 8, (
                    f"Stage 2a held-out eval requires exact K=8 candidates, got {len(raw_texts)} "
                    f"for {fam} sid={sid}"
                )
                confs = gen.mean_log_confidence.detach().cpu().tolist()
                assert len(confs) == 8, f"Expected 8 confidences, got {len(confs)}"

                flags: List[bool] = []
                exts: List[str] = []
                for txt in raw_texts:
                    ok, ext = verify_candidate_exact(fam, row, txt)
                    flags.append(bool(ok))
                    exts.append(ext)

                conf_idx = int(np.argmax(confs))
                maj_idx = majority_vote_index(exts)
                rec = {
                    "sid": sid,
                    "family": fam,
                    "variant": variant,
                    "seed": seed,
                    "gold": row["gold"],
                    "raw_candidates": raw_texts,
                    "extracted": exts,
                    "correct_flags": flags,
                    "mean_log_conf": [round(float(c), 4) for c in confs],
                    "hit_at_8": bool(any(flags)),
                    "pass_at_1": round(float(np.mean(flags)), 4),
                    "hit_at_1_k0": bool(flags[0]),
                    "hit_at_1_conf": bool(flags[conf_idx]),
                    "hit_at_1_maj": bool(flags[maj_idx]),
                    "unique_extracted": len(set(exts)),
                    "wall_ms": wall_ms,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                done_by_key[rkey] = rec

        fam_recs = [done_by_key[f"{fam}:{r['sid']}"] for r in rows if f"{fam}:{r['sid']}" in done_by_key]
        if fam_recs:
            n_f = len(fam_recs)
            r8_k = sum(int(r["hit_at_8"]) for r in fam_recs)
            maj_k = sum(int(r["hit_at_1_maj"]) for r in fam_recs)
            conf_k = sum(int(r["hit_at_1_conf"]) for r in fam_recs)
            k0_k = sum(int(r.get("hit_at_1_k0", r["correct_flags"][0])) for r in fam_recs)
            pass1_mean = float(np.mean([float(np.mean(r["correct_flags"])) for r in fam_recs]))
            by_family[fam] = {
                "n_completed": n_f,
                "n_target": len(rows),
                "R@8": round(r8_k / n_f, 4),
                "R@8_ci95": [round(x, 4) for x in clopper_pearson_ci(r8_k, n_f)],
                "pass@1": round(pass1_mean, 4),
                "pass@1_k0": round(k0_k / n_f, 4),
                "pass@1_k0_ci95": [round(x, 4) for x in clopper_pearson_ci(k0_k, n_f)],
                "maj@1": round(maj_k / n_f, 4),
                "maj@1_ci95": [round(x, 4) for x in clopper_pearson_ci(maj_k, n_f)],
                "conf@1": round(conf_k / n_f, 4),
                "conf@1_ci95": [round(x, 4) for x in clopper_pearson_ci(conf_k, n_f)],
                "mean_unique": round(float(np.mean([r["unique_extracted"] for r in fam_recs])), 3),
                "mean_wall_ms": round(float(np.mean([r["wall_ms"] for r in fam_recs])), 1),
            }
            all_eval_recs.extend(fam_recs)

        if guard.should_stop(90.0):
            break

    overall: Dict[str, Any] = {}
    if all_eval_recs:
        n_all = len(all_eval_recs)
        r8_all = sum(int(r["hit_at_8"]) for r in all_eval_recs)
        maj_all = sum(int(r["hit_at_1_maj"]) for r in all_eval_recs)
        conf_all = sum(int(r["hit_at_1_conf"]) for r in all_eval_recs)
        k0_all = sum(int(r.get("hit_at_1_k0", r["correct_flags"][0])) for r in all_eval_recs)
        pass1_all = float(np.mean([float(np.mean(r["correct_flags"])) for r in all_eval_recs]))
        overall = {
            "n_completed": n_all,
            "R@8": round(r8_all / n_all, 4),
            "R@8_ci95": [round(x, 4) for x in clopper_pearson_ci(r8_all, n_all)],
            "pass@1": round(pass1_all, 4),
            "pass@1_k0": round(k0_all / n_all, 4),
            "pass@1_k0_ci95": [round(x, 4) for x in clopper_pearson_ci(k0_all, n_all)],
            "maj@1": round(maj_all / n_all, 4),
            "maj@1_ci95": [round(x, 4) for x in clopper_pearson_ci(maj_all, n_all)],
            "conf@1": round(conf_all / n_all, 4),
            "conf@1_ci95": [round(x, 4) for x in clopper_pearson_ci(conf_all, n_all)],
        }

    eval_summary = {
        "variant": variant,
        "seed": seed,
        "lora_dir": lora_label,
        "k_candidates": 8,
        "steps_per_block": steps_per_block,
        "use_d5p4": use_d5p4,
        "precision_mode": dream_mode["precision_tag"],
        "hardware": gpu_hardware_summary(),
        "eval_jsonl": eval_jsonl.name,
        "by_family": by_family,
        "overall": overall,
    }
    atomic_write_json(outdir / f"stage2_eval_{variant}_s{seed}_summary.json", eval_summary)
    print(f"[stage2_eval:{variant}] DONE: {overall}", flush=True)
    return eval_summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--variant", choices=["reward_masked_dqo", "unmasked_grpo"], default="reward_masked_dqo")
    ap.add_argument("--steps-per-block", type=int, default=8)
    ap.add_argument("--rl-steps", type=int, default=160)
    ap.add_argument("--k-rollouts", type=int, default=8)
    ap.add_argument("--eta", type=float, default=0.25)
    ap.add_argument("--gamma", type=float, default=2.0)
    ap.add_argument("--beta-kl", type=float, default=0.04)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--wall-guard-sec", type=float, default=1750.0)
    ap.add_argument("--eval-lora", default=None, help="Path to a trained Stage 2a LoRA adapter to evaluate")
    ap.add_argument("--eval-only", action="store_true", help="Skip RL training and run held-out eval only")
    ap.add_argument(
        "--eval-families",
        default="",
        help="Comma-separated held-out eval families (e.g. humaneval,cruxeval or humaneval,cruxeval,gsm8k)",
    )
    ap.add_argument("--eval-limit", type=int, default=100, help="Max held-out eval items per family (0 = all)")
    ap.add_argument("--eval-use-d5p4", action="store_true", help="Use 16->8 D5P4 during held-out eval (default: direct K=8)")
    args = ap.parse_args()

    guard = WallClockGuard(args.wall_guard_sec)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    lora_dir = outdir / f"lora_{args.variant}_s{args.seed}"
    eval_families = [f.strip() for f in args.eval_families.split(",") if f.strip()]

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    from peft import LoraConfig, PeftModel, get_peft_model

    if args.eval_only:
        eval_lora_path = Path(args.eval_lora) if args.eval_lora else lora_dir
        if not (eval_lora_path / "adapter_config.json").is_file():
            raise FileNotFoundError(
                f"Expected Stage 2a LoRA adapter_config.json under {eval_lora_path}"
            )
        if not eval_families:
            eval_families = ["humaneval", "cruxeval"]
        base_mod, tok, dream_mode = load_dream_7b(for_training=False)
        eval_model = PeftModel.from_pretrained(base_mod, str(eval_lora_path)).eval()
        if not dream_mode["use_4bit"]:
            eval_model = eval_model.cuda()
        print(
            f"[stage2_eval] Eval-only mode ({dream_mode['precision_tag']}): "
            f"loaded {eval_lora_path.name} for {eval_families}",
            flush=True,
        )
        eval_summary = run_heldout_eval(
            eval_model,
            tok,
            dream_mode,
            outdir,
            variant=args.variant,
            seed=args.seed,
            lora_label=eval_lora_path.name,
            eval_families=eval_families,
            eval_limit=args.eval_limit,
            steps_per_block=args.steps_per_block,
            use_d5p4=args.eval_use_d5p4,
            guard=guard,
        )
        write_stage_manifest(
            outdir,
            stage=f"stage2_eval_{args.variant}",
            extra=eval_summary,
            wall_seconds=guard.elapsed(),
        )
        print(f"[stage2_dqo] EVAL-ONLY DONE in {guard.elapsed():.1f}s", flush=True)
        return

    pool, _, pool_meta = _build_rl_pool()
    print(f"[stage2_dqo] Pool built: {pool_meta}", flush=True)

    base_mod, tok, dream_mode = load_dream_7b(for_training=True)
    mask_id = int(tok.mask_token_id)

    if (lora_dir / "adapter_config.json").is_file():
        model = PeftModel.from_pretrained(base_mod, str(lora_dir), is_trainable=True)
        print(f"[stage2_dqo] Resumed LoRA ({dream_mode['precision_tag']}) from {lora_dir}", flush=True)
    else:
        lora_cfg = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            bias="none",
        )
        model = get_peft_model(base_mod, lora_cfg)
    if not dream_mode["use_4bit"]:
        model = model.cuda()

    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01
    )

    log_path = outdir / f"train_log_{args.variant}_s{args.seed}.jsonl"
    all_recs: List[Dict[str, Any]] = []
    if log_path.is_file():
        for ln in log_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                all_recs.append(json.loads(ln))
    start_step = len(all_recs)

    # Balanced family sampling weights: 45% gsm8k, 35% mbpp, 20% cruxeval
    by_fam: Dict[str, List[Dict[str, Any]]] = {"gsm8k": [], "mbpp": [], "cruxeval": []}
    for item in pool:
        by_fam[item["family"]].append(item)
    fam_choices = ["gsm8k", "mbpp", "cruxeval"]
    fam_probs = [0.45, 0.35, 0.20]
    eff_eta = args.eta if args.variant == "reward_masked_dqo" else 0.0

    r8_hist = [float(r.get("R@8", 0.0)) for r in all_recs]
    p1_hist = [float(r.get("pass@1_mean", 0.0)) for r in all_recs]
    torch.cuda.reset_peak_memory_stats()

    for step in range(start_step, args.rl_steps):
        if guard.should_stop(150.0):
            print(f"[stage2_dqo] Wall-clock guard at step {step}; saving LoRA cleanly!", flush=True)
            break

        # Per-step deterministic RNG so resumes never replay earlier prompts (Audit P2-2)
        step_rng = np.random.default_rng(args.seed * 1009 + step * 37 + 7)
        fam = str(step_rng.choice(fam_choices, p=fam_probs))
        item = by_fam[fam][int(step_rng.integers(0, len(by_fam[fam])))]
        row = item["row"]
        max_tok = int(item["max_new_tokens"])

        prompt_str = format_chat_prompt(tok, build_user_prompt(fam, row, closed_options=False))
        p_ids = tok(prompt_str, return_tensors="pt", truncation=True, max_length=768)["input_ids"].cuda()
        prompt_len = int(p_ids.shape[1])

        # 1. Rollout K=8 candidates in eval mode
        model.eval()
        with torch.no_grad():
            gen = dream_block_generate_batch(
                model,
                p_ids.expand(args.k_rollouts, -1).contiguous(),
                mask_token_id=mask_id,
                max_new_tokens=max_tok,
                steps_per_block=args.steps_per_block,
                block_size=BLOCK_SIZE,
                use_cache=True,
                dual_cache=False,
                confidence_threshold=0.9,
                temperature=0.75,
                gumbel_noise_scale=0.25,
                use_d5p4=False,
                seed=args.seed * 100_000 + step,
                eos_token_id=tok.eos_token_id,
            )
        raw_texts = tok.batch_decode(gen.generated_tokens, skip_special_tokens=True)

        # 2. Execution / exact verification + Reward-Masked DQO credit assignment
        raw_r = []
        exts = []
        for txt in raw_texts:
            ok, ext = verify_candidate_exact(fam, row, txt)
            raw_r.append(1.0 if ok else 0.0)
            exts.append(ext)
        r_t = torch.tensor(raw_r, dtype=torch.float32)
        emb_t = _token_bag_embeddings([gen.generated_tokens[k] for k in range(args.k_rollouts)])
        dqo_out = reward_masked_dqo_reward(r_t, emb_t, eta=eff_eta, gamma=args.gamma)
        cand_r = dqo_out["candidate_rewards"]  # (K,)

        # Group-normalized advantages; skip backward if zero variance (all 0 or identical)
        r_std = float(cand_r.std().item())
        r8_val = float(any(x > 0.5 for x in raw_r))
        p1_val = float(np.mean(raw_r))
        r8_hist.append(r8_val)
        p1_hist.append(p1_val)

        mean_ent = 0.0
        loss_val = 0.0
        kl_val = 0.0
        updated = False

        if r_std > 1e-4:
            adv = ((cand_r - cand_r.mean()) / (r_std + 1e-4)).clamp(-3.0, 3.0)
            # 3. Masked-Diffusion GRPO (single-mask) policy update: single independent random
            #    mask per rollout (not antithetic (m, 1-m) Coupled-GRPO); micro-batch<=2 for <35GB VRAM.
            model.train()
            optimizer.zero_grad(set_to_none=True)
            full_seqs = gen.sequences  # (K, prompt_len + max_tok)
            comp_len = full_seqs.shape[1] - prompt_len
            mask_ratio = float(step_rng.uniform(0.20, 0.80))
            total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3)
            mb = 1 if total_vram_gb < 32.0 else 2
            n_mb = math.ceil(args.k_rollouts / mb)
            ent_acc, kl_acc, loss_acc = 0.0, 0.0, 0.0

            for st in range(0, args.k_rollouts, mb):
                ed = min(st + mb, args.k_rollouts)
                seq_mb = full_seqs[st:ed]
                adv_mb = adv[st:ed].cuda()
                B_mb = seq_mb.shape[0]
                m_mask = torch.zeros_like(seq_mb, dtype=torch.bool)
                rand_u = torch.rand((B_mb, comp_len), device="cuda")
                # Mask only active completion tokens up to first EOS inclusive (Audit P2-2)
                for bi in range(B_mb):
                    comp_row = seq_mb[bi, prompt_len:]
                    eos_hits = (comp_row == tok.eos_token_id).nonzero(as_tuple=False) if tok.eos_token_id is not None else []
                    active_end = int(eos_hits[0].item()) + 1 if len(eos_hits) > 0 else comp_len
                    m_mask[bi, prompt_len : prompt_len + active_end] = rand_u[bi, :active_end] < mask_ratio
                    if not bool(m_mask[bi, prompt_len : prompt_len + active_end].any()):
                        m_mask[bi, prompt_len] = True

                noisy = seq_mb.clone()
                noisy[m_mask] = mask_id
                targets = seq_mb[m_mask]
                # Map each masked position to its row's advantage
                row_ids = torch.arange(B_mb, device="cuda").unsqueeze(1).expand_as(m_mask)[m_mask]
                pos_adv = adv_mb[row_ids]

                with torch.no_grad(), model.disable_adapter():
                    ref_out = model(input_ids=noisy, use_cache=False)
                    ref_sh = dream_shift_logits(ref_out.logits)[m_mask].float()
                    ref_lp = F.log_softmax(ref_sh, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
                    del ref_out, ref_sh

                pol_out = model(input_ids=noisy, use_cache=False)
                pol_sh = dream_shift_logits(pol_out.logits)[m_mask].float()
                pol_lprobs = F.log_softmax(pol_sh, dim=-1)
                pol_lp = pol_lprobs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
                # Token entropy monitoring (H3 collapse guard)
                with torch.no_grad():
                    probs_m = pol_lprobs.exp()
                    ent_mb = -(probs_m * pol_lprobs).sum(dim=-1).mean().item()

                # Unscaled squared log-ratio reference regularizer (quadratic surrogate, not unbiased Schulman k3 KL)
                kl_mb = (pol_lp - ref_lp).pow(2).mean()
                pg_mb = -(pos_adv * pol_lp).mean()
                mb_loss = (pg_mb + args.beta_kl * kl_mb) / float(n_mb)
                mb_loss.backward()
                ent_acc += ent_mb / n_mb
                kl_acc += float(kl_mb.item()) / n_mb
                loss_acc += float(mb_loss.item())
                del pol_out, pol_sh, pol_lprobs, pol_lp, ref_lp, mb_loss

            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            optimizer.step()
            mean_ent = ent_acc
            kl_val = kl_acc
            loss_val = loss_acc
            updated = True

        n_correct = int(sum(1 for x in raw_r if x > 0.5))
        rec = {
            "step": step,
            "family": fam,
            "updated": updated,
            "n_correct": n_correct,
            "R@8": r8_val,
            "pass@1_mean": round(p1_val, 4),
            "logdet_bonus": round(float(dqo_out["logdet_bonus"].item()), 4),
            "unique_extracted": len(set(exts)),
            "entropy": round(mean_ent, 4),
            "kl": round(kl_val, 5),
            "loss": round(loss_val, 4),
        }
        all_recs.append(rec)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

        if (step + 1) % 10 == 0:
            peak_gb = round(torch.cuda.max_memory_allocated() / (1024.0 ** 3), 2)
            print(
                f"[stage2:{args.variant}] step {step+1}/{args.rl_steps} ({fam}): "
                f"R@8(last20)={np.mean(r8_hist[-20:]):.3f} p@1={np.mean(p1_hist[-20:]):.3f} "
                f"ent={mean_ent:.3f} kl={kl_val:.4f} vram={peak_gb}GB",
                flush=True,
            )
            model.save_pretrained(str(lora_dir))

    model.save_pretrained(str(lora_dir))
    peak_gb = round(torch.cuda.max_memory_allocated() / (1024.0 ** 3), 2)

    steps_completed = len(all_recs)
    updated_recs = [r for r in all_recs if r.get("updated")]
    updated_entropies = [float(r["entropy"]) for r in updated_recs]
    mean_ent_updated = round(float(np.mean(updated_entropies)), 4) if updated_entropies else 0.0
    last20_cutoff = max(0, steps_completed - 20)
    updated_last20 = [
        float(r["entropy"]) for r in updated_recs if int(r.get("step", -1)) >= last20_cutoff
    ]
    mean_ent_last20_steps = round(float(np.mean(updated_last20)), 4) if updated_last20 else None
    n_updates_ge2_correct = sum(
        1
        for r in updated_recs
        if int(r.get("n_correct", round(float(r.get("pass@1_mean", 0.0)) * args.k_rollouts))) >= 2
    )

    summary: Dict[str, Any] = {
        "variant": args.variant,
        "baseline_method": (
            "reward_masked_dqo_single_mask"
            if args.variant == "reward_masked_dqo"
            else "masked_diffusion_grpo_single_mask"
        ),
        "kl_regularizer": "squared_log_ratio_mean",
        "seed": args.seed,
        "precision_mode": dream_mode["precision_tag"],
        "hardware": gpu_hardware_summary(),
        "steps_completed": steps_completed,
        "n_updated_steps": len(updated_recs),
        "n_updates_ge2_correct": n_updates_ge2_correct,
        "pool_meta": pool_meta,
        "mean_R@8_first20": round(float(np.mean(r8_hist[:20])), 4) if r8_hist else 0.0,
        "mean_R@8_last20": round(float(np.mean(r8_hist[-20:])), 4) if r8_hist else 0.0,
        "mean_pass1_first20": round(float(np.mean(p1_hist[:20])), 4) if p1_hist else 0.0,
        "mean_pass1_last20": round(float(np.mean(p1_hist[-20:])), 4) if p1_hist else 0.0,
        "mean_entropy_updated_steps": mean_ent_updated,
        "mean_entropy_last20_steps": mean_ent_last20_steps,
        # Backward-compat alias equal to mean_entropy_updated_steps (explicitly documented above)
        "mean_entropy_last20": mean_ent_updated,
        "entropy_collapsed": bool(updated_entropies and float(np.mean(updated_entropies[-10:])) < 0.05),
        "peak_vram_gb": peak_gb,
        "lora_dir": str(lora_dir.name),
    }
    atomic_write_json(outdir / f"stage2_dqo_{args.variant}_s{args.seed}_summary.json", summary)

    # Optionally run held-out eval immediately after training if requested and wall-guard permits
    if eval_families and not guard.should_stop(150.0):
        eval_model = model
        eval_label = str(lora_dir.name)
        if args.eval_lora:
            eval_lora_path = Path(args.eval_lora)
            if (eval_lora_path / "adapter_config.json").is_file():
                del eval_model
                gc.collect()
                torch.cuda.empty_cache()
                b_ev, tok_ev, mode_ev = load_dream_7b(for_training=False)
                eval_model = PeftModel.from_pretrained(b_ev, str(eval_lora_path)).eval()
                tok = tok_ev
                dream_mode = mode_ev
                eval_label = eval_lora_path.name
        eval_summary = run_heldout_eval(
            eval_model,
            tok,
            dream_mode,
            outdir,
            variant=args.variant,
            seed=args.seed,
            lora_label=eval_label,
            eval_families=eval_families,
            eval_limit=args.eval_limit,
            steps_per_block=args.steps_per_block,
            use_d5p4=args.eval_use_d5p4,
            guard=guard,
        )
        summary["heldout_eval"] = eval_summary
        atomic_write_json(outdir / f"stage2_dqo_{args.variant}_s{args.seed}_summary.json", summary)

    write_stage_manifest(outdir, stage=f"stage2_{args.variant}", extra=summary, wall_seconds=guard.elapsed())
    print(f"[stage2_dqo] DONE in {guard.elapsed():.1f}s: {summary}", flush=True)


if __name__ == "__main__":
    main()
