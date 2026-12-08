"""Stage 1a/1b: Matched 7.62B Step-Count Bake-Off + Controlled H100 Latency Parity Harness.

Runs strictly inside ``venv_dream`` (transformers==4.49.0, NO vllm) on Colab H100/A100:
  - Part 1 (Latency Parity Harness): Exact PyTorch-SDPA parity on identical H100 GPU
    between ``Dream-v0-Instruct-7B`` + vectorized ``Fast-dLLM`` Prefix Cache + global
    block-level ``D5P4`` (16 -> 8 at block floor(0.5*num_blocks)) for T in {4, 8, 16}
    vs exact parameter-matched ``Qwen2.5-7B-Instruct`` AR Best-of-8 at bs=1 & bs=32
    using ``torch.cuda.Event`` p50/p95 timings and identical ``max_new_tokens``.
  - Part 2 (Bake-Off Rollouts): Resumable JSONL rollouts on ``gsm8k`` (400 pilot or full 1311),
    ``cruxeval`` (400), and ``humaneval`` (84), testing Hypothesis H2 and selecting winning T*.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from candid.stats import clopper_pearson_ci
from experiments.phase2.config import BLOCK_SIZE, MAX_NEW_TOKENS, MODELS
from experiments.phase2.dream_fast_dllm import dream_block_generate_batch
from experiments.phase2.manifest_utils import (
    WallClockGuard,
    atomic_write_json,
    write_stage_manifest,
)
from experiments.phase2.model_loader import load_dream_7b, load_qwen25_7b
from experiments.phase2.prompts import (
    build_user_prompt,
    format_chat_prompt,
    majority_vote_index,
    verify_candidate_exact,
)
from experiments.phase2.splits import load_family_splits


def _load_jsonl_index(path: Path) -> Dict[str, Dict[str, Any]]:
    done: Dict[str, Dict[str, Any]] = {}
    if not path.is_file():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        done[str(rec["sid"])] = rec
    return done


def _append_jsonl(path: Path, rec: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()


@torch.no_grad()
def run_latency_parity_harness(outdir: Path, n_warmup: int | None = None, n_iters: int | None = None) -> Dict[str, Any]:
    """Controlled PyTorch-vs-PyTorch latency parity harness (bs=1 & bs=32)."""
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3)
    if n_warmup is None:
        n_warmup = 1 if vram_gb < 20.0 else 2
    if n_iters is None:
        n_iters = 3 if vram_gb < 20.0 else 5
    n_bs32_iters = 2 if vram_gb < 20.0 else 3

    results: Dict[str, Any] = {
        "gpu_name": torch.cuda.get_device_name(0),
        "n_warmup": n_warmup,
        "n_iters": n_iters,
        "n_bs32_iters": n_bs32_iters,
        "dream_fast_dllm_d5p4": {},
        "qwen25_pytorch_sdpa_ar": {},
    }
    sample_prompt = (
        "Solve the math problem step by step and end with #### <number>:\n"
        "A train travels 120 miles in 2 hours and then 180 miles in 3 hours. "
        "What is its average speed in miles per hour?"
    )

    # 1. Dream-7B + vectorized Fast-dLLM Prefix Cache + D5P4
    d_mod, d_tok, d_mode = load_dream_7b(for_training=False)
    results["dream_precision_mode"] = d_mode["precision_tag"]
    mask_id = int(d_tok.mask_token_id)
    d_ids = d_tok(format_chat_prompt(d_tok, sample_prompt), return_tensors="pt")["input_ids"].cuda()

    for max_tok in (64, 256):
        for steps in (4, 8, 16):
            # bs=1 interactive (16 -> 8 D5P4 trajectories for 1 query)
            b16 = d_ids.expand(16, -1).contiguous()
            times_ms = []
            for it in range(n_warmup + n_iters):
                s_ev = torch.cuda.Event(enable_timing=True)
                e_ev = torch.cuda.Event(enable_timing=True)
                torch.cuda.synchronize()
                s_ev.record()
                out = dream_block_generate_batch(
                    d_mod,
                    b16,
                    mask_token_id=mask_id,
                    max_new_tokens=max_tok,
                    steps_per_block=steps,
                    block_size=BLOCK_SIZE,
                    use_cache=True,
                    dual_cache=False,
                    confidence_threshold=0.9,
                    temperature=0.7,
                    gumbel_noise_scale=0.25,
                    use_d5p4=True,
                    d5p4_keep_k=8,
                    seed=it,
                    eos_token_id=None,  # fixed max_new_tokens for fair latency parity!
                )
                e_ev.record()
                torch.cuda.synchronize()
                if it >= n_warmup:
                    times_ms.append(float(s_ev.elapsed_time(e_ev)))

            # bs=32 throughput (32 trajectories = 4 queries x 8 candidates in parallel)
            b32 = d_ids.expand(32, -1).contiguous()
            times32_ms = []
            for it in range(1 + n_bs32_iters):
                s_ev = torch.cuda.Event(enable_timing=True)
                e_ev = torch.cuda.Event(enable_timing=True)
                torch.cuda.synchronize()
                s_ev.record()
                dream_block_generate_batch(
                    d_mod,
                    b32,
                    mask_token_id=mask_id,
                    max_new_tokens=max_tok,
                    steps_per_block=steps,
                    block_size=BLOCK_SIZE,
                    use_cache=True,
                    dual_cache=False,
                    confidence_threshold=0.9,
                    temperature=0.7,
                    gumbel_noise_scale=0.25,
                    use_d5p4=False,
                    seed=it,
                    eos_token_id=None,
                )
                e_ev.record()
                torch.cuda.synchronize()
                if it >= 1:
                    times32_ms.append(float(s_ev.elapsed_time(e_ev)))

            key = f"tok{max_tok}_T{steps}"
            results["dream_fast_dllm_d5p4"][key] = {
                "max_new_tokens": max_tok,
                "steps_per_block": steps,
                "forward_steps_bs1": out.total_forward_steps,
                "bs1_bo8_p50_ms": round(float(np.percentile(times_ms, 50)), 2),
                "bs1_bo8_p95_ms": round(float(np.percentile(times_ms, 95)), 2),
                "bs32_p50_ms": round(float(np.percentile(times32_ms, 50)), 2),
                "bs32_per_query_bo8_ms": round(float(np.percentile(times32_ms, 50)) / 4.0, 2),
            }
            print(f"[latency:dream] {key}: bs1_p50={results['dream_fast_dllm_d5p4'][key]['bs1_bo8_p50_ms']}ms", flush=True)

    del d_mod, d_tok, d_ids, b16, b32, out
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()

    # 2. Qwen2.5-7B-Instruct PyTorch-SDPA AR Best-of-8 (exact engine & param parity!)
    q_mod, q_tok, q_mode = load_qwen25_7b()
    results["qwen_precision_mode"] = q_mode["precision_tag"]
    q_ids = q_tok(format_chat_prompt(q_tok, sample_prompt), return_tensors="pt")["input_ids"].cuda()

    for max_tok in (64, 256):
        # bs=1 Best-of-8 (8 parallel AR sequences)
        b8 = q_ids.expand(8, -1).contiguous()
        t_bs1 = []
        for it in range(n_warmup + n_iters):
            s_ev = torch.cuda.Event(enable_timing=True)
            e_ev = torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            s_ev.record()
            q_mod.generate(
                input_ids=b8,
                max_new_tokens=max_tok,
                min_new_tokens=max_tok,  # fixed max_new_tokens for fair latency parity!
                do_sample=True,
                temperature=0.7,
                top_p=0.95,
                use_cache=True,
                pad_token_id=q_tok.eos_token_id,
            )
            e_ev.record()
            torch.cuda.synchronize()
            if it >= n_warmup:
                t_bs1.append(float(s_ev.elapsed_time(e_ev)))

        # bs=32 throughput
        b32 = q_ids.expand(32, -1).contiguous()
        t_bs32 = []
        for it in range(1 + n_bs32_iters):
            s_ev = torch.cuda.Event(enable_timing=True)
            e_ev = torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            s_ev.record()
            q_mod.generate(
                input_ids=b32,
                max_new_tokens=max_tok,
                min_new_tokens=max_tok,
                do_sample=True,
                temperature=0.7,
                top_p=0.95,
                use_cache=True,
                pad_token_id=q_tok.eos_token_id,
            )
            e_ev.record()
            torch.cuda.synchronize()
            if it >= 1:
                t_bs32.append(float(s_ev.elapsed_time(e_ev)))

        results["qwen25_pytorch_sdpa_ar"][f"tok{max_tok}"] = {
            "max_new_tokens": max_tok,
            "bs1_bo8_p50_ms": round(float(np.percentile(t_bs1, 50)), 2),
            "bs1_bo8_p95_ms": round(float(np.percentile(t_bs1, 95)), 2),
            "bs32_p50_ms": round(float(np.percentile(t_bs32, 50)), 2),
            "bs32_per_query_bo8_ms": round(float(np.percentile(t_bs32, 50)) / 4.0, 2),
        }
        print(f"[latency:qwen_sdpa] tok{max_tok}: bs1_p50={results['qwen25_pytorch_sdpa_ar'][f'tok{max_tok}']['bs1_bo8_p50_ms']}ms", flush=True)

    # Compute exact speedups vs PyTorch-SDPA AR Best-of-8
    speedups = {}
    for key, d_rec in results["dream_fast_dllm_d5p4"].items():
        tok_k = f"tok{d_rec['max_new_tokens']}"
        ar_rec = results["qwen25_pytorch_sdpa_ar"][tok_k]
        speedups[key] = {
            "bs1_speedup_vs_pytorch_ar": round(ar_rec["bs1_bo8_p50_ms"] / max(d_rec["bs1_bo8_p50_ms"], 1e-6), 3),
            "bs32_speedup_vs_pytorch_ar": round(ar_rec["bs32_p50_ms"] / max(d_rec["bs32_p50_ms"], 1e-6), 3),
        }
    results["speedup_vs_pytorch_sdpa_ar"] = speedups
    atomic_write_json(outdir / "latency_parity_pytorch.json", results)
    del q_mod, q_tok
    gc.collect()
    torch.cuda.empty_cache()
    return results


@torch.no_grad()
def run_dream_rollouts(
    outdir: Path,
    families: List[str],
    steps_list: List[int],
    *,
    max_items_per_family: Dict[str, int],
    seed: int = 0,
    use_d5p4: bool = True,
    lora_path: str | None = None,
    split_role: str = "eval",
    tag: str = "dream_base",
    guard: WallClockGuard,
) -> Dict[str, Any]:
    """Generate resumable K=8 Dream-7B Fast-dLLM rollouts (with or without D5P4 / LoRA)."""
    from transformers import AutoModel, AutoTokenizer

    d_mod, d_tok, _ = load_dream_7b(for_training=False)
    if lora_path:
        from peft import PeftModel

        d_mod = PeftModel.from_pretrained(d_mod, lora_path).eval()
        print(f"[bakeoff] Loaded Dream LoRA from {lora_path}", flush=True)
    mask_id = int(d_tok.mask_token_id)

    summary: Dict[str, Any] = {}
    for fam in families:
        sp = load_family_splits(fam)
        rows = sp[split_role]
        if fam == "hellaswag" and split_role == "eval" and "eval_open_gen_indices" in sp:
            rows = [rows[i] for i in sp["eval_open_gen_indices"]]
        cap = max_items_per_family.get(fam, len(rows))
        rows = rows[:cap]
        max_tok = MAX_NEW_TOKENS[fam]

        for steps in steps_list:
            d5_tag = "d5p4" if use_d5p4 else "nod5p4"
            jl_path = outdir / f"{tag}_{fam}_{split_role}_T{steps}_{d5_tag}_s{seed}.jsonl"
            done_map = _load_jsonl_index(jl_path)
            print(f"[rollout] {jl_path.name}: {len(done_map)}/{len(rows)} already done", flush=True)

            for idx, row in enumerate(rows):
                sid = str(row["sid"])
                if sid in done_map:
                    continue
                if guard.should_stop(120.0):
                    print(f"[rollout] Wall-clock guard reached at {fam} idx={idx}; exiting cleanly!", flush=True)
                    break

                prompt = format_chat_prompt(d_tok, build_user_prompt(fam, row, closed_options=False))
                p_ids = d_tok(prompt, return_tensors="pt", truncation=True, max_length=1024)["input_ids"].cuda()
                k_candidates = 8
                d5p4_keep_k = k_candidates if use_d5p4 else None
                b_init = (2 * d5p4_keep_k) if (use_d5p4 and d5p4_keep_k is not None) else k_candidates
                batch_ids = p_ids.expand(b_init, -1).contiguous()

                t0 = time.perf_counter()
                out = dream_block_generate_batch(
                    d_mod,
                    batch_ids,
                    mask_token_id=mask_id,
                    max_new_tokens=max_tok,
                    steps_per_block=steps,
                    block_size=BLOCK_SIZE,
                    use_cache=True,
                    dual_cache=False,
                    confidence_threshold=0.9,
                    temperature=0.7,
                    gumbel_noise_scale=0.25,
                    use_d5p4=use_d5p4,
                    d5p4_keep_k=d5p4_keep_k,
                    seed=seed * 100_003 + idx,
                    eos_token_id=d_tok.eos_token_id,
                )
                wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                raw_texts = d_tok.batch_decode(out.generated_tokens, skip_special_tokens=True)
                expected_k = d5p4_keep_k if (use_d5p4 and d5p4_keep_k is not None) else k_candidates
                assert len(raw_texts) == expected_k, (
                    f"Expected {expected_k} candidates, got {len(raw_texts)}"
                )
                confs = out.mean_log_confidence.detach().cpu().tolist()

                correct_flags, extracted = [], []
                for txt in raw_texts:
                    ok, ext = verify_candidate_exact(fam, row, txt)
                    correct_flags.append(bool(ok))
                    extracted.append(ext)

                conf_top_idx = int(np.argmax(confs))
                maj_idx = majority_vote_index(extracted)
                rec = {
                    "sid": sid,
                    "family": fam,
                    "gold": row["gold"],
                    "raw_candidates": raw_texts,
                    "extracted": extracted,
                    "correct_flags": correct_flags,
                    "mean_log_conf": [round(float(c), 4) for c in confs],
                    "hit_at_8": bool(any(correct_flags)),
                    "hit_at_1_conf": bool(correct_flags[conf_top_idx]),
                    "hit_at_1_maj": bool(correct_flags[maj_idx]),
                    "unique_extracted": len(set(extracted)),
                    "wall_ms": wall_ms,
                }
                _append_jsonl(jl_path, rec)
                done_map[sid] = rec

                if (len(done_map) % 25) == 0:
                    recs = list(done_map.values())
                    r8 = float(np.mean([r["hit_at_8"] for r in recs]))
                    c1 = float(np.mean([r["hit_at_1_conf"] for r in recs]))
                    m1 = float(np.mean([r["hit_at_1_maj"] for r in recs]))
                    print(
                        f"  [{fam} T={steps} {d5_tag}] {len(done_map)}/{len(rows)}: "
                        f"R@8={r8:.3f} conf@1={c1:.3f} maj@1={m1:.3f} ({wall_ms:.0f}ms/q)",
                        flush=True,
                    )

            recs = [done_map[str(r["sid"])] for r in rows if str(r["sid"]) in done_map]
            if recs:
                n = len(recs)
                r8_k = sum(int(r["hit_at_8"]) for r in recs)
                c1_k = sum(int(r["hit_at_1_conf"]) for r in recs)
                m1_k = sum(int(r["hit_at_1_maj"]) for r in recs)
                key = f"{fam}_T{steps}_{d5_tag}_s{seed}"
                summary[key] = {
                    "family": fam,
                    "split": split_role,
                    "steps_per_block": steps,
                    "use_d5p4": use_d5p4,
                    "seed": seed,
                    "n_completed": n,
                    "n_target": len(rows),
                    "R@8": round(r8_k / n, 4),
                    "R@8_ci95": [round(x, 4) for x in clopper_pearson_ci(r8_k, n)],
                    "top1_conf": round(c1_k / n, 4),
                    "top1_maj": round(m1_k / n, 4),
                    "mean_unique": round(float(np.mean([r["unique_extracted"] for r in recs])), 3),
                    "mean_wall_ms": round(float(np.mean([r["wall_ms"] for r in recs])), 1),
                }
            if guard.should_stop(120.0):
                break
        if guard.should_stop(120.0):
            break

    del d_mod, d_tok
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    return summary


@torch.no_grad()
def run_qwen_pytorch_rollouts(
    outdir: Path,
    families: List[str],
    *,
    max_items_per_family: Dict[str, int],
    seed: int = 0,
    split_role: str = "eval",
    tag: str = "qwen25_ar",
    guard: WallClockGuard,
) -> Dict[str, Any]:
    """Generate resumable K=8 matched Qwen2.5-7B-Instruct AR rollouts in PyTorch-SDPA."""
    q_mod, q_tok, q_mode = load_qwen25_7b()
    summary: Dict[str, Any] = {}
    for fam in families:
        sp = load_family_splits(fam)
        rows = sp[split_role]
        if fam == "hellaswag" and split_role == "eval" and "eval_open_gen_indices" in sp:
            rows = [rows[i] for i in sp["eval_open_gen_indices"]]
        rows = rows[: max_items_per_family.get(fam, len(rows))]
        max_tok = MAX_NEW_TOKENS[fam]
        jl_path = outdir / f"{tag}_{fam}_{split_role}_s{seed}.jsonl"
        done_map = _load_jsonl_index(jl_path)
        print(f"[qwen_rollout] {jl_path.name} ({q_mode['precision_tag']}): {len(done_map)}/{len(rows)} done", flush=True)

        for idx, row in enumerate(rows):
            sid = str(row["sid"])
            if sid in done_map:
                continue
            if guard.should_stop(120.0):
                break
            prompt = format_chat_prompt(q_tok, build_user_prompt(fam, row, closed_options=False))
            p_ids = q_tok(prompt, return_tensors="pt", truncation=True, max_length=1024)["input_ids"].cuda()
            p_len = int(p_ids.shape[1])
            torch.manual_seed(seed * 100_003 + idx)
            t0 = time.perf_counter()
            gen_out = q_mod.generate(
                input_ids=p_ids.expand(8, -1).contiguous(),
                max_new_tokens=max_tok,
                do_sample=True,
                temperature=0.7,
                top_p=0.95,
                use_cache=True,
                pad_token_id=q_tok.eos_token_id,
                return_dict_in_generate=True,
                output_scores=True,
            )
            wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            gen_toks = gen_out.sequences[:, p_len:]
            raw_texts = q_tok.batch_decode(gen_toks, skip_special_tokens=True)
            expected_k = 8
            assert len(raw_texts) == expected_k, (
                f"Expected {expected_k} candidates, got {len(raw_texts)}"
            )
            # Compute mean token log-probability per candidate
            trans_scores = q_mod.compute_transition_scores(gen_out.sequences, gen_out.scores, normalize_logits=True)
            valid_m = (gen_toks != q_tok.eos_token_id).float()
            confs = ((trans_scores * valid_m).sum(dim=1) / valid_m.sum(dim=1).clamp_min(1.0)).cpu().tolist()

            flags, exts = [], []
            for txt in raw_texts:
                ok, ext = verify_candidate_exact(fam, row, txt)
                flags.append(bool(ok))
                exts.append(ext)
            c_idx = int(np.argmax(confs))
            m_idx = majority_vote_index(exts)
            rec = {
                "sid": sid,
                "family": fam,
                "gold": row["gold"],
                "raw_candidates": raw_texts,
                "extracted": exts,
                "correct_flags": flags,
                "mean_log_conf": [round(float(c), 4) for c in confs],
                "hit_at_8": bool(any(flags)),
                "hit_at_1_k0": bool(flags[0]),
                "hit_at_1_conf": bool(flags[c_idx]),
                "hit_at_1_maj": bool(flags[m_idx]),
                "unique_extracted": len(set(exts)),
                "wall_ms": wall_ms,
            }
            _append_jsonl(jl_path, rec)
            done_map[sid] = rec

        recs = [done_map[str(r["sid"])] for r in rows if str(r["sid"]) in done_map]
        if recs:
            n = len(recs)
            r8_k = sum(int(r["hit_at_8"]) for r in recs)
            c1_k = sum(int(r["hit_at_1_conf"]) for r in recs)
            m1_k = sum(int(r["hit_at_1_maj"]) for r in recs)
            summary[f"{fam}_s{seed}"] = {
                "family": fam,
                "precision_mode": q_mode["precision_tag"],
                "n_completed": n,
                "n_target": len(rows),
                "R@8": round(r8_k / n, 4),
                "R@8_ci95": [round(x, 4) for x in clopper_pearson_ci(r8_k, n)],
                "top1_conf": round(c1_k / n, 4),
                "top1_maj": round(m1_k / n, 4),
                "mean_wall_ms": round(float(np.mean([r["wall_ms"] for r in recs])), 1),
            }
        if guard.should_stop(120.0):
            break

    del q_mod, q_tok
    gc.collect()
    torch.cuda.empty_cache()
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--run-latency", action="store_true")
    ap.add_argument("--run-qwen-rollouts", action="store_true")
    ap.add_argument("--families", default="humaneval,cruxeval,gsm8k")
    ap.add_argument("--steps", default="4,8")
    ap.add_argument("--gsm8k-cap", type=int, default=400)
    ap.add_argument("--cruxeval-cap", type=int, default=400)
    ap.add_argument("--humaneval-cap", type=int, default=84)
    ap.add_argument("--hellaswag-cap", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-d5p4", action="store_true")
    ap.add_argument("--lora-path", default=None)
    ap.add_argument("--split-role", default="eval")
    ap.add_argument("--tag", default="dream_base")
    ap.add_argument("--wall-guard-sec", type=float, default=1750.0)
    args = ap.parse_args()

    # Leave generous margin inside 2700s Colab lease (especially when chained after stage0_smoke)
    guard = WallClockGuard(args.wall_guard_sec)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {}

    if args.run_latency:
        payload["latency_parity"] = run_latency_parity_harness(outdir)

    fams = [f.strip() for f in args.families.split(",") if f.strip()]
    steps_list = [int(s.strip()) for s in args.steps.split(",") if s.strip()]
    if fams and steps_list and not guard.should_stop(150.0):
        caps = {
            "gsm8k": args.gsm8k_cap,
            "cruxeval": args.cruxeval_cap,
            "humaneval": args.humaneval_cap,
            "hellaswag": args.hellaswag_cap,
        }
        if args.run_qwen_rollouts:
            payload["qwen_rollouts"] = run_qwen_pytorch_rollouts(
                outdir,
                fams,
                max_items_per_family=caps,
                seed=args.seed,
                split_role=args.split_role,
                tag=args.tag,
                guard=guard,
            )
        else:
            payload["rollouts"] = run_dream_rollouts(
                outdir,
                fams,
                steps_list,
                max_items_per_family=caps,
                seed=args.seed,
                use_d5p4=not args.no_d5p4,
                lora_path=args.lora_path,
                split_role=args.split_role,
                tag=args.tag,
                guard=guard,
            )

    atomic_write_json(outdir / f"summary_{args.tag}_s{args.seed}.json", payload)
    write_stage_manifest(outdir, stage=f"stage1_{args.tag}", extra=payload, wall_seconds=guard.elapsed())
    print(f"[stage1_bakeoff] DONE in {guard.elapsed():.1f}s", flush=True)


if __name__ == "__main__":
    main()
