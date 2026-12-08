"""Stage 1b & Stage 3c (venv_vllm): Qwen2.5-7B-Instruct vLLM Production Ceiling & AR Bo8 Rollouts.

Runs strictly inside isolated ``venv_vllm`` (v2.1 Spec P0-2 — NEVER touches venv_dream!).
Produces:
  1. Honest H100/A100 vLLM production AR Best-of-8 latency ceiling (bs=1 & bs=32,
     identical max_new_tokens in {64, 256}) reported transparently alongside PyTorch-SDPA parity.
  2. Exact parameter-matched (7,615,616,512 BF16 params) Qwen2.5-7B-Instruct AR K=1 &
     Best-of-8 rollouts across all 6 families x 3 seeds on identical splits & prompts!
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from candid.stats import clopper_pearson_ci
from experiments.phase2.config import MAX_NEW_TOKENS, MODELS
from experiments.phase2.manifest_utils import (
    WallClockGuard,
    atomic_write_json,
    write_stage_manifest,
)
from experiments.phase2.prompts import (
    build_user_prompt,
    format_chat_prompt,
    majority_vote_index,
    verify_candidate_exact,
)
from experiments.phase2.splits import load_family_splits


def run_vllm_latency_ceiling(
    llm,
    tokenizer,
    outdir: Path,
    *,
    precision: str | None = None,
) -> Dict[str, Any]:
    import torch
    from vllm import SamplingParams

    sample_prompt = format_chat_prompt(
        tokenizer,
        "Solve the math problem step by step and end with #### <number>:\n"
        "A train travels 120 miles in 2 hours and then 180 miles in 3 hours. "
        "What is its average speed in miles per hour?",
    )
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    prec = precision or (
        "bfloat16" if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else "float16"
    )
    res: Dict[str, Any] = {
        "gpu_name": gpu_name,
        "precision": prec,
    }
    for max_tok in (64, 256):
        sp = SamplingParams(
            n=8,
            temperature=0.7,
            top_p=0.95,
            max_tokens=max_tok,
            min_tokens=max_tok,
            ignore_eos=True,
            seed=42,
        )
        # Warmup
        llm.generate([sample_prompt], sp, use_tqdm=False)
        t_bs1 = []
        for it in range(8):
            sp.seed = 100 + it
            t0 = time.perf_counter()
            llm.generate([sample_prompt], sp, use_tqdm=False)
            t_bs1.append((time.perf_counter() - t0) * 1000.0)

        t_bs4 = []
        for it in range(5):
            sp.seed = 200 + it
            t0 = time.perf_counter()
            llm.generate([sample_prompt] * 4, sp, use_tqdm=False)  # 4 queries x 8 = 32 seqs
            t_bs4.append((time.perf_counter() - t0) * 1000.0)

        res[f"tok{max_tok}"] = {
            "max_new_tokens": max_tok,
            "bs1_bo8_p50_ms": round(float(np.percentile(t_bs1, 50)), 2),
            "bs1_bo8_p95_ms": round(float(np.percentile(t_bs1, 95)), 2),
            "bs32_total_p50_ms": round(float(np.percentile(t_bs4, 50)), 2),
            "bs32_per_query_bo8_ms": round(float(np.percentile(t_bs4, 50)) / 4.0, 2),
        }
        print(f"[vllm:latency] tok{max_tok}: bs1_p50={res[f'tok{max_tok}']['bs1_bo8_p50_ms']}ms", flush=True)

    atomic_write_json(outdir / "latency_ceiling_vllm.json", res)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--run-latency", action="store_true")
    ap.add_argument("--families", default="gsm8k,cruxeval,humaneval,sst2,arc_challenge,hellaswag")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--split-role", default="eval")
    ap.add_argument("--n-candidates", type=int, default=8)
    args = ap.parse_args()

    guard = WallClockGuard(1750.0)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    import torch
    from vllm import LLM, SamplingParams

    q_spec = MODELS["qwen25_7b"]
    dtype_str = "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
    llm = LLM(
        model=q_spec.repo_id,
        revision=q_spec.revision,
        dtype=dtype_str,
        enable_prefix_caching=True,
        gpu_memory_utilization=0.88,
        max_model_len=2048,
    )
    tokenizer = llm.get_tokenizer()

    payload: Dict[str, Any] = {"model": q_spec.repo_id, "revision": q_spec.revision}
    if args.run_latency:
        payload["vllm_latency_ceiling"] = run_vllm_latency_ceiling(
            llm, tokenizer, outdir, precision=dtype_str
        )

    families = [f.strip() for f in args.families.split(",") if f.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    split_roles = [r.strip() for r in args.split_role.split(",") if r.strip()]
    role_tag = "_".join(split_roles)
    rollout_summary: Dict[str, Any] = {}

    for role in split_roles:
      for fam in families:
        if guard.should_stop(120.0):
            break
        sp_data = load_family_splits(fam)
        rows = sp_data[role]
        if fam == "hellaswag" and role == "eval" and "eval_open_gen_indices" in sp_data:
            rows = [rows[i] for i in sp_data["eval_open_gen_indices"]]
        max_tok = MAX_NEW_TOKENS[fam]
        prompts = [format_chat_prompt(tokenizer, build_user_prompt(fam, r, closed_options=False)) for r in rows]

        for seed in seeds:
            if guard.should_stop(90.0):
                break
            jl_path = outdir / f"qwen25_vllm_{fam}_{role}_s{seed}.jsonl"
            if jl_path.is_file() and sum(1 for _ in jl_path.open(encoding="utf-8")) == len(rows):
                recs = [json.loads(ln) for ln in jl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            else:
                t0 = time.perf_counter()
                sp_bo8 = SamplingParams(
                    n=args.n_candidates,
                    temperature=0.7,
                    top_p=0.95,
                    max_tokens=max_tok,
                    logprobs=1,
                    seed=seed * 1000 + 7,
                )
                outputs = llm.generate(prompts, sp_bo8, use_tqdm=False)
                wall_s = time.perf_counter() - t0
                recs = []
                with open(jl_path, "w", encoding="utf-8") as f:
                    for row, out in zip(rows, outputs):
                        raw_texts = [o.text for o in out.outputs]
                        confs = [
                            float(o.cumulative_logprob) / max(len(o.token_ids), 1)
                            for o in out.outputs
                        ]
                        flags, exts = [], []
                        for txt in raw_texts:
                            ok, ext = verify_candidate_exact(fam, row, txt)
                            flags.append(bool(ok))
                            exts.append(ext)
                        c_idx = int(np.argmax(confs))
                        m_idx = majority_vote_index(exts)
                        rec = {
                            "sid": str(row["sid"]),
                            "family": fam,
                            "gold": row["gold"],
                            "raw_candidates": raw_texts,
                            "extracted": exts,
                            "correct_flags": flags,
                            "mean_log_conf": [round(c, 4) for c in confs],
                            "hit_at_8": bool(any(flags)),
                            "hit_at_1_k0": bool(flags[0]),
                            "hit_at_1_conf": bool(flags[c_idx]),
                            "hit_at_1_maj": bool(flags[m_idx]),
                            "unique_extracted": len(set(exts)),
                        }
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        recs.append(rec)
                print(f"[vllm:{fam}:{role} s{seed}] generated {len(recs)}x{args.n_candidates} in {wall_s:.1f}s", flush=True)

            n = len(recs)
            r8_k = sum(int(r["hit_at_8"]) for r in recs)
            k0_k = sum(int(r["hit_at_1_k0"]) for r in recs)
            c1_k = sum(int(r["hit_at_1_conf"]) for r in recs)
            m1_k = sum(int(r["hit_at_1_maj"]) for r in recs)
            key = f"{fam}_s{seed}" if len(split_roles) == 1 else f"{fam}_{role}_s{seed}"
            rollout_summary[key] = {
                "family": fam,
                "split_role": role,
                "seed": seed,
                "n": n,
                "R@8": round(r8_k / n, 4),
                "R@8_ci95": [round(x, 4) for x in clopper_pearson_ci(r8_k, n)],
                "pass@1_sample0": round(k0_k / n, 4),
                "top1_conf": round(c1_k / n, 4),
                "top1_maj": round(m1_k / n, 4),
                "mean_unique": round(float(np.mean([r["unique_extracted"] for r in recs])), 3),
            }
            print(
                f"  [vllm:{fam}:{role} s{seed}] R@8={r8_k/n:.4f} pass@1={k0_k/n:.4f} "
                f"conf@1={c1_k/n:.4f} maj@1={m1_k/n:.4f}",
                flush=True,
            )

    payload["rollouts"] = rollout_summary
    atomic_write_json(outdir / f"qwen25_vllm_{role_tag}_summary.json", payload)
    write_stage_manifest(outdir, stage=f"vllm_qwen25_{role_tag}", extra=payload, wall_seconds=guard.elapsed())
    print(f"[stage1_vllm] DONE in {guard.elapsed():.1f}s", flush=True)


if __name__ == "__main__":
    main()
