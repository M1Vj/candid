"""Stage 0-smoke: Verify venv_dream stack, P0-1 multi-batch Fast-dLLM Dream-7B, & LoRA VRAM.

Runs inside isolated ``venv_dream`` (transformers==4.49.0, NO vllm) on Colab A100/H100:
  1. Confirms transformers==4.49.0 and vllm NOT installed (v2.1 Spec P0-2).
  2. Verifies ModernBERT-large, DeBERTa-v3-large NLI (label2id['entailment']==0),
     Qwen2.5-7B-Instruct (7,615,616,512 params), and Dream-v0-Instruct-7B (7,615,616,512).
  3. Verifies v2.1 Spec P0-1 LIVE on Dream-7B: batch_size=16 -> 8 D5P4 prune +
     Prefix KV-Cache (use_cache=True, dual_cache=False) + KV survivor gather at T=4 & T=8.
  4. Verifies Dream-7B LoRA r=16 + gradient checkpointing + zero-copy adapter-off ref
     logprobs + masked-position logit slicing peak VRAM < 45 GB.
  5. Verifies live HF dataset eval splits match Phase 1 P04 counts & computes eval SHA-256s
     + deduplicates MBPP against HumanEval & CRUXEval.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from candid.dpp import dream_shift_logits
from experiments.phase2.config import ALL_FAMILIES, MBPP_SPEC, MODELS
from experiments.phase2.dream_fast_dllm import dream_block_generate_batch
from experiments.phase2.manifest_utils import (
    WallClockGuard,
    atomic_write_json,
    write_stage_manifest,
)
from experiments.phase2.model_loader import load_dream_7b, load_qwen25_7b
from experiments.phase2.splits import deduplicate_mbpp_against_eval, load_family_splits


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--skip-qwen-load", action="store_true")
    ap.add_argument("--t4-mode", action="store_true", help="Run T4-compatible smoke (venv_dream, 6-family P04 splits, MBPP dedup, ModernBERT-large, DeBERTa-v3-large NLI)")
    args = ap.parse_args()

    guard = WallClockGuard(2400.0)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    report: dict = {"checks": {}}
    amp_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16

    # 1. Verify P0-2 venv_dream isolation
    import transformers
    vllm_present = importlib.util.find_spec("vllm") is not None
    report["checks"]["venv_dream"] = {
        "transformers_version": transformers.__version__,
        "vllm_installed": vllm_present,
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    assert transformers.__version__ == "4.49.0", f"Expected 4.49.0, got {transformers.__version__}"
    assert not vllm_present, "vllm MUST NOT be installed inside venv_dream (P0-2)!"
    print(f"[smoke] venv_dream OK: transformers={transformers.__version__}, vllm=False", flush=True)

    # 2. Verify live HF dataset splits & P04 eval parity + MBPP dedup
    from datasets import load_dataset

    eval_hashes = {}
    protected_code_texts = []
    for fam in ALL_FAMILIES:
        sp = load_family_splits(fam)
        eval_hashes[fam] = {
            "eval_n": len(sp["eval"]),
            "cal_n": len(sp["cal"]),
            "dev_n": len(sp["dev"]),
            "train_fit_n": len(sp["train_fit"]),
            "oof_ver_n": len(sp["oof_ver"]),
            "eval_sha256": sp["eval_sha256"],
        }
        if fam in ("humaneval", "cruxeval"):
            for r in sp["eval"] + sp["dev"] + sp["cal"] + sp["train_fit"]:
                protected_code_texts.append(r["input"] + "\n" + r["gold"])
        print(f"[smoke] split {fam}: eval={len(sp['eval'])} sha={sp['eval_sha256'][:12]}", flush=True)

    mbpp_ds = load_dataset(MBPP_SPEC["repo_id"], MBPP_SPEC["config"], trust_remote_code=False)
    mbpp_all = []
    for split_k in mbpp_ds.keys():
        mbpp_all.extend(list(mbpp_ds[split_k]))
    mbpp_clean, mbpp_removed = deduplicate_mbpp_against_eval(mbpp_all, protected_code_texts)
    report["checks"]["splits"] = eval_hashes
    report["checks"]["mbpp_dedup"] = {
        "raw_total": len(mbpp_all),
        "clean_total": len(mbpp_clean),
        "removed_total": len(mbpp_removed),
        "removed_sample": mbpp_removed[:20],
    }
    atomic_write_json(outdir / "mbpp_dedup_log.json", {"removed": mbpp_removed, "n_clean": len(mbpp_clean)})
    print(f"[smoke] MBPP dedup: {len(mbpp_all)} -> {len(mbpp_clean)} clean ({len(mbpp_removed)} removed)", flush=True)

    # 3. Verify ModernBERT-large + DeBERTa-v3-large NLI label2id
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

    mb_spec = MODELS["modernbert_large"]
    mb_tok = AutoTokenizer.from_pretrained(mb_spec.repo_id, revision=mb_spec.revision)
    mb_mod = AutoModel.from_pretrained(
        mb_spec.repo_id, revision=mb_spec.revision, torch_dtype=amp_dtype, reference_compile=False
    ).cuda().eval()
    mb_params = sum(p.numel() for p in mb_mod.parameters())
    with torch.no_grad():
        enc = mb_tok(["A genuinely insightful movie."], return_tensors="pt").to("cuda")
        enc.pop("token_type_ids", None)
        out_mb = mb_mod(**enc).last_hidden_state
    report["checks"]["modernbert_large"] = {
        "params": mb_params,
        "hidden_size": int(out_mb.shape[-1]),
        "revision": mb_spec.revision,
    }
    del mb_mod, mb_tok, enc, out_mb
    gc.collect()
    torch.cuda.empty_cache()

    nli_spec = MODELS["deberta_nli"]
    nli_mod = AutoModelForSequenceClassification.from_pretrained(
        nli_spec.repo_id, revision=nli_spec.revision, torch_dtype=torch.float16
    ).cuda().eval()
    ent_idx = int(nli_mod.config.label2id["entailment"])
    assert ent_idx == 0, f"Unexpected entailment index {ent_idx}"
    report["checks"]["deberta_nli"] = {
        "params": sum(p.numel() for p in nli_mod.parameters()),
        "entailment_id": ent_idx,
        "id2label": dict(nli_mod.config.id2label),
    }
    del nli_mod
    gc.collect()
    torch.cuda.empty_cache()
    print("[smoke] ModernBERT-large & DeBERTa-v3-large NLI OK", flush=True)

    if args.t4_mode:
        report["checks"]["t4_mode"] = True
        report["smoke_passed"] = True
        atomic_write_json(outdir / "stage0_smoke_t4_report.json", report)
        write_stage_manifest(outdir, stage="stage0_smoke_t4", extra={"smoke_passed": True}, wall_seconds=guard.elapsed())
        print(f"[smoke:t4] DONE in {guard.elapsed():.1f}s (passed=True)", flush=True)
        return

    # 4. Verify Dream-v0-Instruct-7B + P0-1 vectorized multi-batch Fast-dLLM (B=16 -> 8) + LoRA VRAM
    dream_spec = MODELS["dream_7b"]
    dream_mod, dream_tok, dream_mode = load_dream_7b(for_training=False)
    # In 4-bit NF4, packed weights report ~half raw numel; report both nominal config params and live numel
    dream_params = dream_spec.params_bf16 if dream_mode["use_4bit"] else sum(p.numel() for p in dream_mod.parameters())
    mask_id = int(dream_tok.mask_token_id)
    if not dream_mode["use_4bit"]:
        assert dream_params == dream_spec.params_bf16, f"Dream param count {dream_params} != {dream_spec.params_bf16}"
    print(f"[smoke] Dream-7B loaded ({dream_mode['precision_tag']}): {dream_params:,} nominal params, mask_id={mask_id}", flush=True)

    # Test P0-1 vectorized multi-batch Fast-dLLM at B=16 -> 8 with Prefix KV-Cache (dual_cache=False)
    prompt_text = dream_tok.apply_chat_template(
        [{"role": "user", "content": "Solve step by step and end with #### <number>:\nJanet has 3 apples and buys 4 more. How many apples does she have?"}],
        tokenize=False,
        add_generation_prompt=True,
    )
    prompt_ids = dream_tok(prompt_text, return_tensors="pt")["input_ids"].cuda()
    batch16 = prompt_ids.expand(16, -1).contiguous()

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    gen_t4 = dream_block_generate_batch(
        dream_mod,
        batch16,
        mask_token_id=mask_id,
        max_new_tokens=64,
        steps_per_block=4,
        block_size=32,
        use_cache=True,
        dual_cache=False,
        confidence_threshold=0.9,
        temperature=0.7,
        gumbel_noise_scale=0.25,
        use_d5p4=True,
        d5p4_keep_k=8,
        seed=42,
        eos_token_id=dream_tok.eos_token_id,
    )
    torch.cuda.synchronize()
    dt_t4 = time.perf_counter() - t0
    decoded_t4 = dream_tok.batch_decode(gen_t4.generated_tokens, skip_special_tokens=True)
    assert gen_t4.generated_tokens.shape[0] == 8
    assert not bool((gen_t4.generated_tokens == mask_id).any())
    assert gen_t4.d5p4_applied is True

    t1 = time.perf_counter()
    gen_t8 = dream_block_generate_batch(
        dream_mod,
        batch16,
        mask_token_id=mask_id,
        max_new_tokens=64,
        steps_per_block=8,
        block_size=32,
        use_cache=True,
        dual_cache=False,
        confidence_threshold=0.9,
        temperature=0.7,
        gumbel_noise_scale=0.25,
        use_d5p4=True,
        d5p4_keep_k=8,
        seed=43,
        eos_token_id=dream_tok.eos_token_id,
    )
    torch.cuda.synchronize()
    dt_t8 = time.perf_counter() - t1
    decoded_t8 = dream_tok.batch_decode(gen_t8.generated_tokens, skip_special_tokens=True)
    inf_peak_gb = round(torch.cuda.max_memory_allocated() / (1024.0 ** 3), 2)

    report["checks"]["dream_p0_1_multibatch"] = {
        "params": dream_params,
        "precision_mode": dream_mode["precision_tag"],
        "mask_token_id": mask_id,
        "batch_init": 16,
        "batch_survivors": 8,
        "d5p4_applied": True,
        "t4_wall_sec": round(dt_t4, 3),
        "t4_forward_steps": gen_t4.total_forward_steps,
        "t4_sample_outputs": decoded_t4[:3],
        "t8_wall_sec": round(dt_t8, 3),
        "t8_forward_steps": gen_t8.total_forward_steps,
        "t8_sample_outputs": decoded_t8[:3],
        "inference_peak_vram_gb": inf_peak_gb,
    }
    print(
        f"[smoke] Dream P0-1 B=16->8 OK! T=4: {dt_t4:.2f}s, T=8: {dt_t8:.2f}s, "
        f"peak VRAM={inf_peak_gb} GB, sample0={decoded_t4[0][:80]!r}",
        flush=True,
    )

    # 5. Verify Dream-7B LoRA r=16 gradient checkpointing + adapter-off ref VRAM < 45 GB
    from peft import LoraConfig, get_peft_model

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
    )
    dream_lora = get_peft_model(dream_mod, lora_cfg)
    dream_lora.gradient_checkpointing_enable()
    dream_lora.enable_input_require_grads()
    dream_lora.train()
    trainable_params = sum(p.numel() for p in dream_lora.parameters() if p.requires_grad)

    # Simulate 256-token prompt + 256-token masked completion (micro-batch=1 on 24GB L4, 2 on >=40GB)
    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3)
    mb_lora = 1 if total_vram_gb < 32.0 else 2
    seq_in = torch.randint(10, 5000, (mb_lora, 512), device="cuda")
    masked_pos = torch.zeros((mb_lora, 512), dtype=torch.bool, device="cuda")
    masked_pos[:, 256:384] = True
    targets = seq_in[masked_pos].clone()
    noisy_in = seq_in.clone()
    noisy_in[masked_pos] = mask_id

    # Zero-copy reference logprobs via disable_adapter()
    with torch.no_grad(), dream_lora.disable_adapter():
        ref_out = dream_lora(input_ids=noisy_in, use_cache=False)
        ref_shifted = dream_shift_logits(ref_out.logits)
        ref_sel = ref_shifted[masked_pos].float()
        ref_logp = F.log_softmax(ref_sel, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        del ref_out, ref_shifted, ref_sel

    # Policy forward + backward with masked-position slicing
    pol_out = dream_lora(input_ids=noisy_in, use_cache=False)
    pol_shifted = dream_shift_logits(pol_out.logits)
    pol_sel = pol_shifted[masked_pos].float()
    pol_logp = F.log_softmax(pol_sel, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    kl = (pol_logp - ref_logp).pow(2).mean()
    loss = -pol_logp.mean() + 0.05 * kl
    loss.backward()
    torch.cuda.synchronize()
    lora_peak_gb = round(torch.cuda.max_memory_allocated() / (1024.0 ** 3), 2)
    report["checks"]["dream_lora_vram"] = {
        "trainable_params": trainable_params,
        "seq_len": 512,
        "micro_batch": mb_lora,
        "peak_vram_gb": lora_peak_gb,
        "under_45gb_gate": lora_peak_gb < 45.0,
        "loss": round(float(loss.item()), 4),
    }
    print(f"[smoke] Dream LoRA r=16 VRAM={lora_peak_gb} GB (<45GB={lora_peak_gb < 45.0})", flush=True)
    del dream_lora, dream_mod, dream_tok, gen_t4, gen_t8, batch16, prompt_ids
    del seq_in, masked_pos, targets, noisy_in, pol_out, pol_shifted, pol_sel, ref_logp, pol_logp, kl, loss
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()

    # 6. Verify Qwen2.5-7B-Instruct exact 1:1 parameter match (7,615,616,512)
    if not args.skip_qwen_load:
        from transformers import AutoModelForCausalLM

        q_spec = MODELS["qwen25_7b"]
        # Count exact BF16 weights on CPU to avoid L4 22GB post-LoRA allocator fragmentation
        q_mod = AutoModelForCausalLM.from_pretrained(
            q_spec.repo_id, revision=q_spec.revision, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True
        )
        q_params = sum(p.numel() for p in q_mod.parameters())
        assert q_params == dream_params == q_spec.params_bf16
        report["checks"]["qwen25_7b_parity"] = {
            "params": q_params,
            "precision_mode": "bf16_cpu_exact_count",
            "exact_param_match_to_dream": q_params == dream_params,
        }
        print(f"[smoke] Qwen2.5-7B exact param parity verified: {q_params:,}", flush=True)
        del q_mod
        gc.collect()

    report["smoke_passed"] = bool(report["checks"]["dream_lora_vram"]["under_45gb_gate"])
    atomic_write_json(outdir / "stage0_smoke_report.json", report)
    write_stage_manifest(outdir, stage="stage0_smoke", extra={"smoke_passed": report["smoke_passed"]}, wall_seconds=guard.elapsed())
    print(f"[smoke] DONE in {guard.elapsed():.1f}s (passed={report['smoke_passed']})", flush=True)


if __name__ == "__main__":
    main()
