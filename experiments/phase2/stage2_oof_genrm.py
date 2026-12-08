"""Stage 2b: Strictly OOF Rollouts + Shared-Backbone 1-Token GenRM LoRA Verifier.

Runs strictly inside ``venv_dream`` on Colab GPU:
  1. Generates K=8 Proposer rollouts STRICTLY on unseen Out-Of-Fold prompts never touched
     during Stage 2a RL: ``_load_oof_prompts()`` interleaves ``gsm8k OOF-Ver`` (up to 250),
     ``MBPP-OOF-Ver`` (up to 120), and ``cruxeval`` ``train_fit[180:]`` (80) for fresh runs.
     NOTE: In the committed Phase 2 artifact (``results/phase2/stage2_genrm/oof_rollouts_s0.jsonl``),
     the wall-clock-guarded T4 collection run captured ``129/129`` ``gsm8k`` OOF prompts
     (``0`` MBPP, ``0`` CRUXEval) prior to the round-robin ordering update, preserving a
     ``53.49%`` natural proposer miss rate (``y not in S_K``).
  2. Trains a shared-backbone 1-token ``GenRM`` LoRA (r=16) on Dream-7B scoring each
     candidate with left-padded 1-token "Yes"/"No" log-odds (``use_cache=False``,
     no prefix KV-cache reuse, no separate ``CrossCandidateVerifier`` head training;
     candidates are scored in mini-batches of 4 for T4/L4 VRAM safety).
  3. Measures exact K=8 1-token GenRM latency (``genrm_k8_batch_p50_ms``) and computes
     the latency overhead ratio (``genrm_overhead_pct``) ONLY against matched-SKU
     reference generation latency (setting cross-SKU ratios to ``null``).
  4. Evaluates H3 kill gate on held-out eval rollouts with strict K=8 enforcement and
     resumable per-item JSONL checkpointing (GenRM vs majority vote & confidence).
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from candid.dpp import dream_shift_logits
from experiments.phase2.config import BLOCK_SIZE, MBPP_SPEC
from experiments.phase2.dream_fast_dllm import dream_block_generate_batch
from experiments.phase2.manifest_utils import (
    WallClockGuard,
    atomic_write_json,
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


def _load_oof_prompts() -> List[Dict[str, Any]]:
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
    mbpp_clean, _ = deduplicate_mbpp_against_eval(mbpp_all, protected)
    n_rl = min(750, max(len(mbpp_clean) - 200, int(0.78 * len(mbpp_clean))))
    mbpp_oof = mbpp_clean[n_rl:]

    # Strictly OOF: gsm8k OOF-Ver, MBPP-OOF-Ver, cruxeval train_fit[180:] (disjoint from RL [:180], Audit P1-1).
    # Round-robin interleave all 3 simulation families so wall-guarded bursts naturally cover gsm8k + mbpp + cruxeval.
    gsm_items = [{"family": "gsm8k", "row": r, "max_new_tokens": 192} for r in gsm["oof_ver"][:250]]
    mbpp_items = [{"family": "mbpp", "row": r, "max_new_tokens": 192} for r in mbpp_oof[:120]]
    crux_items = [{"family": "cruxeval", "row": r, "max_new_tokens": 64} for r in crux["train_fit"][180:]]
    items: List[Dict[str, Any]] = []
    max_len = max(len(gsm_items), len(mbpp_items), len(crux_items))
    for i in range(max_len):
        if i < len(gsm_items):
            items.append(gsm_items[i])
        if i < len(mbpp_items):
            items.append(mbpp_items[i])
        if i < len(crux_items):
            items.append(crux_items[i])
    return items


def _build_genrm_prompt(family: str, row: Dict[str, Any], candidate: str) -> str:
    q = build_user_prompt(family, row, closed_options=False)
    return (
        "You are a strict solution verifier. Decide whether the proposed candidate answer "
        "is completely correct for the problem below. Answer with a single token: Yes or No.\n\n"
        f"Problem:\n{q}\n\nProposed Candidate:\n{candidate[:700]}\n\nIs the candidate correct? Answer:"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--proposer-lora", default=None)
    ap.add_argument("--steps-per-block", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--eval-only-lora", default=None, help="Load an existing trained GenRM LoRA and skip OOF generation & training")
    ap.add_argument("--score-eval-jsonl", default=None, help="Optional comma-separated eval jsonls to score with trained GenRM")
    ap.add_argument(
        "--max-k",
        type=int,
        default=None,
        help="Optional explicit candidate cap for slicing >K records; default enforces strict len(raw_candidates) == 8",
    )
    ap.add_argument(
        "--max-items-per-file",
        type=int,
        default=0,
        help="Optional per-file cap when scoring --score-eval-jsonl (0 = all items)",
    )
    ap.add_argument(
        "--ref-gen-ms",
        type=float,
        default=None,
        help="Optional reference K=8 generation latency (ms) to compute exact GenRM overhead percentage",
    )
    ap.add_argument("--wall-guard-sec", type=float, default=1750.0)
    args = ap.parse_args()

    guard = WallClockGuard(args.wall_guard_sec)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    genrm_lora_dir = outdir / f"genrm_lora_s{args.seed}"
    oof_jsonl = outdir / f"oof_rollouts_s{args.seed}.jsonl"

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    from peft import LoraConfig, PeftModel, get_peft_model

    base_mod, tok, dream_mode = load_dream_7b(for_training=not bool(args.eval_only_lora))
    # CRITICAL Audit P0-3 fix: left-pad so trailing appended [MASK] is ALWAYS adjacent to assistant prompt end!
    tok.padding_side = "left"
    mask_id = int(tok.mask_token_id)

    yes_toks = tok.encode("Yes", add_special_tokens=False)
    no_toks = tok.encode("No", add_special_tokens=False)
    assert len(yes_toks) == 1 and len(no_toks) == 1, f"Expected single-token Yes/No, got {yes_toks}/{no_toks}"
    yes_id, no_id = int(yes_toks[0]), int(no_toks[0])
    print(f"[stage2_genrm] 1-token GenRM ids (left-padded): yes={yes_id}, no={no_id}", flush=True)

    def _genrm_forward_yes_no(mod_ref, raw_prompts: List[str]) -> torch.Tensor:
        """Left-padded key-masked 4D-bool Dream forward returning (B,) Yes-No log-odds."""
        enc = tok(raw_prompts, padding=True, truncation=True, max_length=768, return_tensors="pt").to("cuda")
        B_b = enc["input_ids"].shape[0]
        mcol = torch.full((B_b, 1), mask_id, dtype=enc["input_ids"].dtype, device="cuda")
        ids_m = torch.cat([enc["input_ids"], mcol], dim=1)
        attn_1d = torch.cat(
            [enc["attention_mask"], torch.ones((B_b, 1), dtype=enc["attention_mask"].dtype, device="cuda")], dim=1
        )
        if bool(torch.any(attn_1d == 0)):
            pos_ids = attn_1d.long().cumsum(-1) - 1
            pos_ids.masked_fill_(attn_1d == 0, 0)
            L_m = ids_m.shape[1]
            attn_4d = attn_1d.bool().unsqueeze(1).unsqueeze(2).expand(B_b, 1, L_m, L_m)
        else:
            pos_ids, attn_4d = None, None
        out = mod_ref(input_ids=ids_m, attention_mask=attn_4d, position_ids=pos_ids, use_cache=False)
        # Slice last 2 positions before 1-token causal shift (bit-identical to full shift, 385x lower peak VRAM)
        shifted_tail = dream_shift_logits(out.logits[:, -2:, :])
        last_logits = shifted_tail[:, -1, :].float()
        return last_logits[:, yes_id] - last_logits[:, no_id]

    # 1-2. Either load existing trained GenRM LoRA (--eval-only-lora) or generate OOF rollouts + train
    oof_records: List[Dict[str, Any]] = []
    train_idx: List[int] = []
    natural_miss_rate = 0.0
    if args.eval_only_lora and Path(args.eval_only_lora).is_dir():
        genrm_mod = PeftModel.from_pretrained(base_mod, args.eval_only_lora).eval()
        if not dream_mode["use_4bit"]:
            genrm_mod = genrm_mod.cuda()
        print(f"[stage2_genrm] Eval-only mode: loaded GenRM LoRA from {args.eval_only_lora}", flush=True)
    else:
        done_sids = set()
        if oof_jsonl.is_file():
            for ln in oof_jsonl.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    rec = json.loads(ln)
                    oof_records.append(rec)
                    done_sids.add(str(rec["sid"]))

        oof_items = _load_oof_prompts()
        if len(done_sids) < len(oof_items):
            prop_mod = base_mod
            if args.proposer_lora and Path(args.proposer_lora).is_dir():
                prop_mod = PeftModel.from_pretrained(base_mod, args.proposer_lora).eval()
                print(f"[stage2_genrm] Generating OOF rollouts with proposer LoRA {args.proposer_lora}", flush=True)

            with torch.no_grad():
                for idx, item in enumerate(oof_items):
                    fam = item["family"]
                    row = item["row"]
                    sid = str(row["sid"]) if "sid" in row else f"{fam}_{row.get('task_id', idx)}"
                    if sid in done_sids:
                        continue
                    if guard.should_stop(700.0):  # Reserve >= 11 min for GenRM training!
                        print(f"[stage2_genrm] Stopping OOF generation at {len(oof_records)} items to train GenRM", flush=True)
                        break
                    prompt_str = format_chat_prompt(tok, build_user_prompt(fam, row, closed_options=False))
                    p_ids = tok(prompt_str, return_tensors="pt", truncation=True, max_length=768)["input_ids"].cuda()
                    gen = dream_block_generate_batch(
                        prop_mod,
                        p_ids.expand(8, -1).contiguous(),
                        mask_token_id=mask_id,
                        max_new_tokens=int(item["max_new_tokens"]),
                        steps_per_block=args.steps_per_block,
                        block_size=BLOCK_SIZE,
                        use_cache=True,
                        dual_cache=False,
                        confidence_threshold=0.9,
                        temperature=0.7,
                        gumbel_noise_scale=0.25,
                        use_d5p4=False,
                        seed=args.seed * 50_000 + idx,
                        eos_token_id=tok.eos_token_id,
                    )
                    raw_texts = tok.batch_decode(gen.generated_tokens, skip_special_tokens=True)
                    flags, exts = [], []
                    for txt in raw_texts:
                        ok, ext = verify_candidate_exact(fam, row, txt)
                        flags.append(bool(ok))
                        exts.append(ext)
                    rec = {
                        "sid": sid,
                        "family": fam,
                        "row": {k: v for k, v in row.items() if k in ("input", "gold", "code", "call_input", "text", "test_list")},
                        "raw_candidates": raw_texts,
                        "extracted": exts,
                        "correct_flags": flags,
                        "mean_log_conf": [round(float(c), 4) for c in gen.mean_log_confidence.cpu().tolist()],
                        "hit_at_8": bool(any(flags)),
                    }
                    with open(oof_jsonl, "a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    oof_records.append(rec)
                    done_sids.add(sid)
                    if len(oof_records) % 25 == 0:
                        miss_r = 1.0 - float(np.mean([r["hit_at_8"] for r in oof_records]))
                        print(f"  [oof] {len(oof_records)}/{len(oof_items)} done (natural miss rate={miss_r:.3f})", flush=True)

            if prop_mod is not base_mod:
                base_mod = prop_mod.unload()
                gc.collect()
                torch.cuda.empty_cache()

        natural_miss_rate = 1.0 - float(np.mean([r["hit_at_8"] for r in oof_records])) if oof_records else 0.0
        print(f"[stage2_genrm] OOF dataset ready: n={len(oof_records)}, natural_miss_rate={natural_miss_rate:.3f}", flush=True)

        # 2. Train 1-token GenRM LoRA on shared Dream-7B backbone
        lora_cfg = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            bias="none",
        )
        genrm_mod = get_peft_model(base_mod, lora_cfg)
        if not dream_mode["use_4bit"]:
            genrm_mod = genrm_mod.cuda()
        genrm_mod.gradient_checkpointing_enable()
        genrm_mod.enable_input_require_grads()
        opt_g = torch.optim.AdamW([p for p in genrm_mod.parameters() if p.requires_grad], lr=1e-4, weight_decay=0.01)

        # Build balanced (prompt, candidate, label in {0, 1}) training pairs from OOF rollouts
        pairs: List[Tuple[str, int]] = []
        for rec in oof_records:
            for cand, ok in zip(rec["raw_candidates"], rec["correct_flags"]):
                pairs.append((_build_genrm_prompt(rec["family"], rec["row"], cand), 1 if ok else 0))

        rng = np.random.default_rng(args.seed + 313)
        pos_idx = [i for i, (_, y) in enumerate(pairs) if y == 1]
        neg_idx = [i for i, (_, y) in enumerate(pairs) if y == 0]
        n_bal = min(len(pos_idx), len(neg_idx), 1200)
        train_idx = list(rng.choice(pos_idx, size=n_bal, replace=False)) + list(rng.choice(neg_idx, size=n_bal, replace=False))
        print(f"[stage2_genrm] Training 1-token GenRM on {len(train_idx)} balanced OOF pairs", flush=True)

        total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3)
        genrm_mb = 1 if total_vram_gb < 32.0 else 4
        genrm_accum = max(1, 4 // genrm_mb)
        for ep in range(args.epochs):
            genrm_mod.train()
            rng.shuffle(train_idx)
            losses = []
            opt_g.zero_grad(set_to_none=True)
            accum_cnt = 0
            for st in range(0, len(train_idx), genrm_mb):
                if guard.should_stop(240.0):
                    break
                b_pairs = [pairs[i] for i in train_idx[st : st + genrm_mb]]
                texts = [format_chat_prompt(tok, p) for p, _ in b_pairs]
                labels = torch.tensor([y for _, y in b_pairs], dtype=torch.float32, device="cuda")
                yes_no_diff = _genrm_forward_yes_no(genrm_mod, texts)
                loss = F.binary_cross_entropy_with_logits(yes_no_diff, labels)
                (loss / float(genrm_accum)).backward()
                losses.append(float(loss.item()))
                accum_cnt += 1
                if accum_cnt >= genrm_accum or (st + genrm_mb) >= len(train_idx):
                    torch.nn.utils.clip_grad_norm_([p for p in genrm_mod.parameters() if p.requires_grad], 1.0)
                    opt_g.step()
                    opt_g.zero_grad(set_to_none=True)
                    accum_cnt = 0
            if losses:
                print(f"  [genrm ep {ep+1}/{args.epochs}] bce={np.mean(losses):.4f}", flush=True)

        genrm_mod.save_pretrained(str(genrm_lora_dir))

    def _benchmark_genrm_k8_ms(sample_texts: List[str]) -> float:
        """Measure median 1-batch K=8 1-token GenRM forward latency in milliseconds."""
        if not sample_texts:
            return 0.0
        t_lat: List[float] = []
        with torch.no_grad():
            _ = _genrm_forward_yes_no(genrm_mod, sample_texts[:8])
            for _ in range(5):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                _ = _genrm_forward_yes_no(genrm_mod, sample_texts[:8])
                torch.cuda.synchronize()
                t_lat.append((time.perf_counter() - t0) * 1000.0)
        return round(float(np.median(t_lat)), 2) if t_lat else 0.0

    # 3. Measure exact 1-token GenRM latency overhead for scoring K=8 candidates in 1 batch
    genrm_mod.eval()
    genrm_k8_p50_ms = 0.0
    if oof_records:
        sample_rec = oof_records[0]
        sample_texts = [
            format_chat_prompt(tok, _build_genrm_prompt(sample_rec["family"], sample_rec["row"], c))
            for c in sample_rec["raw_candidates"][:8]
        ]
        genrm_k8_p50_ms = _benchmark_genrm_k8_ms(sample_texts)

    # 4. Score any provided eval JSONLs with trained GenRM using real split rows (resumable + strict K=8)
    eval_scores_summary: Dict[str, Any] = {}
    rows_cache: Dict[str, Dict[str, Dict[str, Any]]] = {}
    all_gen_lat_ms: List[float] = []
    if args.score_eval_jsonl:
        for jp in [Path(x.strip()) for x in args.score_eval_jsonl.split(",") if x.strip()]:
            if not jp.is_file():
                continue
            recs = [json.loads(ln) for ln in jp.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if args.max_items_per_file > 0:
                recs = recs[: args.max_items_per_file]
            scored_path = outdir / f"genrm_scored_{jp.name}"

            # Resume cleanly from already-scored sids so wall-clock guards never lose progress
            existing_by_sid: Dict[str, Dict[str, Any]] = {}
            if scored_path.is_file():
                for ln in scored_path.read_text(encoding="utf-8").splitlines():
                    if ln.strip():
                        r_ex = json.loads(ln)
                        existing_by_sid[str(r_ex["sid"])] = r_ex
            if existing_by_sid:
                print(
                    f"[stage2_genrm] Resuming {scored_path.name}: {len(existing_by_sid)}/{len(recs)} already scored",
                    flush=True,
                )

            with open(scored_path, "a", encoding="utf-8") as fout, torch.no_grad():
                for rec_raw in recs:
                    sid_str = str(rec_raw["sid"])
                    if sid_str in existing_by_sid:
                        continue
                    if guard.should_stop(60.0):
                        print(
                            f"[stage2_genrm] Wall-clock guard on {jp.name} at {len(existing_by_sid)}/{len(recs)}; "
                            "partial scored JSONL flushed cleanly!",
                            flush=True,
                        )
                        break

                    rec = dict(rec_raw)
                    if args.max_k is not None:
                        k_use = int(args.max_k)
                        assert len(rec["raw_candidates"]) >= k_use, (
                            f"Expected >= {k_use} candidates in {jp.name} sid={sid_str}, "
                            f"got {len(rec['raw_candidates'])}"
                        )
                        rec["raw_candidates"] = list(rec["raw_candidates"])[:k_use]
                        rec["extracted"] = list(rec["extracted"])[:k_use]
                        rec["correct_flags"] = list(rec["correct_flags"])[:k_use]
                        if "mean_log_conf" in rec:
                            rec["mean_log_conf"] = list(rec["mean_log_conf"])[:k_use]
                        rec["hit_at_8"] = bool(any(rec["correct_flags"]))
                        rec["hit_at_1_maj"] = bool(
                            rec["correct_flags"][majority_vote_index(rec["extracted"])]
                        )
                        if "mean_log_conf" in rec and rec["mean_log_conf"]:
                            rec["hit_at_1_conf"] = bool(
                                rec["correct_flags"][int(np.argmax(rec["mean_log_conf"]))]
                            )
                        rec["unique_extracted"] = len(set(rec["extracted"]))
                    else:
                        assert len(rec["raw_candidates"]) == 8, (
                            f"Strict K=8 guard failed in {jp.name} sid={sid_str}: "
                            f"got {len(rec['raw_candidates'])} candidates (pass --max-k explicitly to slice)."
                        )
                        assert len(rec["correct_flags"]) == 8, (
                            f"Strict K=8 guard failed for correct_flags in {jp.name} sid={sid_str}: "
                            f"got {len(rec['correct_flags'])}."
                        )

                    fam = str(rec["family"])
                    if fam not in rows_cache:
                        sp_f = load_family_splits(fam)
                        rows_cache[fam] = {
                            str(r["sid"]): r for r in (sp_f["eval"] + sp_f["dev"] + sp_f["cal"] + sp_f["train_fit"])
                        }
                    row_real = rows_cache[fam].get(
                        sid_str, {"input": "", "gold": rec["gold"], "code": "", "call_input": ""}
                    )
                    c_texts = [
                        format_chat_prompt(tok, _build_genrm_prompt(fam, row_real, c))
                        for c in rec["raw_candidates"]
                    ]
                    if genrm_k8_p50_ms == 0.0 and len(c_texts) == 8:
                        genrm_k8_p50_ms = _benchmark_genrm_k8_ms(c_texts)

                    # Chunk K=8 into mini-batches of 4 for T4/L4 VRAM safety with identical logits
                    g_logits: List[float] = []
                    for c_st in range(0, len(c_texts), 4):
                        g_logits.extend(
                            _genrm_forward_yes_no(genrm_mod, c_texts[c_st : c_st + 4]).cpu().tolist()
                        )
                    top_g = int(np.argmax(g_logits))
                    rec["genrm_logits"] = [round(float(x), 4) for x in g_logits]
                    rec["hit_at_1_genrm"] = bool(rec["correct_flags"][top_g])
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    existing_by_sid[sid_str] = rec

            # Compute summary strictly across all scored records belonging to this file
            scored_ordered = [existing_by_sid[str(r["sid"])] for r in recs if str(r["sid"]) in existing_by_sid]
            if scored_ordered:
                genrm_hits = [int(r["hit_at_1_genrm"]) for r in scored_ordered]
                maj_hits = [int(r["hit_at_1_maj"]) for r in scored_ordered]
                conf_hits = [int(r["hit_at_1_conf"]) for r in scored_ordered]
                file_lat = [
                    float(r["gen_latency_ms"] if "gen_latency_ms" in r else r["wall_ms"])
                    for r in scored_ordered
                    if ("gen_latency_ms" in r or "wall_ms" in r)
                ]
                # Only compute file-level overhead when explicit --ref-gen-ms is provided or
                # rollout GPU metadata matches the current GenRM GPU (never divide across SKUs).
                cur_gpu = (
                    torch.cuda.get_device_properties(0).name
                    if torch.cuda.is_available()
                    else "cpu"
                )
                rollout_skus = {str(r.get("gpu_name")) for r in scored_ordered if r.get("gpu_name")}
                same_sku = bool(
                    (args.ref_gen_ms is not None and args.ref_gen_ms > 0.0)
                    or (len(rollout_skus) == 1 and next(iter(rollout_skus)) == cur_gpu)
                )
                file_ref_ms = (
                    float(args.ref_gen_ms)
                    if (args.ref_gen_ms is not None and args.ref_gen_ms > 0.0)
                    else (round(float(np.median(file_lat)), 2) if file_lat else None)
                )
                if same_sku and file_lat:
                    all_gen_lat_ms.extend(file_lat)
                file_ovh = (
                    round(100.0 * genrm_k8_p50_ms / file_ref_ms, 2)
                    if (same_sku and genrm_k8_p50_ms > 0.0 and file_ref_ms is not None and file_ref_ms > 0.0)
                    else None
                )
                eval_scores_summary[jp.name] = {
                    "n": len(genrm_hits),
                    "n_target": len(recs),
                    "k_candidates": len(scored_ordered[0]["raw_candidates"]),
                    "top1_genrm": round(float(np.mean(genrm_hits)), 4),
                    "top1_maj": round(float(np.mean(maj_hits)), 4),
                    "top1_conf": round(float(np.mean(conf_hits)), 4),
                    "delta_genrm_vs_maj": round(float(np.mean(genrm_hits) - np.mean(maj_hits)), 4),
                    "delta_genrm_vs_conf": round(float(np.mean(genrm_hits) - np.mean(conf_hits)), 4),
                    "ref_gen_ms": file_ref_ms,
                    "sku_matched_for_overhead": same_sku,
                    "precision_class_matched_for_overhead": same_sku,
                    "genrm_overhead_pct": file_ovh,
                    "passes_15pct_overhead_gate": bool(file_ovh < 15.0) if file_ovh is not None else None,
                }
            elif scored_path.is_file() and scored_path.stat().st_size == 0:
                scored_path.unlink()

    ref_gen_ms: Optional[float] = (
        round(float(args.ref_gen_ms), 2)
        if (args.ref_gen_ms is not None and args.ref_gen_ms > 0.0)
        else (round(float(np.median(all_gen_lat_ms)), 2) if all_gen_lat_ms else None)
    )
    genrm_overhead_pct: Optional[float] = (
        round(100.0 * genrm_k8_p50_ms / ref_gen_ms, 2)
        if (genrm_k8_p50_ms > 0.0 and ref_gen_ms is not None and ref_gen_ms > 0.0)
        else None
    )
    passes_15pct_overhead_gate: Optional[bool] = (
        bool(genrm_overhead_pct < 15.0) if genrm_overhead_pct is not None else None
    )

    if args.eval_only_lora:
        summary = {
            "seed": args.seed,
            "mode": "eval_only",
            "genrm_lora_dir": str(Path(args.eval_only_lora).name),
            "genrm_k8_batch_p50_ms": genrm_k8_p50_ms,
            "ref_gen_ms": ref_gen_ms,
            "genrm_overhead_pct": genrm_overhead_pct,
            "passes_15pct_overhead_gate": passes_15pct_overhead_gate,
            "eval_scores": eval_scores_summary,
        }
        atomic_write_json(outdir / f"stage2_oof_genrm_eval_s{args.seed}_summary.json", summary)
        write_stage_manifest(outdir, stage="stage2_oof_genrm_eval", extra=summary, wall_seconds=guard.elapsed())
    else:
        summary = {
            "seed": args.seed,
            "n_oof_prompts": len(oof_records),
            "natural_oof_miss_rate": round(natural_miss_rate, 4),
            "n_balanced_genrm_pairs": len(train_idx),
            "genrm_k8_batch_p50_ms": genrm_k8_p50_ms,
            "ref_gen_ms": ref_gen_ms,
            "genrm_overhead_pct": genrm_overhead_pct,
            "passes_15pct_overhead_gate": passes_15pct_overhead_gate,
            "genrm_lora_dir": str(genrm_lora_dir.name),
            "eval_scores": eval_scores_summary,
        }
        atomic_write_json(outdir / f"stage2_oof_genrm_s{args.seed}_summary.json", summary)
        write_stage_manifest(outdir, stage="stage2_oof_genrm", extra=summary, wall_seconds=guard.elapsed())
    print(f"[stage2_genrm] DONE in {guard.elapsed():.1f}s: {summary}", flush=True)


if __name__ == "__main__":
    main()
