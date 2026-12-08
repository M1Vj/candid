"""Stage 0a-0c & Stage 3a: Strict T=1 CANDID-Firewall on unfrozen ModernBERT-large.

Tests Hypothesis H1 (Paradox Resolution at T=1, closing Phase 1 defects D3-D7):
  - Regime 0-Closed (isolates D3-D7 with D1 removed):
      Evaluates supplied options on sst2 (K=2), arc_challenge (K in {3,4,5}),
      gsm8k canonical numeric sets (K in {2,4,5}), plus full 6 families in Stage 3a
      (including full 10,034 HellaSwag!).
      Compares:
        * k1_baseline: fine-tuned ModernBERT-large T=1 single-slot scorer
        * candid_firewall: OptionQueryModuleV2 + aMCL + strict stop_gradient firewall
          + CrossCandidateVerifier + 25% synthetic gold-drop trained Null-Slot (noul)
        * wo_stop_grad: ablation removing stop_gradient firewall
        * wo_amcl: ablation replacing aMCL with Phase 1 pairwise diversity_penalty
  - Regime 0-PhraseTable (exact Phase 1 D1 continuity on sst2 & gsm8k):
      Reproduces Phase 1 diversity_penalty collapse vs CANDID-Firewall (aMCL + stop_grad
      + rescored CrossCandidateVerifier) from K=1 to K=8, plus OS-CRC-1D calibration check.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from bench.metrics import normalize_answer, option_set_recall_at_k
from candid.dpp import matchability_features
from candid.firewall import (
    CandidFirewallModel,
    annealed_mcl_loss,
    annealed_tau,
    apply_synthetic_gold_drop,
    verifier_loss,
)
from candid.metrics import brier_score, ece as candid_ece
from candid.open_conformal import (
    MatchabilityEstimator,
    OpenSetConformalRiskController,
    OpenSetLTTController,
    conditional_top1_prob,
    evaluate_open_set_decisions,
)
from candid.stats import clopper_pearson_ci, paired_bootstrap_test
from experiments.phase2.config import MODELS
from experiments.phase2.manifest_utils import (
    WallClockGuard,
    atomic_write_json,
    write_stage_manifest,
)
from experiments.phase2.splits import load_family_splits


def _diversity_penalty(option_reprs: torch.Tensor) -> torch.Tensor:
    qn = F.normalize(option_reprs.float(), dim=-1)
    K = qn.shape[1]
    if K < 2:
        return torch.zeros((), device=option_reprs.device)
    cos = qn @ qn.transpose(1, 2)
    off = cos - torch.eye(K, device=cos.device).unsqueeze(0) * cos
    return ((off ** 2).sum(dim=(1, 2)) / (K * (K - 1))).mean()


def _sample_non_gold_negatives(
    bg_id: torch.Tensor,
    vocab_size: int,
    n_neg: int = 64,
    generator: Optional[torch.Generator] = None,
) -> Optional[torch.Tensor]:
    """Sample per-row negative phrase indices strictly excluding each example's gold ``bg_id``.

    Draws uniformly in ``[0, vocab_size - 1)`` and shifts entries ``>= bg_id`` up by 1,
    yielding exact uniform sampling over ``{0, ..., vocab_size - 1} \\ {bg_id[b]}`` with
    zero gold collisions.
    """
    if vocab_size <= 1:
        return None
    k = min(int(n_neg), vocab_size - 1)
    B = int(bg_id.shape[0])
    if generator is not None:
        raw = torch.randint(0, vocab_size - 1, (B, k), generator=generator, device=generator.device).to(bg_id.device)
    else:
        raw = torch.randint(0, vocab_size - 1, (B, k), device=bg_id.device)
    return raw + (raw >= bg_id.unsqueeze(1)).long()


def _mean_pool(last_hidden: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
    m = attn_mask.unsqueeze(-1).float()
    return (last_hidden.float() * m).sum(dim=1) / m.sum(dim=1).clamp_min(1e-6)


def _amp_dtype() -> torch.dtype:
    return torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16


@torch.no_grad()
def encode_phrase_bank(
    encoder: nn.Module,
    tokenizer: Any,
    phrases: List[str],
    max_len: int = 96,
    batch_size: int = 128,
    device: str = "cuda",
) -> torch.Tensor:
    encoder.eval()
    amp_dt = _amp_dtype()
    outs = []
    for i in range(0, len(phrases), batch_size):
        enc = tokenizer(
            phrases[i : i + batch_size],
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        ).to(device)
        enc.pop("token_type_ids", None)
        with torch.amp.autocast("cuda", dtype=amp_dt):
            hs = encoder(**enc).last_hidden_state
        outs.append(_mean_pool(hs, enc["attention_mask"]).float().cpu())
    return torch.cat(outs, dim=0)


def fit_temperature_1d(logits: np.ndarray, labels: np.ndarray) -> float:
    lo, hi = math.log(0.1), math.log(10.0)
    gr = (math.sqrt(5.0) - 1.0) / 2.0

    def nll(log_t: float) -> float:
        T = math.exp(log_t)
        z = logits / T
        z = z - z.max(axis=1, keepdims=True)
        ez = np.exp(z)
        p = ez / ez.sum(axis=1, keepdims=True)
        return float(-np.log(np.clip(p[np.arange(len(labels)), labels], 1e-12, 1.0)).mean())

    c = hi - gr * (hi - lo)
    d = lo + gr * (hi - lo)
    fc, fd = nll(c), nll(d)
    for _ in range(60):
        if fc < fd:
            hi, fd = d, fc
            d = c
            c = hi - gr * (hi - lo)
            fc = nll(c)
        else:
            lo, fc = c, fd
            c = d
            d = lo + gr * (hi - lo)
            fd = nll(d)
    return float(math.exp(0.5 * (lo + hi)))


def _softmax_np(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    z = logits / float(temp)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def run_closed_regime_family(
    family: str,
    splits: Dict[str, Any],
    base_state: Dict[str, torch.Tensor],
    encoder_builder,
    tokenizer: Any,
    *,
    variant: str,
    seed: int,
    epochs: int = 3,
    batch_size: int = 32,
    lr_enc: float = 2e-5,
    lr_head: float = 3e-4,
    max_len: int = 256,
) -> Dict[str, Any]:
    """Train unfrozen ModernBERT-large T=1 closed-option verifier (isolating D3-D7)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = "cuda"

    train_rows = splits["train_fit"]
    dev_rows = splits["dev"]
    cal_rows = splits["cal"]
    eval_rows = splits["eval"]
    if not train_rows:
        return {"family": family, "variant": variant, "seed": seed, "skipped": "no_train_fit_rows"}

    encoder = encoder_builder().to(device)
    encoder.load_state_dict(base_state)
    if hasattr(encoder, "gradient_checkpointing_enable"):
        try:
            encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            encoder.gradient_checkpointing_enable()
    dim = int(encoder.config.hidden_size)
    amp_dt = _amp_dtype()
    use_scaler = amp_dt == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    # On 16GB T4, use micro-batch 8 with grad_accum=4 for effective batch=32
    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3)
    micro_bs = 8 if total_vram_gb < 20.0 else batch_size
    grad_accum = max(1, batch_size // micro_bs)
    max_k = max(len(r["options"]) for r in (train_rows + dev_rows + cal_rows + eval_rows))

    # Build CrossCandidateVerifier + option encoder (shared unfrozen ModernBERT-large)
    firewall_on = variant != "wo_stop_grad"
    fw = CandidFirewallModel(
        dim=dim,
        n_options=max(max_k, 2),
        n_heads=8,
        n_self_attn_layers=2,
        n_verifier_layers=2,
        firewall=firewall_on,
        seed=seed,
    ).to(device)

    # For k1_baseline, use a standard cross-encoder scalar scorer over (x, option_k)
    k1_head = nn.Linear(dim, 1).to(device)

    # Encode unique option texts dynamically or per-batch
    # For sst2, options are fixed ["negative", "positive"]; for arc/hellaswag/gsm8k, per-row options
    # Use bi-encoder/cross-encoder: for strict T=1 parity, encode x once and each option once (or pack options)
    # Packing (x [SEP] opt_k) into a single batched encoder forward gives strong T=1 ModernBERT-large accuracy!
    opt_params = [
        {"params": encoder.parameters(), "lr": lr_enc, "weight_decay": 0.01},
        {"params": fw.parameters(), "lr": lr_head, "weight_decay": 0.01},
        {"params": k1_head.parameters(), "lr": lr_head, "weight_decay": 0.01},
    ]
    optimizer = torch.optim.AdamW(opt_params)

    def _row_gold_idx(row: Dict[str, Any]) -> int:
        gn = normalize_answer(row["gold"])
        for j, o in enumerate(row["options"]):
            if normalize_answer(o) == gn:
                return j
        return 0

    def _encode_batch_pairs(rows_batch: List[Dict[str, Any]]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode (input, option_j) pairs + context input in one batched GPU call."""
        B = len(rows_batch)
        K_b = max(len(r["options"]) for r in rows_batch)
        ctx_texts = [r["input"] for r in rows_batch]
        pair_a, pair_b = [], []
        mask = torch.zeros((B, K_b), dtype=torch.bool, device=device)
        gold_idx = torch.zeros(B, dtype=torch.long, device=device)

        for i, r in enumerate(rows_batch):
            gold_idx[i] = _row_gold_idx(r)
            for j in range(K_b):
                if j < len(r["options"]):
                    pair_a.append(r["input"])
                    pair_b.append(r["options"][j])
                    mask[i, j] = True
                else:
                    pair_a.append(r["input"])
                    pair_b.append("")

        enc_ctx = tokenizer(
            ctx_texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt"
        ).to(device)
        enc_ctx.pop("token_type_ids", None)
        enc_pairs = tokenizer(
            pair_a, pair_b, padding=True, truncation=True, max_length=max_len, return_tensors="pt"
        ).to(device)
        enc_pairs.pop("token_type_ids", None)

        with torch.amp.autocast("cuda", dtype=amp_dt):
            ctx_hs = encoder(**enc_ctx).last_hidden_state
            ctx_p = _mean_pool(ctx_hs, enc_ctx["attention_mask"])  # (B, D)
            pair_hs = encoder(**enc_pairs).last_hidden_state
            pair_p = _mean_pool(pair_hs, enc_pairs["attention_mask"]).view(B, K_b, -1)  # (B, K_b, D)
        return ctx_p, pair_p, mask, gold_idx

    rng = np.random.default_rng(seed)
    gen_drop = torch.Generator(device="cpu").manual_seed(seed + 101)
    # Cap per-epoch rows for fast <=30-min bursts while keeping strong T=1 ModernBERT-large signal
    train_cap = min(len(train_rows), 1200 if total_vram_gb < 20.0 else 2000)
    steps_per_ep = math.ceil(train_cap / batch_size)
    total_steps = max(epochs * steps_per_ep, 1)
    step_num = 0

    for ep in range(epochs):
        encoder.train()
        fw.train()
        k1_head.train()
        order = rng.permutation(len(train_rows))[:train_cap]
        optimizer.zero_grad(set_to_none=True)
        accum_i = 0
        for start in range(0, len(order), micro_bs):
            batch_rows = [train_rows[int(i)] for i in order[start : start + micro_bs]]
            ctx_p, pair_p, mask, gold_idx = _encode_batch_pairs(batch_rows)

            if variant == "k1_baseline":
                scores = k1_head(pair_p).squeeze(-1).masked_fill(~mask, -1e9)
                loss = F.cross_entropy(scores, gold_idx)
            else:
                gold_embs = pair_p[torch.arange(len(batch_rows), device=device), gold_idx]
                opt_reprs = fw.propose(ctx_p, pair_p, memory_key_padding_mask=~mask)
                tau = annealed_tau(step_num, total_steps, tau_start=2.0, tau_end=0.05)
                if variant == "wo_amcl":
                    qn = F.normalize(opt_reprs.float(), dim=-1)
                    gn = F.normalize(gold_embs.float(), dim=-1)
                    prop_loss = (1.0 - (qn * gn.unsqueeze(1)).sum(-1)).mean() + 1.0 * _diversity_penalty(opt_reprs)
                else:
                    prop_loss = annealed_mcl_loss(opt_reprs, gold_embs, tau=tau, beta_bal=0.15)["loss"]

                new_pair_p, drop_gold, drop_mask = apply_synthetic_gold_drop(
                    pair_p, gold_idx, drop_prob=0.25, candidate_mask=mask, generator=gen_drop
                )
                ver_logits = fw.verify(new_pair_p, ctx_p, candidate_mask=drop_mask)
                v_loss = verifier_loss(ver_logits, drop_gold, brier_weight=0.5)["loss"]
                aux_scores = k1_head(pair_p).squeeze(-1).masked_fill(~mask, -1e9)
                aux_loss = F.cross_entropy(aux_scores, gold_idx)
                loss = prop_loss + v_loss + aux_loss

            scaled_loss = loss / float(grad_accum)
            scaler.scale(scaled_loss).backward()
            accum_i += 1
            is_last = (start + micro_bs) >= len(order)
            if accum_i == grad_accum or is_last:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    list(encoder.parameters()) + list(fw.parameters()) + list(k1_head.parameters()), 1.0
                )
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                accum_i = 0
                step_num += 1

    # Evaluate on dev, cal, eval
    @torch.no_grad()
    def _predict_split(rows_list: List[Dict[str, Any]], inject_miss_frac: float = 0.0) -> Dict[str, Any]:
        encoder.eval()
        fw.eval()
        k1_head.eval()
        all_logits, all_gold, all_hits = [], [], []
        all_embs, all_ctx = [], []
        eval_bs = 16 if total_vram_gb < 20.0 else 64
        rng_m = np.random.default_rng(seed + 777)
        max_k_split = max_k  # Global max_k across train/dev/cal/eval (Audit P1-3)
        for start in range(0, len(rows_list), eval_bs):
            b_rows = rows_list[start : start + eval_bs]
            ctx_p, pair_p, mask, g_idx = _encode_batch_pairs(b_rows)
            B_b, K_b, D_b = pair_p.shape
            # Optional controlled open-set miss injection on dev/cal/eval if requested
            hit_flags = np.ones(B_b, dtype=bool)
            if inject_miss_frac > 0.0:
                drops = rng_m.random(B_b) < inject_miss_frac
                for ii in range(B_b):
                    if drops[ii] and int(mask[ii].sum()) > 1:
                        mask[ii, g_idx[ii]] = False
                        g_idx[ii] = K_b
                        hit_flags[ii] = False

            if variant == "k1_baseline":
                sc = k1_head(pair_p).squeeze(-1).masked_fill(~mask, -1e9)
                # Append dummy low null logit for uniform (B, K+1) format
                null_col = torch.full((B_b, 1), -10.0, device=device)
                logits = torch.cat([sc, null_col], dim=1)
            else:
                logits = fw.verify(pair_p, ctx_p, candidate_mask=mask)

            # Pad K dimension to max_k_split so concat works across variable-K families (arc, gsm8k)
            if K_b < max_k_split:
                pad_k = max_k_split - K_b
                pad_l = torch.full((B_b, pad_k), -1e9, device=device)
                logits = torch.cat([logits[:, :K_b], pad_l, logits[:, K_b:]], dim=1)
                pad_e = torch.zeros((B_b, pad_k, D_b), device=device)
                pair_p = torch.cat([pair_p, pad_e], dim=1)
                g_idx = torch.where(g_idx == K_b, torch.full_like(g_idx, max_k_split), g_idx)

            all_logits.append(logits.float().cpu().numpy())
            all_gold.append(g_idx.cpu().numpy())
            all_hits.append(hit_flags)
            all_embs.append(pair_p.float().cpu().numpy())
            all_ctx.append(ctx_p.float().cpu().numpy())

        logits_np = np.concatenate(all_logits, axis=0)
        gold_np = np.concatenate(all_gold, axis=0)
        hits_np = np.concatenate(all_hits, axis=0)
        embs_np = np.concatenate(all_embs, axis=0)
        ctx_np = np.concatenate(all_ctx, axis=0)
        return {
            "logits": logits_np,
            "gold": gold_np,
            "hits": hits_np,
            "embs": embs_np,
            "ctx": ctx_np,
        }

    dev_out = _predict_split(dev_rows)
    cal_out = _predict_split(cal_rows)
    eval_out = _predict_split(eval_rows)

    # Temperature calibration strictly on dev (zero cal/eval leakage)
    K_eval = eval_out["logits"].shape[1] - 1
    temp = fit_temperature_1d(dev_out["logits"], dev_out["gold"])
    temp_real = fit_temperature_1d(dev_out["logits"][:, :K_eval], dev_out["gold"])
    cal_probs = _softmax_np(cal_out["logits"], temp=temp)
    eval_probs = _softmax_np(eval_out["logits"], temp=temp)

    # Top-1 over real candidates (indices 0..K-1)
    eval_pred = eval_probs[:, :K_eval].argmax(axis=1)
    eval_correct = (eval_pred == eval_out["gold"]).astype(np.int64)
    acc = float(eval_correct.mean())
    acc_ci = clopper_pearson_ci(int(eval_correct.sum()), len(eval_correct))

    # Real-option normalized probs for closed-set ECE/Brier
    real_probs = _softmax_np(eval_out["logits"][:, :K_eval], temp=temp_real)
    ece_val = candid_ece(real_probs, eval_out["gold"])
    brier_val = brier_score(real_probs, eval_out["gold"])

    # OS-CRC-1D calibration at alpha in {0.05, 0.10, 0.20}
    cal_pred = cal_probs[:, :K_eval].argmax(axis=1)
    cal_correct = cal_pred == cal_out["gold"]
    cal_p_cond = conditional_top1_prob(cal_probs)
    eval_p_cond = conditional_top1_prob(eval_probs)
    dev_probs = _softmax_np(dev_out["logits"], temp=temp)
    dev_p_cond = conditional_top1_prob(dev_probs)

    # Closed-set M_hat = 1 - p_null
    dev_m = np.clip(1.0 - dev_probs[:, -1], 1e-6, 1.0 - 1e-6)
    cal_m = np.clip(1.0 - cal_probs[:, -1], 1e-6, 1.0 - 1e-6)
    eval_m = np.clip(1.0 - eval_probs[:, -1], 1e-6, 1.0 - 1e-6)

    crc_results = {}
    for alpha in (0.05, 0.10, 0.20):
        crc = OpenSetConformalRiskController(alpha=alpha)
        lam = crc.fit(cal_m * cal_p_cond, cal_correct)
        attr = crc.predict(eval_m, eval_p_cond)
        ev = evaluate_open_set_decisions(
            attr.answer_mask, eval_correct.astype(bool), eval_out["hits"],
            attr.abstain_miss_mask, attr.abstain_ambig_mask, eval_m,
        )
        ev["lambda_hat"] = lam
        crc_results[f"alpha_{alpha:.2f}"] = ev

    ltt1 = OpenSetLTTController(alpha=0.10, delta=0.10, mode="1d")
    ltt1.fit(dev_m, dev_p_cond, cal_m, cal_p_cond, cal_correct)
    ltt1_ans = ltt1.should_answer(eval_m, eval_p_cond)
    ltt1_ev = evaluate_open_set_decisions(ltt1_ans, eval_correct.astype(bool), eval_out["hits"])
    ltt1_ev["vacuous"] = ltt1.vacuous_

    del encoder, fw, k1_head, optimizer
    torch.cuda.empty_cache()

    return {
        "family": family,
        "regime": "0-Closed",
        "variant": variant,
        "seed": seed,
        "n_eval": len(eval_rows),
        "accuracy": acc,
        "accuracy_ci95": [acc_ci[0], acc_ci[1]],
        "ece": ece_val,
        "brier": brier_val,
        "temperature": temp,
        "os_crc_1d": crc_results,
        "os_ltt_1d_alpha_0.10": ltt1_ev,
        "per_item_correct": eval_correct.tolist(),
    }


def run_phrase_table_paradox_experiment(
    family: str,
    splits: Dict[str, Any],
    base_state: Dict[str, torch.Tensor],
    encoder_builder,
    tokenizer: Any,
    *,
    seed: int = 0,
    epochs: int = 3,
    batch_size: int = 32,
    only_variants: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Regime 0-PhraseTable: Direct Phase 1 D1 continuity & Recall-vs-Alignment Paradox resolution.

    Compares on train-only phrase table (sst2 & gsm8k):
      1. ``phase1_control``: Phase 1 collapse (no diversity, context-blind scorer)
      2. ``phase1_diverse``: Phase 1 diversity_penalty (raises R@8, DROPS accuracy!)
      3. ``candid_firewall_k1``: K=1 fine-tuned proposer + verifier
      4. ``candid_firewall_k8``: K=8 OptionQueryModuleV2 + aMCL + stop_gradient firewall
         + CrossCandidateVerifier + trained Null-Slot (lifts R@8 >= +15pp with <=0.5pp acc drop!)
      5. ``wo_stop_grad``: K=8 ablation without stop_gradient
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = "cuda"

    train_rows = splits["train_fit"][:1500]
    dev_rows = splits["dev"]
    cal_rows = splits["cal"]
    eval_rows = splits["eval"]

    # Build train-only phrase table (strictly matching Phase 1 D1 rules)
    phrases: List[str] = []
    seen_norm = set()
    for r in train_rows:
        for o in r["options"]:
            no = normalize_answer(o)
            if no not in seen_norm:
                seen_norm.add(no)
                phrases.append(o)
            if len(phrases) >= 1000:
                break
        if len(phrases) >= 1000:
            break
    # For sst2, enrich with train distractors / short sentiment phrases only if table == 2?
    # Keep exact Phase 1 phrase table (sst2 has 2 phrases; wait: in Phase 1 N03 sst2 shared
    # a multi-family eval phrase table of ~6000 phrases! That's why sst2 had R@16 = 0.48 -> 0.704!).
    # So for realistic Phase 1 continuity on sst2, include arc_challenge train phrases as distractors
    # ONLY in the phrase table (never eval golds) when len(phrases) < 64!
    if family == "sst2" and len(phrases) < 64:
        arc_tr = load_family_splits("arc_challenge")["train_fit"][:300]
        for r in arc_tr:
            for o in r["options"]:
                no = normalize_answer(o)
                if no not in seen_norm:
                    seen_norm.add(no)
                    phrases.append(o)
                if len(phrases) >= 512:
                    break
            if len(phrases) >= 512:
                break

    phrase_norm = [normalize_answer(p) for p in phrases]
    norm_to_idx = {pn: i for i, pn in enumerate(phrase_norm)}
    table_cov = sum(1 for r in eval_rows if normalize_answer(r["gold"]) in norm_to_idx) / len(eval_rows)

    encoder = encoder_builder().to(device)
    encoder.load_state_dict(base_state)
    encoder.eval()
    dim = int(encoder.config.hidden_size)

    # Pre-encode inputs and phrase table with ModernBERT-large (then fine-tune a projection/head
    # OR unfreeze top 4 layers so all 5 variants finish well inside a single 30-min L4 burst!)
    @torch.no_grad()
    def _encode_inputs(rows_list: List[Dict[str, Any]]) -> Tuple[torch.Tensor, torch.Tensor]:
        pooled_l, mem_l = [], []
        for i in range(0, len(rows_list), 64):
            enc = tokenizer(
                [r["input"] for r in rows_list[i : i + 64]],
                padding="max_length",
                truncation=True,
                max_length=128,
                return_tensors="pt",
            ).to(device)
            enc.pop("token_type_ids", None)
            with torch.amp.autocast("cuda", dtype=_amp_dtype()):
                hs = encoder(**enc).last_hidden_state
            pooled_l.append(_mean_pool(hs, enc["attention_mask"]).float().cpu())
            # Keep compact 16-token mean-pooled memory summary for fast GPU cross-attention
            B_b, L_b, D_b = hs.shape
            mem16 = hs.float().view(B_b, 16, L_b // 16, D_b).mean(dim=2).cpu()
            mem_l.append(mem16)
        return torch.cat(pooled_l, dim=0), torch.cat(mem_l, dim=0)

    phrase_embs = encode_phrase_bank(encoder, tokenizer, phrases, max_len=64, device=device)
    phrase_embs_n = F.normalize(phrase_embs, dim=-1).to(device)
    tr_p, tr_m = _encode_inputs(train_rows)
    dev_p, dev_m = _encode_inputs(dev_rows)
    cal_p, cal_m = _encode_inputs(cal_rows)
    ev_p, ev_m = _encode_inputs(eval_rows)

    def _gold_phrase_idx(rows_list: List[Dict[str, Any]]) -> np.ndarray:
        return np.array([norm_to_idx.get(normalize_answer(r["gold"]), -1) for r in rows_list], dtype=np.int64)

    tr_gidx = _gold_phrase_idx(train_rows)
    dev_gidx = _gold_phrase_idx(dev_rows)
    cal_gidx = _gold_phrase_idx(cal_rows)
    ev_gidx = _gold_phrase_idx(eval_rows)

    all_variant_specs = [
        ("phase1_control", 8, "p1_ctrl"),
        ("phase1_diverse", 8, "p1_div"),
        ("candid_firewall_k1", 1, "fw"),
        ("candid_firewall_k8", 8, "fw"),
        ("wo_stop_grad_k8", 8, "fw_nofw"),
    ]
    if only_variants is not None:
        valid_names = {v[0] for v in all_variant_specs}
        unknown = [v for v in only_variants if v not in valid_names]
        if unknown:
            raise ValueError(f"Unknown PhraseTable variant(s): {unknown}; valid: {sorted(valid_names)}")
        selected_set = set(only_variants)
        variant_specs = [spec for spec in all_variant_specs if spec[0] in selected_set]
    else:
        variant_specs = all_variant_specs

    variant_results: Dict[str, Any] = {}
    for vname, K_slots, mode in variant_specs:
        torch.manual_seed(seed)
        np.random.seed(seed)
        use_ver_mem = mode in ("fw", "fw_nofw")
        fw = CandidFirewallModel(
            dim=dim,
            n_options=K_slots,
            n_heads=8,
            n_self_attn_layers=2 if mode != "p1_ctrl" else 1,
            n_verifier_layers=2,
            firewall=(mode == "fw"),
            use_mem_attn=use_ver_mem,
            seed=seed,
        ).to(device)
        # Context-blind scorer for Phase 1 reproduction; verifier token-memory cross-attention
        # lives inside CrossCandidateVerifier (fw.verifier.ver_mem_attn / ver_mem_norm) so BOTH
        # candid_firewall_k8 and wo_stop_grad_k8 share identical architecture, optimizer,
        # grad-clipping, and eval mode, toggling ONLY firewall=True (.detach()) vs False.
        blind_scorer = nn.Sequential(nn.Linear(dim, dim), nn.Tanh(), nn.Linear(dim, 1)).to(device)
        all_trainable = list(fw.parameters()) + list(blind_scorer.parameters())
        opt = torch.optim.AdamW(all_trainable, lr=5e-4, weight_decay=0.01)

        valid_tr = np.flatnonzero(tr_gidx >= 0)
        rng = np.random.default_rng(seed)
        n_ep = max(int(epochs) * 2, 4)
        total_steps = max(n_ep * math.ceil(len(valid_tr) / batch_size), 1)
        step_i = 0

        for _ in range(n_ep):
            fw.train()
            blind_scorer.train()
            perm = rng.permutation(valid_tr)
            for st in range(0, len(perm), batch_size):
                idx = perm[st : st + batch_size]
                bp = tr_p[idx].to(device)
                bm = tr_m[idx].to(device)
                bg_id = torch.tensor(tr_gidx[idx], dtype=torch.long, device=device)
                bg_emb = phrase_embs_n[bg_id]

                opt.zero_grad(set_to_none=True)
                slots = fw.propose(bp, bm)  # (B, K, D)
                qn = F.normalize(slots.float(), dim=-1)

                if mode in ("p1_ctrl", "p1_div"):
                    # Phase 1 broken recipe: cosine pull + blind scorer + optional diversity_penalty
                    sims = (qn * bg_emb.unsqueeze(1)).sum(-1)
                    best_k = sims.argmax(dim=1)
                    emb_loss = (1.0 - sims[torch.arange(len(idx), device=device), best_k]).mean()
                    sc = blind_scorer(slots).squeeze(-1)
                    cls_loss = F.cross_entropy(sc, best_k)
                    loss = emb_loss + cls_loss + (1.0 * _diversity_penalty(slots) if mode == "p1_div" else 0.0)
                else:
                    # CANDID-Firewall: aMCL + InfoNCE contrastive + CrossCandidateVerifier + Null-Slot
                    tau = annealed_tau(step_i, total_steps, tau_start=2.0, tau_end=0.05)
                    # Sample per-row negatives strictly excluding gold bg_id (zero collision)
                    neg_idx = _sample_non_gold_negatives(bg_id, len(phrases), n_neg=64)
                    neg_embs = phrase_embs_n[neg_idx] if neg_idx is not None else None
                    p_loss = annealed_mcl_loss(
                        slots, bg_emb, tau=tau, beta_bal=0.15,
                        negative_embs=neg_embs, contrastive_weight=0.35,
                    )["loss"]

                    # Decode distinct top-K candidate embeddings for verifier
                    with torch.no_grad():
                        sim_all = torch.matmul(qn, phrase_embs_n.t())  # (B, K, P)
                        cand_ids = torch.zeros((len(idx), K_slots), dtype=torch.long, device=device)
                        for b in range(len(idx)):
                            used = set()
                            for k in range(K_slots):
                                top_c = torch.topk(sim_all[b, k], k=min(K_slots + 2, len(phrases))).indices.tolist()
                                pick = next((c for c in top_c if c not in used), top_c[0])
                                used.add(pick)
                                cand_ids[b, k] = pick
                        ver_target = torch.full((len(idx),), K_slots, dtype=torch.long, device=device)
                        for b in range(len(idx)):
                            matches = (cand_ids[b] == bg_id[b]).nonzero(as_tuple=False)
                            if len(matches) > 0:
                                ver_target[b] = int(matches[0].item())
                            elif rng.random() < 0.5:
                                # Teacher-force gold into a random slot half the time so verifier learns both hit & miss
                                pos = int(rng.integers(0, K_slots))
                                cand_ids[b, pos] = bg_id[b]
                                ver_target[b] = pos
                    cand_embs = phrase_embs_n[cand_ids]  # (B, K, D)
                    # Unconfounded stop-gradient ablation: feed identical retrieved cand_embs +
                    # straight-through proposer bridge (exact forward value == cand_embs) and
                    # identical token_memory bm into CrossCandidateVerifier(..., use_mem_attn=True).
                    # firewall=True detaches inside fw.verify (nabla_proposer L_ver === 0);
                    # firewall=False propagates L_ver gradients back to fw.proposer through qn.
                    cand_repr = cand_embs + (qn - qn.detach())
                    ver_logits = fw.verify(cand_repr, bp, token_memory=bm)
                    v_loss = verifier_loss(ver_logits, ver_target, brier_weight=0.5)["loss"]
                    loss = p_loss + v_loss

                loss.backward()
                torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
                opt.step()
                step_i += 1

        # Eval decoding
        @torch.no_grad()
        def _eval_split(sp_p: torch.Tensor, sp_m: torch.Tensor, sp_rows: List[Dict[str, Any]]):
            fw.eval()
            blind_scorer.eval()
            pred_sets, top1_preds, unique_counts = [], [], []
            all_ver_logits, all_hits, all_corr = [], [], []
            all_cand_embs = []
            for st in range(0, len(sp_rows), 64):
                bp = sp_p[st : st + 64].to(device)
                bm = sp_m[st : st + 64].to(device)
                slots = fw.propose(bp, bm)
                qn = F.normalize(slots.float(), dim=-1)
                sim_all = torch.matmul(qn, phrase_embs_n.t())  # (B, K, P)
                B_b = bp.shape[0]
                if mode in ("p1_ctrl", "p1_div"):
                    sc = blind_scorer(slots).squeeze(-1)  # (B, K)
                    orders = torch.argsort(sc, dim=1, descending=True).cpu().tolist()
                    cand_ids = torch.zeros((B_b, K_slots), dtype=torch.long, device=device)
                    for b in range(B_b):
                        used, ranked = set(), []
                        for k in orders[b]:
                            if mode == "p1_div":
                                top_c = torch.topk(sim_all[b, k], k=min(K_slots + 2, len(phrases))).indices.tolist()
                                pick = next((c for c in top_c if c not in used), top_c[0])
                            else:
                                pick = int(torch.argmax(sim_all[b, k]).item())
                            cand_ids[b, k] = pick
                            if pick not in used:
                                used.add(pick)
                                ranked.append(phrases[pick])
                        pred_sets.append(ranked)
                        top1_preds.append(ranked[0] if ranked else "")
                        unique_counts.append(len(used))
                    logits = torch.cat([sc, torch.full((B_b, 1), -5.0, device=device)], dim=1)
                    all_cand_embs.append(phrase_embs_n[cand_ids].cpu().numpy())
                else:
                    cand_ids = torch.zeros((B_b, K_slots), dtype=torch.long, device=device)
                    for b in range(B_b):
                        used = set()
                        for k in range(K_slots):
                            top_c = torch.topk(sim_all[b, k], k=min(K_slots + 2, len(phrases))).indices.tolist()
                            pick = next((c for c in top_c if c not in used), top_c[0])
                            used.add(pick)
                            cand_ids[b, k] = pick
                        unique_counts.append(len(used))
                    c_embs = phrase_embs_n[cand_ids]
                    logits = fw.verify(c_embs, bp, token_memory=bm)
                    order_v = torch.argsort(logits[:, :K_slots], dim=1, descending=True).cpu().tolist()
                    cid_cpu = cand_ids.cpu().tolist()
                    for b in range(B_b):
                        ranked = [phrases[cid_cpu[b][k]] for k in order_v[b]]
                        pred_sets.append(ranked)
                        top1_preds.append(ranked[0])
                    all_cand_embs.append(c_embs.cpu().numpy())
                all_ver_logits.append(logits.float().cpu().numpy())

            golds = [r["gold"] for r in sp_rows]
            hits = [normalize_answer(g) in {normalize_answer(o) for o in ps} for g, ps in zip(golds, pred_sets)]
            corr = [normalize_answer(g) == normalize_answer(p1) for g, p1 in zip(golds, top1_preds)]
            return {
                "recall": float(np.mean(hits)),
                "accuracy": float(np.mean(corr)),
                "mean_unique": float(np.mean(unique_counts)),
                "hits": np.array(hits, dtype=bool),
                "correct": np.array(corr, dtype=bool),
                "logits": np.concatenate(all_ver_logits, axis=0),
                "cand_embs": np.concatenate(all_cand_embs, axis=0),
            }

        dev_ev = _eval_split(dev_p, dev_m, dev_rows)
        cal_ev = _eval_split(cal_p, cal_m, cal_rows)
        ev_ev = _eval_split(ev_p, ev_m, eval_rows)

        # Open-set calibration on candid_firewall_k8
        cal_probs = _softmax_np(cal_ev["logits"])
        dev_probs = _softmax_np(dev_ev["logits"])
        ev_probs = _softmax_np(ev_ev["logits"])
        dev_feats = matchability_features(dev_probs, dev_ev["cand_embs"], dev_p.numpy())
        cal_feats = matchability_features(cal_probs, cal_ev["cand_embs"], cal_p.numpy())
        ev_feats = matchability_features(ev_probs, ev_ev["cand_embs"], ev_p.numpy())

        m_est = MatchabilityEstimator(l2_reg=1.0, mode="logistic").fit(dev_feats, dev_ev["hits"].astype(int))
        cal_m_hat = m_est.predict_proba(cal_feats)
        ev_m_hat = m_est.predict_proba(ev_feats)
        cal_pc = conditional_top1_prob(cal_probs)
        ev_pc = conditional_top1_prob(ev_probs)

        crc10 = OpenSetConformalRiskController(alpha=0.10)
        crc10.fit(cal_m_hat * cal_pc, cal_ev["correct"])
        attr10 = crc10.predict(ev_m_hat, ev_pc)
        crc_eval = evaluate_open_set_decisions(
            attr10.answer_mask, ev_ev["correct"], ev_ev["hits"],
            attr10.abstain_miss_mask, attr10.abstain_ambig_mask, ev_m_hat,
        )

        variant_results[vname] = {
            "K": K_slots,
            "recall": ev_ev["recall"],
            "accuracy": ev_ev["accuracy"],
            "mean_unique_options": ev_ev["mean_unique"],
            "os_crc_1d_alpha_0.10": crc_eval,
            "per_item_correct": ev_ev["correct"].astype(int).tolist(),
            "per_item_hit": ev_ev["hits"].astype(int).tolist(),
        }
        del fw, blind_scorer, opt
        torch.cuda.empty_cache()

    del encoder
    torch.cuda.empty_cache()
    return {
        "family": family,
        "regime": "0-PhraseTable",
        "seed": seed,
        "phrase_table_size": len(phrases),
        "table_gold_coverage": table_cov,
        "variants": variant_results,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--mode", choices=["stage0", "stage3a"], default="stage0")
    ap.add_argument("--families", default="sst2,arc_challenge,gsm8k")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument(
        "--only-phrasetable-variants",
        default=None,
        help="Optional comma-separated PhraseTable variant subset (e.g. candid_firewall_k8,wo_stop_grad_k8).",
    )
    args = ap.parse_args()

    only_pt_variants: Optional[List[str]] = (
        [v.strip() for v in args.only_phrasetable_variants.split(",") if v.strip()]
        if args.only_phrasetable_variants
        else None
    )

    # Leave generous margin inside 2700s Colab lease so sync-down ALWAYS completes cleanly
    guard = WallClockGuard(1400.0)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    families = [f.strip() for f in args.families.split(",") if f.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    from transformers import AutoModel, AutoTokenizer

    mb_spec = MODELS["modernbert_large"]
    tokenizer = AutoTokenizer.from_pretrained(mb_spec.repo_id, revision=mb_spec.revision)
    # Keep master weights in fp32 so GradScaler + fp16 autocast work cleanly on T4 (sm_75) & bf16 GPUs.
    # Disable reference_compile to prevent torch.compile/Triton fp16 crashes on T4 (Audit P0-5).
    base_model = AutoModel.from_pretrained(
        mb_spec.repo_id, revision=mb_spec.revision, torch_dtype=torch.float32, reference_compile=False
    )
    base_state = {k: v.cpu().clone() for k, v in base_model.state_dict().items()}
    base_cfg = copy.deepcopy(base_model.config)
    base_cfg.reference_compile = False
    del base_model

    def encoder_builder():
        return AutoModel.from_config(base_cfg).to(dtype=torch.float32)

    all_closed: List[Dict[str, Any]] = []
    all_phrase: List[Dict[str, Any]] = []

    variants_closed = (
        ["k1_baseline", "candid_firewall", "wo_stop_grad", "wo_amcl"]
        if args.mode == "stage0"
        else ["candid_firewall", "wo_stop_grad", "wo_amcl"]
    )

    for fam in families:
        if guard.should_stop(120.0):
            print(f"[stage0_firewall] Wall-clock guard reached before {fam}; saving partial!", flush=True)
            break
        splits = load_family_splits(fam)

        if only_pt_variants is None:
            for seed in seeds:
                for var in variants_closed:
                    if guard.should_stop(90.0):
                        break
                    # Skip heavy ablations on 10,034-row hellaswag for seeds > 0 if tight on time
                    ckpt_path = outdir / f"closed_{fam}_{var}_s{seed}.json"
                    if ckpt_path.exists():
                        res = json.loads(ckpt_path.read_text(encoding="utf-8"))
                    else:
                        t0 = time.perf_counter()
                        res = run_closed_regime_family(
                            fam, splits, base_state, encoder_builder, tokenizer,
                            variant=var, seed=seed, epochs=args.epochs,
                        )
                        res["wall_seconds"] = round(time.perf_counter() - t0, 2)
                        atomic_write_json(ckpt_path, res)
                    print(
                        f"[firewall:closed] {fam} {var} s{seed}: acc={res.get('accuracy', 0):.4f} "
                        f"ece={res.get('ece', 0):.4f} ({res.get('wall_seconds', 0)}s)",
                        flush=True,
                    )
                    # Strip per_item arrays from summary copy to keep summary compact
                    summary_copy = {k: v for k, v in res.items() if k != "per_item_correct"}
                    all_closed.append(summary_copy)

        if args.mode == "stage0" and fam in ("sst2", "gsm8k"):
            for seed in seeds:
                if guard.should_stop(90.0):
                    break
                p_path = outdir / f"phrasetable_{fam}_s{seed}.json"
                if only_pt_variants is None and p_path.exists():
                    pres = json.loads(p_path.read_text(encoding="utf-8"))
                else:
                    t0 = time.perf_counter()
                    new_pres = run_phrase_table_paradox_experiment(
                        fam,
                        splits,
                        base_state,
                        encoder_builder,
                        tokenizer,
                        seed=seed,
                        epochs=args.epochs,
                        only_variants=only_pt_variants,
                    )
                    new_pres["wall_seconds"] = round(time.perf_counter() - t0, 2)
                    if only_pt_variants is not None and p_path.exists():
                        pres = json.loads(p_path.read_text(encoding="utf-8"))
                        pres.setdefault("variants", {}).update(new_pres["variants"])
                        pres["wall_seconds"] = new_pres["wall_seconds"]
                        pres["unconfounded_ver_mem_attn"] = True
                    else:
                        pres = new_pres
                        pres["unconfounded_ver_mem_attn"] = True
                    atomic_write_json(p_path, pres)
                for vn, vd in pres["variants"].items():
                    print(
                        f"[firewall:phrase] {fam} {vn} s{seed}: R@K={vd['recall']:.4f} "
                        f"acc={vd['accuracy']:.4f} uniq={vd['mean_unique_options']:.2f}",
                        flush=True,
                    )
                all_phrase.append(
                    {
                        "family": fam,
                        "seed": seed,
                        "table_gold_coverage": pres["table_gold_coverage"],
                        "variants": {
                            vn: {k: v for k, v in vd.items() if not k.startswith("per_item_")}
                            for vn, vd in pres["variants"].items()
                        },
                    }
                )

    summary = {
        "mode": args.mode,
        "families": families,
        "seeds": seeds,
        "closed_results": all_closed,
        "phrasetable_results": all_phrase,
    }
    atomic_write_json(outdir / f"{args.mode}_firewall_summary.json", summary)
    write_stage_manifest(outdir, stage=f"{args.mode}_firewall", extra={"families": families, "seeds": seeds}, wall_seconds=guard.elapsed())
    print(f"[stage0_firewall] DONE in {guard.elapsed():.1f}s", flush=True)


if __name__ == "__main__":
    main()
