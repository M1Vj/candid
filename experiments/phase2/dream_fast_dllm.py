"""Vectorized Multi-Batch Fast-dLLM Dream-7B Block-Diffusion Decoder + D5P4 Pruning.

Implements v2.1 Spec P0-1 multi-batch block diffusion:
  Upstream ``NVlabs/Fast-dLLM/v1/dream/model/generation_utils_block.py:517-520`` hardcodes
  batch index ``0`` only (``transfer_index[0, select_index[0]] = True``), causing rows
  ``1..B-1`` to never unmask and hanging in an infinite ``while True`` loop for ``B > 1``.

This module provides a clean, pure-PyTorch vectorized multi-batch implementation:
  1. Vectorized per-row confidence thresholding across ALL batch rows ``0..B-1`` with
     guaranteed >= 1 token unmask per step per still-masked row (zero hang for B=16/32!).
  2. Exact Dream-7B 1-token logit shift via ``candid.dpp.dream_shift_logits``.
  3. Prefix KV-cache (``use_cache=True, dual_cache=False``; ``dual_cache=True`` is
     explicitly forbidden due to ``NVlabs/Fast-dLLM#66`` HumanEval bug).
  4. Exact KV-cache survivor gathering (``gather_past_key_values``) handling both
     legacy tuple-of-tuples caches and HuggingFace ``DynamicCache`` instances.
  5. Exact global block-level ``D5P4`` pruning (``M=2K=16 -> K=8``) at
     ``prune_block = floor(0.5 * num_blocks)`` (or mid-block for 1-block sequences)
     using ``candid.dpp.partition_dpp_greedy_map`` + Gumbel unmasking-order noise.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from candid.dpp import cosine_psd_kernel, dream_shift_logits, partition_dpp_greedy_map
from experiments.phase2.config import BLOCK_SIZE, d5p4_prune_schedule

EULER_MASCHERONI: float = 0.5772156649015329


def gather_past_key_values(past_key_values: Any, survivor_indices: torch.Tensor) -> Any:
    """Index batch dimension of ``past_key_values`` onto surviving trajectories.

    Supports:
      - ``None`` -> returns ``None``
      - HuggingFace ``Cache`` / ``DynamicCache`` with ``batch_select_indices`` or
        ``key_cache`` / ``value_cache`` lists
      - Legacy tuple/list of ``(key, value)`` tensors of shape ``(B, H, L, D)``
    """
    if past_key_values is None:
        return None
    idx = survivor_indices.long()

    # Check HF Cache / DynamicCache API first (supports both transformers 4.49 key_cache and 5.x layers)
    if hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
        cls = type(past_key_values)
        try:
            new_cache = cls()
            new_cache.key_cache = [
                k.index_select(0, idx.to(k.device)) for k in past_key_values.key_cache
            ]
            new_cache.value_cache = [
                v.index_select(0, idx.to(v.device)) for v in past_key_values.value_cache
            ]
            if hasattr(past_key_values, "_seen_tokens"):
                new_cache._seen_tokens = past_key_values._seen_tokens
            return new_cache
        except Exception:
            if hasattr(past_key_values, "batch_select_indices"):
                past_key_values.batch_select_indices(idx)
                return past_key_values
            raise

    if hasattr(past_key_values, "layers"):
        import copy

        new_cache = copy.copy(past_key_values)
        new_layers = []
        for layer in past_key_values.layers:
            nl = copy.copy(layer)
            if hasattr(nl, "keys") and torch.is_tensor(nl.keys):
                nl.keys = nl.keys.index_select(0, idx.to(nl.keys.device))
            if hasattr(nl, "values") and torch.is_tensor(nl.values):
                nl.values = nl.values.index_select(0, idx.to(nl.values.device))
            new_layers.append(nl)
        new_cache.layers = new_layers
        return new_cache

    if hasattr(past_key_values, "batch_select_indices"):
        past_key_values.batch_select_indices(idx)
        return past_key_values

    # Legacy tuple-of-tuples: ((k_0, v_0), (k_1, v_1), ...)
    if isinstance(past_key_values, (tuple, list)):
        gathered = []
        for layer_kv in past_key_values:
            if isinstance(layer_kv, (tuple, list)):
                gathered.append(
                    tuple(
                        t.index_select(0, idx.to(t.device)) if torch.is_tensor(t) else t
                        for t in layer_kv
                    )
                )
            elif torch.is_tensor(layer_kv):
                gathered.append(layer_kv.index_select(0, idx.to(layer_kv.device)))
            else:
                gathered.append(layer_kv)
        return tuple(gathered) if isinstance(past_key_values, tuple) else gathered

    raise TypeError(f"Unsupported past_key_values type: {type(past_key_values)!r}")


def crop_past_key_values(past_key_values: Any, seq_len: int) -> Any:
    """Return a view of ``past_key_values`` cropped to ``seq_len`` tokens (non-mutating).

    Protects against HuggingFace ``DynamicCache.update()`` mutating ``prefix_pkv`` in-place
    across inner denoising steps within a block.
    """
    if past_key_values is None:
        return None
    if hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
        cls = type(past_key_values)
        new_cache = cls()
        new_cache.key_cache = [k[:, :, :seq_len, :] for k in past_key_values.key_cache]
        new_cache.value_cache = [v[:, :, :seq_len, :] for v in past_key_values.value_cache]
        if hasattr(past_key_values, "_seen_tokens"):
            new_cache._seen_tokens = seq_len
        return new_cache
    if hasattr(past_key_values, "layers"):
        import copy

        new_cache = copy.copy(past_key_values)
        new_layers = []
        for layer in past_key_values.layers:
            nl = copy.copy(layer)
            if hasattr(nl, "keys") and torch.is_tensor(nl.keys):
                nl.keys = nl.keys[:, :, :seq_len, :]
            if hasattr(nl, "values") and torch.is_tensor(nl.values):
                nl.values = nl.values[:, :, :seq_len, :]
            new_layers.append(nl)
        new_cache.layers = new_layers
        return new_cache
    if isinstance(past_key_values, (tuple, list)):
        cropped = []
        for layer_kv in past_key_values:
            if isinstance(layer_kv, (tuple, list)):
                cropped.append(
                    tuple(
                        t[:, :, :seq_len, :] if (torch.is_tensor(t) and t.ndim == 4) else t
                        for t in layer_kv
                    )
                )
            else:
                cropped.append(layer_kv)
        return tuple(cropped) if isinstance(past_key_values, tuple) else cropped
    return past_key_values


def vectorized_select_transfer_indices(
    confidence: torch.Tensor,
    mask_positions: torch.Tensor,
    n_transfer_per_row: torch.Tensor,
    threshold: Optional[float] = None,
) -> torch.Tensor:
    """Vectorized multi-batch replacement for Fast-dLLM L517-520 (works for ANY B >= 1).

    Parameters
    ----------
    confidence:
        ``(B, block_len)`` float confidence scores for each position in the active block.
    mask_positions:
        ``(B, block_len)`` bool tensor; True where token is still ``mask_token_id``.
    n_transfer_per_row:
        ``(B,)`` int tensor giving the base quota of tokens to unmask in each row this step.
    threshold:
        Optional confidence threshold. When set, any masked position with
        ``confidence >= threshold`` is unmasked AND at least ``min(max(1, quota), remaining)``
        highest-confidence masked tokens are ALWAYS unmasked per active row so every row
        makes guaranteed strict progress (preventing infinite loops).

    Returns
    -------
    ``(B, block_len)`` bool tensor of positions to unmask this step.
    """
    B, L = confidence.shape
    device = confidence.device
    masked = mask_positions.bool()
    scores = confidence.float().masked_fill(~masked, float("-inf"))

    # Sort descending per row across ALL B rows simultaneously
    sorted_scores, sorted_idx = torch.sort(scores, dim=1, descending=True)
    remaining = masked.sum(dim=1)  # (B,)
    quotas = torch.minimum(n_transfer_per_row.to(device).clamp_min(1), remaining)  # (B,)

    ranks = torch.arange(L, device=device).unsqueeze(0).expand(B, L)  # (B, L)
    # Guaranteed progress: top-quota masked tokens for each row with remaining > 0
    take_sorted = (ranks < quotas.unsqueeze(1)) & (remaining.unsqueeze(1) > 0)

    if threshold is not None:
        # Fast-dLLM parallel confidence acceleration: also unmask any valid masked token >= threshold
        valid_above = (sorted_scores >= float(threshold)) & torch.isfinite(sorted_scores)
        take_sorted = take_sorted | valid_above

    transfer = torch.zeros((B, L), dtype=torch.bool, device=device)
    transfer.scatter_(1, sorted_idx, take_sorted)
    # Never unmask already-unmasked tokens
    return transfer & masked


def _block_transfer_schedule(block_len: int, steps_per_block: int) -> List[int]:
    """Deterministic per-step unmask quota summing exactly to ``block_len``."""
    base = block_len // steps_per_block
    rem = block_len % steps_per_block
    return [base + (1 if s < rem else 0) for s in range(steps_per_block)]


@dataclass
class DreamBlockOutput:
    sequences: torch.Tensor              # (K_out, prompt_len + max_new_tokens)
    generated_tokens: torch.Tensor       # (K_out, max_new_tokens)
    mean_log_confidence: torch.Tensor    # (K_out,)
    survivor_indices: List[int]          # selected indices from initial M trajectories
    total_forward_steps: int
    d5p4_applied: bool
    prune_block_idx: int


def _new_dynamic_cache() -> Any:
    """Create a caller-owned DynamicCache when transformers is available (fixes Dream P0-1)."""
    try:
        from transformers.cache_utils import DynamicCache

        return DynamicCache()
    except Exception:
        return None


def _cache_has_entries(pkv: Any) -> bool:
    if pkv is None:
        return False
    if hasattr(pkv, "key_cache"):
        return len(pkv.key_cache) > 0
    if hasattr(pkv, "layers"):
        return len(pkv.layers) > 0 and getattr(pkv.layers[0], "keys", None) is not None
    if isinstance(pkv, (tuple, list)):
        return len(pkv) > 0
    return True


def _extract_logits_and_cache(model_out: Any) -> Tuple[torch.Tensor, Any]:
    if isinstance(model_out, dict):
        return model_out["logits"], model_out.get("past_key_values")
    logits = model_out.logits
    pkv = getattr(model_out, "past_key_values", None)
    return logits, pkv


def _extract_hidden_repr(model_out: Any, logits: torch.Tensor) -> torch.Tensor:
    """Return a compact per-row representation (B, D_repr) for D5P4 DPP similarity."""
    hs = None
    if isinstance(model_out, dict):
        hs = model_out.get("last_hidden_state")
    else:
        hs = getattr(model_out, "last_hidden_state", None)
        if hs is None:
            all_hs = getattr(model_out, "hidden_states", None)
            if all_hs:
                hs = all_hs[-1]
    if hs is not None:
        return hs.float().mean(dim=1)
    # Fallback when model only returns logits: top-64 projected probability sketch
    probs = F.softmax(logits.float(), dim=-1).mean(dim=1)  # (B, V)
    if probs.shape[-1] > 256:
        # Deterministic strided pooling into 256 buckets
        stride = probs.shape[-1] // 256
        trimmed = probs[:, : 256 * stride].view(probs.shape[0], 256, stride).sum(dim=-1)
        return trimmed
    return probs


@torch.no_grad()
def dream_block_generate_batch(
    model: Any,
    input_ids: torch.Tensor,
    *,
    mask_token_id: int,
    max_new_tokens: int,
    steps_per_block: int = 8,
    block_size: int = BLOCK_SIZE,
    use_cache: bool = True,
    dual_cache: bool = False,
    confidence_threshold: Optional[float] = 0.9,
    temperature: float = 0.7,
    gumbel_noise_scale: float = 0.25,
    use_d5p4: bool = False,
    d5p4_keep_k: Optional[int] = None,
    d5p4_beta: float = 1.0,
    seed: int = 0,
    eos_token_id: Optional[int] = None,
) -> DreamBlockOutput:
    """Vectorized multi-batch Fast-dLLM Dream-7B block-diffusion generator with D5P4.

    Parameters
    ----------
    model:
        Dream-7B (or mock) model supporting ``forward(input_ids, past_key_values=..., use_cache=...)``.
    input_ids:
        ``(B, prompt_len)`` prompt tokens. When ``use_d5p4=True``, pass ``B = 2 * K``
        (e.g. ``16``) and ``d5p4_keep_k = K`` (e.g. ``8``).
    dual_cache:
        MUST be ``False`` (explicitly raises ValueError if True due to NVlabs/Fast-dLLM#66).
    """
    if dual_cache:
        raise ValueError(
            "dual_cache=True is forbidden due to NVlabs/Fast-dLLM#66 HumanEval corruption; "
            "use Prefix Cache (use_cache=True, dual_cache=False)."
        )
    if input_ids.ndim != 2:
        raise ValueError(f"input_ids must be 2D (B, L), got {tuple(input_ids.shape)}")
    B_init, prompt_len = input_ids.shape
    device = input_ids.device

    if use_d5p4:
        if d5p4_keep_k is None:
            d5p4_keep_k = B_init // 2
        if B_init != 2 * d5p4_keep_k or d5p4_keep_k < 1:
            raise ValueError(
                f"D5P4 requires B_init == 2 * d5p4_keep_k; got B_init={B_init}, keep_k={d5p4_keep_k}"
            )

    sched = d5p4_prune_schedule(max_new_tokens, block_size=block_size)
    num_blocks = sched["num_blocks"]
    prune_mode = sched["prune_mode"]
    prune_after_block_idx = sched["prune_after_block_idx"]

    gen = torch.Generator(device="cpu").manual_seed(seed)

    # Full sequence buffer updated block-by-block
    seqs = input_ids.clone()
    cum_log_conf = torch.zeros(B_init, dtype=torch.float32, device=device)
    unmasked_counts = torch.zeros(B_init, dtype=torch.float32, device=device)
    survivor_indices = list(range(B_init))
    d5p4_applied = False
    total_forward_steps = 0

    # 1. Prefill prompt Prefix KV-Cache once using caller-owned DynamicCache
    # (DreamModel.forward mutates past_key_values in-place and returns MaskedLMOutput without it!)
    prefix_pkv = None
    if use_cache:
        owned_cache = _new_dynamic_cache()
        if owned_cache is not None:
            try:
                prefill_out = model(input_ids=seqs, past_key_values=owned_cache, use_cache=True)
                _, returned_pkv = _extract_logits_and_cache(prefill_out)
                prefix_pkv = returned_pkv if _cache_has_entries(returned_pkv) else (
                    owned_cache if _cache_has_entries(owned_cache) else None
                )
            except TypeError:
                prefill_out = model(input_ids=seqs, use_cache=True)
                _, prefix_pkv = _extract_logits_and_cache(prefill_out)
        else:
            prefill_out = model(input_ids=seqs, use_cache=True)
            _, prefix_pkv = _extract_logits_and_cache(prefill_out)
        total_forward_steps += 1

    def _run_d5p4_prune(cur_seqs: torch.Tensor, cur_pkv: Any, repr_vecs: torch.Tensor) -> Tuple[torch.Tensor, Any]:
        nonlocal cum_log_conf, unmasked_counts, survivor_indices, d5p4_applied
        assert d5p4_keep_k is not None
        B_cur = cur_seqs.shape[0]
        groups = [[2 * k, 2 * k + 1] for k in range(d5p4_keep_k)]
        mean_q = (cum_log_conf / unmasked_counts.clamp_min(1.0)).detach().cpu().numpy()
        sim_k = cosine_psd_kernel(repr_vecs.detach().cpu().numpy(), eps=1e-6)
        chosen = partition_dpp_greedy_map(mean_q, sim_k, groups, beta=d5p4_beta)
        idx_t = torch.tensor(chosen, dtype=torch.long, device=device)
        cur_seqs = cur_seqs.index_select(0, idx_t)
        cum_log_conf = cum_log_conf.index_select(0, idx_t)
        unmasked_counts = unmasked_counts.index_select(0, idx_t)
        if cur_pkv is not None:
            cur_pkv = gather_past_key_values(cur_pkv, idx_t)
        survivor_indices = chosen
        d5p4_applied = True
        return cur_seqs, cur_pkv

    tokens_generated = 0
    last_repr: Optional[torch.Tensor] = None
    for block_idx in range(num_blocks):
        cur_block_len = min(block_size, max_new_tokens - tokens_generated)
        B_cur = seqs.shape[0]
        block_tokens = torch.full(
            (B_cur, cur_block_len),
            int(mask_token_id),
            dtype=seqs.dtype,
            device=device,
        )
        step_quotas = _block_transfer_schedule(cur_block_len, steps_per_block)
        mid_step = max(0, (steps_per_block // 2) - 1)

        for step_idx, quota in enumerate(step_quotas):
            mask_pos = block_tokens == mask_token_id
            if not bool(mask_pos.any()):
                break

            need_hs = bool(
                use_d5p4
                and (not d5p4_applied)
                and (
                    (prune_mode == 1 and step_idx == mid_step)
                    or (prune_mode == 0 and block_idx == prune_after_block_idx and step_idx == len(step_quotas) - 1)
                )
            )
            extra_kw = {"output_hidden_states": True} if need_hs else {}

            if use_cache and _cache_has_entries(prefix_pkv) and seqs.shape[1] >= 1:
                # Fix Audit P0-2 (off-by-one Dream logit shift at block pos 0):
                # Crop Prefix KV-Cache to P-1 and pass [last_prefix_token, block_tokens].
                # Dream's raw_logits[:, i] predicts position i+1, so raw_logits[:, :-1]
                # aligns 1-to-1 with block_tokens[:, 0..cur_block_len-1]!
                step_pkv = crop_past_key_values(prefix_pkv, seqs.shape[1] - 1)
                step_in = torch.cat([seqs[:, -1:], block_tokens], dim=1)
                try:
                    out = model(
                        input_ids=step_in,
                        past_key_values=step_pkv,
                        use_cache=False,
                        **extra_kw,
                    )
                except TypeError:
                    out = model(input_ids=step_in, past_key_values=step_pkv, use_cache=False)
                raw_logits, _ = _extract_logits_and_cache(out)
                shifted = raw_logits[:, :-1, :]
            else:
                full_in = torch.cat([seqs, block_tokens], dim=1)
                try:
                    out = model(input_ids=full_in, use_cache=False, **extra_kw)
                except TypeError:
                    out = model(input_ids=full_in, use_cache=False)
                raw_logits, _ = _extract_logits_and_cache(out)
                shifted_full = dream_shift_logits(raw_logits)
                shifted = shifted_full[:, -cur_block_len:, :]

            total_forward_steps += 1
            last_repr = _extract_hidden_repr(out, shifted)

            logits_f = shifted.float()
            # Never allow unmasking to re-emit mask_token_id
            if 0 <= mask_token_id < logits_f.shape[-1]:
                logits_f = logits_f.clone()
                logits_f[..., mask_token_id] = float("-inf")
            if temperature > 0.0:
                scaled = logits_f / float(temperature)
                probs = F.softmax(scaled, dim=-1)
                # Vectorized Gumbel-max sampling for diverse parallel trajectories
                u = torch.rand(
                    probs.shape, generator=gen, dtype=torch.float32
                ).to(device).clamp(1e-7, 1.0 - 1e-7)
                gumbel = -torch.log(-torch.log(u))
                x0 = torch.argmax(scaled + gumbel, dim=-1)  # (B_cur, cur_block_len)
            else:
                probs = F.softmax(logits_f, dim=-1)
                x0 = torch.argmax(logits_f, dim=-1)

            x0_p = torch.gather(probs, dim=-1, index=x0.unsqueeze(-1)).squeeze(-1)  # (B_cur, cur_block_len)

            # Gumbel unmasking-order perturbation across parallel trajectories (DiffuCoder E9).
            # Subtract Euler-Mascheroni mean so perturbation has exact zero mean and does not
            # bias x0_p upward against confidence_threshold.
            if gumbel_noise_scale > 0.0 and B_cur > 1:
                u_ord = torch.rand(
                    x0_p.shape, generator=gen, dtype=torch.float32
                ).to(device).clamp(1e-7, 1.0 - 1e-7)
                gumbel_ord = -torch.log(-torch.log(u_ord))
                order_noise = (gumbel_ord - EULER_MASCHERONI) * float(gumbel_noise_scale)
                sel_conf = x0_p + order_noise
            else:
                sel_conf = x0_p

            # Final step forces unmask of all remaining masks; earlier steps use vectorized threshold
            is_last_step = step_idx == (len(step_quotas) - 1)
            eff_quota = torch.full(
                (B_cur,),
                cur_block_len if is_last_step else max(1, quota),
                dtype=torch.long,
                device=device,
            )
            eff_thresh = None if is_last_step else confidence_threshold
            transfer = vectorized_select_transfer_indices(
                sel_conf,
                mask_pos,
                eff_quota,
                threshold=eff_thresh,
            )

            block_tokens = torch.where(transfer, x0, block_tokens)
            log_p = torch.log(x0_p.clamp_min(1e-12))
            cum_log_conf = cum_log_conf + (log_p * transfer.float()).sum(dim=1)
            unmasked_counts = unmasked_counts + transfer.float().sum(dim=1)

            # Single-block D5P4 prune mid-block
            if use_d5p4 and (not d5p4_applied) and prune_mode == 1 and step_idx == mid_step:
                seqs, prefix_pkv = _run_d5p4_prune(seqs, prefix_pkv, last_repr)
                idx_t = torch.tensor(survivor_indices, dtype=torch.long, device=device)
                block_tokens = block_tokens.index_select(0, idx_t)
                B_cur = seqs.shape[0]

        # Commit finished block to sequences and advance Prefix KV-Cache in-place
        prev_prefix_len = seqs.shape[1]
        seqs = torch.cat([seqs, block_tokens], dim=1)
        tokens_generated += cur_block_len

        if use_cache and _cache_has_entries(prefix_pkv) and (block_idx + 1 < num_blocks):
            commit_pkv = crop_past_key_values(prefix_pkv, prev_prefix_len)
            commit_out = model(
                input_ids=block_tokens,
                past_key_values=commit_pkv,
                use_cache=True,
            )
            _, returned_pkv = _extract_logits_and_cache(commit_out)
            prefix_pkv = returned_pkv if _cache_has_entries(returned_pkv) else commit_pkv
            total_forward_steps += 1

        # Multi-block global D5P4 prune at block floor(0.5 * num_blocks) + KV-cache survivor gather
        if (
            use_d5p4
            and (not d5p4_applied)
            and prune_mode == 0
            and block_idx == prune_after_block_idx
        ):
            assert last_repr is not None
            seqs, prefix_pkv = _run_d5p4_prune(seqs, prefix_pkv, last_repr)

        # Optional early stop if ALL active rows already produced EOS
        if eos_token_id is not None:
            gen_so_far = seqs[:, prompt_len:]
            if bool((gen_so_far == int(eos_token_id)).any(dim=1).all()):
                # Ensure D5P4 pruning runs before early-EOS exit
                if use_d5p4 and not d5p4_applied:
                    assert last_repr is not None
                    seqs, prefix_pkv = _run_d5p4_prune(seqs, prefix_pkv, last_repr)
                break

    # Post-loop D5P4 safety guard: guarantee exact K trajectories when use_d5p4=True
    if use_d5p4 and not d5p4_applied:
        assert last_repr is not None
        seqs, prefix_pkv = _run_d5p4_prune(seqs, prefix_pkv, last_repr)
    if use_d5p4:
        assert d5p4_keep_k is not None
        assert seqs.shape[0] == d5p4_keep_k, (
            f"D5P4 invariant violated: expected {d5p4_keep_k} trajectories, got {seqs.shape[0]}"
        )

    gen_tokens = seqs[:, prompt_len:]
    mean_log_conf = cum_log_conf / unmasked_counts.clamp_min(1.0)
    return DreamBlockOutput(
        sequences=seqs,
        generated_tokens=gen_tokens,
        mean_log_confidence=mean_log_conf,
        survivor_indices=survivor_indices,
        total_forward_steps=total_forward_steps,
        d5p4_applied=d5p4_applied,
        prune_block_idx=prune_after_block_idx,
    )
