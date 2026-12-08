"""CANDID Phase 2 Pillar 1: Gradient-Firewalled Parallel Option Proposer & Verifier.

Closes Phase 1 mechanistic defects D3-D7 in pure PyTorch (zero heavy external deps):
  - D3: Slot-to-slot self-attention (2 layers) in OptionQueryModuleV2 before cross-attention.
  - D4/D5: Annealed Multiple-Choice Learning (aMCL) softmin responsibility + batch-level
    utilization balance KL(w_bar || Unif(K)), eliminating per-example orthogonal repulsion
    and mixed-batch gold-duplication padding bugs.
  - D6: Strict stop_gradient firewall between proposer and context-conditioned
    CrossCandidateVerifier (2 layers of cross-candidate self-attention).
  - D7: Explicitly trained Null-Slot (noul / index K) supervised whenever gold is absent
    from the K candidates (plus optional synthetic gold-drop on closed-set batches).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class OptionQueryModuleV2(nn.Module):
    """Multi-layer slot-communicating option proposer (2 self-attn + cross-attn)."""

    def __init__(
        self,
        dim: int,
        n_options: int,
        n_heads: int = 8,
        n_self_attn_layers: int = 2,
        dropout: float = 0.0,
        seed: int = 0,
    ) -> None:
        super().__init__()
        if dim % n_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by n_heads ({n_heads})")
        if n_options < 1:
            raise ValueError(f"n_options must be >= 1, got {n_options}")
        self.dim = dim
        self.n_options = n_options
        self.n_heads = n_heads
        self.n_self_attn_layers = n_self_attn_layers

        g = torch.Generator().manual_seed(seed)
        self.query_embed = nn.Parameter(torch.randn(n_options, dim, generator=g) * 0.05)
        self.ctx_gate = nn.Linear(dim, dim)

        self.self_attn_layers = nn.ModuleList(
            [
                nn.MultiheadAttention(dim, n_heads, dropout=dropout, batch_first=True)
                for _ in range(n_self_attn_layers)
            ]
        )
        self.self_norms = nn.ModuleList(
            [nn.LayerNorm(dim) for _ in range(n_self_attn_layers)]
        )
        self.cross_attn = nn.MultiheadAttention(
            dim, n_heads, dropout=dropout, batch_first=True
        )
        self.cross_norm = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 2 * dim),
            nn.GELU(),
            nn.Linear(2 * dim, dim),
        )
        self.out_norm = nn.LayerNorm(dim)

    def forward(
        self,
        pooled: torch.Tensor,
        memory: torch.Tensor,
        memory_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Emit K slot representations of shape (B, K, D)."""
        B = pooled.shape[0]
        ctx_shift = self.ctx_gate(pooled).unsqueeze(1)  # (B, 1, D)
        h = self.query_embed.unsqueeze(0).expand(B, -1, -1) + ctx_shift
        for attn, norm in zip(self.self_attn_layers, self.self_norms):
            sa_out, _ = attn(h, h, h, need_weights=False)
            h = norm(h + sa_out)
        ca_out, _ = self.cross_attn(
            h,
            memory,
            memory,
            key_padding_mask=memory_key_padding_mask,
            need_weights=False,
        )
        h = self.cross_norm(h + ca_out)
        return self.out_norm(h + self.mlp(h))


def annealed_tau(
    step: int,
    total_steps: int,
    tau_start: float = 2.0,
    tau_end: float = 0.05,
) -> float:
    """Exponential annealing schedule from tau_start to tau_end."""
    if total_steps <= 1:
        return float(tau_end)
    frac = min(max(step / float(total_steps - 1), 0.0), 1.0)
    return float(tau_start * ((tau_end / tau_start) ** frac))


def annealed_mcl_loss(
    option_reprs: torch.Tensor,
    gold_embs: torch.Tensor,
    tau: float = 0.5,
    beta_bal: float = 0.1,
    negative_embs: Optional[torch.Tensor] = None,
    contrastive_weight: float = 0.25,
    contrastive_temp: float = 0.1,
) -> dict[str, torch.Tensor]:
    """Annealed Winner-Takes-All (aMCL) + batch utilization balance loss.

    Parameters
    ----------
    option_reprs:
        Proposed slot embeddings ``(B, K, D)``.
    gold_embs:
        Gold target embeddings ``(B, D)`` (one gold per example; no gold-duplication padding).
    tau:
        Annealing temperature > 0. Lower tau approaches hard WTA.
    beta_bal:
        Weight on batch-level utilization KL(mean_batch_w || Unif(K)).
    negative_embs:
        Optional negative pool ``(N_neg, D)`` or ``(B, N_neg, D)`` for InfoNCE repulsion
        on the winning slot without pushing slots apart within one example.
    """
    if tau <= 0.0:
        raise ValueError(f"tau must be > 0, got {tau}")
    B, K, _ = option_reprs.shape
    qn = F.normalize(option_reprs.float(), dim=-1)  # (B, K, D)
    gn = F.normalize(gold_embs.float(), dim=-1)  # (B, D)

    # Cosine distance per slot: ell_k = 1 - cos(q_k, g) in [0, 2]
    cos_sim = (qn * gn.unsqueeze(1)).sum(dim=-1)  # (B, K)
    slot_losses = 1.0 - cos_sim  # (B, K)

    # Annealed softmin responsibility weights (detached in standard aMCL or softmin-weighted)
    # Using stop-grad on weights for stable Voronoi partition, while keeping balance term
    # differentiable through softmin logits so unused slots move toward active data modes.
    resp_logits = -slot_losses / float(tau)
    weights = F.softmax(resp_logits, dim=-1)  # (B, K)
    wta_loss = (weights.detach() * slot_losses).sum(dim=-1).mean()

    # Batch-level utilization balance KL(w_bar || Unif(K))
    w_bar = weights.mean(dim=0).clamp_min(1e-8)  # (K,)
    w_bar = w_bar / w_bar.sum()
    uniform_log_p = -math.log(float(K))
    kl_bal = (w_bar * (torch.log(w_bar) - uniform_log_p)).sum()

    # Optional contrastive InfoNCE loss on best-matching slot against negatives
    contr_loss = torch.zeros((), device=option_reprs.device, dtype=torch.float32)
    if negative_embs is not None and contrastive_weight > 0.0:
        win_idx = slot_losses.argmin(dim=-1)  # (B,)
        win_q = qn[torch.arange(B, device=option_reprs.device), win_idx]  # (B, D)
        pos_logit = (win_q * gn).sum(dim=-1, keepdim=True) / contrastive_temp  # (B, 1)
        neg_n = F.normalize(negative_embs.float(), dim=-1)
        if neg_n.ndim == 2:
            neg_logits = (win_q @ neg_n.t()) / contrastive_temp  # (B, N_neg)
        elif neg_n.ndim == 3:
            neg_logits = torch.bmm(neg_n, win_q.unsqueeze(-1)).squeeze(-1) / contrastive_temp
        else:
            raise ValueError(f"negative_embs must be 2D or 3D, got shape {tuple(neg_n.shape)}")
        all_logits = torch.cat([pos_logit, neg_logits], dim=-1)
        targets = torch.zeros(B, dtype=torch.long, device=option_reprs.device)
        contr_loss = F.cross_entropy(all_logits, targets)

    total = wta_loss + float(beta_bal) * kl_bal + float(contrastive_weight) * contr_loss
    return {
        "loss": total,
        "wta": wta_loss,
        "kl_bal": kl_bal,
        "contrastive": contr_loss,
        "weights": weights.detach(),
        "effective_slots": torch.exp(-(w_bar * torch.log(w_bar)).sum()).detach(),
    }


class CrossCandidateVerifier(nn.Module):
    """Context-conditioned Cross-Candidate Set Verifier with trained Null-Slot (noul).

    Enforces a strict stop_gradient firewall (``firewall=True``) between incoming
    candidate/context representations and the verifier scoring layers so verifier
    gradients never collapse proposer diversity (nabla_proposer L_ver === 0).
    """

    def __init__(
        self,
        dim: int,
        n_heads: int = 8,
        n_layers: int = 2,
        dropout: float = 0.0,
        firewall: bool = True,
        use_mem_attn: bool = False,
        seed: int = 0,
    ) -> None:
        super().__init__()
        if dim % n_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by n_heads ({n_heads})")
        self.dim = dim
        self.firewall = firewall
        self.n_layers = n_layers
        self.use_mem_attn = bool(use_mem_attn)

        torch.manual_seed(seed)
        self.cand_proj = nn.Linear(2 * dim, dim)
        self.null_mlp = nn.Sequential(
            nn.Linear(2 * dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.type_embed = nn.Embedding(2, dim)  # 0 = real candidate, 1 = null slot
        self.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=dim,
                    nhead=n_heads,
                    dim_feedforward=2 * dim,
                    dropout=dropout,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(n_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(dim)
        self.score_head = nn.Linear(dim, 1)
        if self.use_mem_attn:
            self.ver_mem_attn: Optional[nn.MultiheadAttention] = nn.MultiheadAttention(
                dim, n_heads, dropout=dropout, batch_first=True
            )
            self.ver_mem_norm: Optional[nn.LayerNorm] = nn.LayerNorm(dim)
        else:
            self.ver_mem_attn = None
            self.ver_mem_norm = None

    def forward(
        self,
        candidate_reprs: torch.Tensor,
        context_repr: torch.Tensor,
        candidate_mask: Optional[torch.Tensor] = None,
        token_memory: Optional[torch.Tensor] = None,
        token_memory_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return (B, K+1) logits where index K is the explicit Null-Slot (noul).

        Parameters
        ----------
        candidate_reprs:
            (B, K, D) candidate embeddings (from proposer or encoded decoded strings).
        context_repr:
            (B, D) pooled input context representation E(x).
        candidate_mask:
            Optional (B, K) bool tensor where True marks valid candidates and False
            marks padded/invalid slots (masked to -1e9 in logits & attention).
        token_memory:
            Optional (B, L, D) token-level memory tensor used when ``use_mem_attn=True``.
            Detached iff ``self.firewall=True``.
        token_memory_key_padding_mask:
            Optional (B, L) bool key padding mask for ``token_memory``.
        """
        if self.firewall:
            cands = candidate_reprs.detach()
            ctx = context_repr.detach()
            mem = token_memory.detach() if token_memory is not None else None
        else:
            cands = candidate_reprs
            ctx = context_repr
            mem = token_memory

        if self.use_mem_attn and mem is not None:
            assert self.ver_mem_attn is not None and self.ver_mem_norm is not None
            mem_ctx, _ = self.ver_mem_attn(
                cands,
                mem,
                mem,
                key_padding_mask=token_memory_key_padding_mask,
                need_weights=False,
            )
            cands = self.ver_mem_norm(cands + mem_ctx)

        B, K, D = cands.shape
        ctx_exp = ctx.unsqueeze(1).expand(B, K, D)
        cand_tokens = self.cand_proj(torch.cat([cands, ctx_exp], dim=-1))

        if candidate_mask is not None:
            valid_f = candidate_mask.unsqueeze(-1).float()
            mean_cand = (cands * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp_min(1.0)
        else:
            mean_cand = cands.mean(dim=1)
        null_token = self.null_mlp(torch.cat([ctx, mean_cand], dim=-1)).unsqueeze(1)  # (B, 1, D)

        tokens = torch.cat([cand_tokens, null_token], dim=1)  # (B, K+1, D)
        type_ids = torch.zeros(B, K + 1, dtype=torch.long, device=tokens.device)
        type_ids[:, K] = 1
        tokens = tokens + self.type_embed(type_ids)

        if candidate_mask is not None:
            null_valid = torch.ones(B, 1, dtype=torch.bool, device=tokens.device)
            full_valid = torch.cat([candidate_mask.bool(), null_valid], dim=1)
            src_key_padding_mask = ~full_valid
        else:
            src_key_padding_mask = None

        h = tokens
        for layer in self.layers:
            h = layer(h, src_key_padding_mask=src_key_padding_mask)
        h = self.final_norm(h)
        logits = self.score_head(h).squeeze(-1)  # (B, K+1)

        if candidate_mask is not None:
            invalid_cand = ~candidate_mask.bool()
            logits = logits.float().clone()
            logits[:, :K] = logits[:, :K].masked_fill(invalid_cand, -1e9)
        return logits


def verifier_loss(
    logits: torch.Tensor,
    gold_index: torch.Tensor,
    brier_weight: float = 0.5,
) -> dict[str, torch.Tensor]:
    """Gold-only CE + proper Brier score over {0..K-1, K=null_slot}.

    ``gold_index`` in ``[0, K-1]`` supervises the true candidate; ``gold_index == K``
    supervises the explicit Null-Slot (noul) when the gold answer is absent from S_K.
    """
    B, C = logits.shape
    if gold_index.shape != (B,):
        raise ValueError(f"gold_index must have shape ({B},), got {tuple(gold_index.shape)}")
    if (gold_index < 0).any() or (gold_index >= C).any():
        raise ValueError(f"gold_index values must be in [0, {C - 1}]")

    ce = F.cross_entropy(logits, gold_index)
    probs = F.softmax(logits, dim=-1)
    onehot = F.one_hot(gold_index, num_classes=C).to(dtype=probs.dtype)
    brier = ((probs - onehot) ** 2).sum(dim=-1).mean()
    total = ce + float(brier_weight) * brier
    return {"loss": total, "ce": ce, "brier": brier}


def apply_synthetic_gold_drop(
    candidate_reprs: torch.Tensor,
    gold_index: torch.Tensor,
    drop_prob: float = 0.25,
    candidate_mask: Optional[torch.Tensor] = None,
    generator: Optional[torch.Generator] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mask out the gold candidate on a fraction of closed-set batches to train Null-Slot.

    Returns ``(new_candidate_reprs, new_gold_index, new_candidate_mask)`` where dropped
    rows have their gold slot masked out and ``new_gold_index == K`` (the Null-Slot).
    """
    B, K, _ = candidate_reprs.shape
    device = candidate_reprs.device
    if candidate_mask is None:
        mask = torch.ones(B, K, dtype=torch.bool, device=device)
    else:
        mask = candidate_mask.bool().clone()

    new_gold = gold_index.clone()
    if drop_prob <= 0.0:
        return candidate_reprs, new_gold, mask

    # Only drop rows that currently have a valid gold index < K and at least 1 other valid candidate
    has_gold = new_gold < K
    has_other = mask.sum(dim=1) > 1
    if generator is not None:
        u = torch.rand(B, generator=generator, device=generator.device).to(device)
    else:
        u = torch.rand(B, device=device)
    to_drop = has_gold & has_other & (u < drop_prob)
    new_cands = candidate_reprs
    if to_drop.any():
        rows = torch.nonzero(to_drop, as_tuple=False).squeeze(-1)
        g_cols = new_gold[rows]
        if B >= 2:
            # Replace dropped gold slot with a cross-batch negative embedding to prevent
            # cardinality shortcuts on fixed-K families (e.g. sst2 K=2, hellaswag K=4).
            new_cands = candidate_reprs.clone()
            donor_rows = (rows + 1) % B
            donor_cols = (g_cols + 1) % K
            new_cands[rows, g_cols] = candidate_reprs[donor_rows, donor_cols].detach()
        else:
            mask[rows, g_cols] = False
        new_gold[rows] = K
    return new_cands, new_gold, mask


@dataclass
class FirewallOutput:
    option_reprs: torch.Tensor  # (B, K, D)
    verifier_logits: torch.Tensor  # (B, K+1)
    verifier_probs: torch.Tensor  # (B, K+1)


class CandidFirewallModel(nn.Module):
    """Composable T=1 CANDID-Firewall model separating proposer and verifier via stop_grad."""

    def __init__(
        self,
        dim: int,
        n_options: int = 8,
        n_heads: int = 8,
        n_self_attn_layers: int = 2,
        n_verifier_layers: int = 2,
        firewall: bool = True,
        use_mem_attn: bool = False,
        dropout: float = 0.0,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.n_options = n_options
        self.firewall = firewall
        self.use_mem_attn = bool(use_mem_attn)
        self.proposer = OptionQueryModuleV2(
            dim=dim,
            n_options=n_options,
            n_heads=n_heads,
            n_self_attn_layers=n_self_attn_layers,
            dropout=dropout,
            seed=seed,
        )
        self.verifier = CrossCandidateVerifier(
            dim=dim,
            n_heads=n_heads,
            n_layers=n_verifier_layers,
            dropout=dropout,
            firewall=firewall,
            use_mem_attn=use_mem_attn,
            seed=seed + 17,
        )

    def propose(
        self,
        pooled: torch.Tensor,
        memory: torch.Tensor,
        memory_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.proposer(pooled, memory, memory_key_padding_mask=memory_key_padding_mask)

    def verify(
        self,
        candidate_reprs: torch.Tensor,
        context_repr: torch.Tensor,
        candidate_mask: Optional[torch.Tensor] = None,
        token_memory: Optional[torch.Tensor] = None,
        token_memory_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.verifier(
            candidate_reprs,
            context_repr,
            candidate_mask=candidate_mask,
            token_memory=token_memory,
            token_memory_key_padding_mask=token_memory_key_padding_mask,
        )

    def forward(
        self,
        pooled: torch.Tensor,
        memory: torch.Tensor,
        memory_key_padding_mask: Optional[torch.Tensor] = None,
        candidate_reprs_override: Optional[torch.Tensor] = None,
        candidate_mask: Optional[torch.Tensor] = None,
    ) -> FirewallOutput:
        opt_reprs = self.propose(pooled, memory, memory_key_padding_mask=memory_key_padding_mask)
        cands = opt_reprs if candidate_reprs_override is None else candidate_reprs_override
        logits = self.verify(
            cands,
            pooled,
            candidate_mask=candidate_mask,
            token_memory=memory if self.use_mem_attn else None,
            token_memory_key_padding_mask=memory_key_padding_mask if self.use_mem_attn else None,
        )
        probs = F.softmax(logits, dim=-1)
        return FirewallOutput(
            option_reprs=opt_reprs,
            verifier_logits=logits,
            verifier_probs=probs,
        )
