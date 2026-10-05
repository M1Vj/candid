"""N03 open-vocabulary retrieval job (self-contained Colab script).

Owns the option-CONSTRUCTION comparison the N01 bottleneck demands: can a
learned/diversified constructor beat phrase-table lookup, and does raising
recall raise accuracy in the trained model?

Three variants, same splits / same phrase table / same scorer training, so
every difference is construction:
  control  = exact N01 replication: phrase-table nearest-phrase per slot,
             slots ranked by scorer prob, dedup for reporting.
  diverse  = control + (i) orthogonality penalty on slot embeddings during
             training (mean squared off-diagonal cosine, weight --lambda-div),
             + (ii) decode-time greedy distinct-phrase assignment: slots in
             prob order each take their highest-sim phrase not already used
             (normalized). No slot may repeat a phrase while unused phrases
             remain; fallback allows repeats only when the table is smaller
             than K (documented per family).
  openbank = control scorer training PLUS a learned open prototype bank
             (E=--n-proto vectors, train-gold shaped only, no eval text ever
             touches it). Decode ignores slots: rank prototypes by
             cosine(input_pooled, proto), take top-K distinct, map each to
             its nearest phrase-table string for recall scoring. This is
             retrieval from the input representation against a learned open
             inventory, with the table used only as a string readout.

Self-contained like n01_job.py: every repo function needed is copied below
with identical semantics (deviations D1/D2 from N01 documented there apply
here unchanged).

Splits are pairwise disjoint by construction (see FAMILY_SPECS); nothing in
eval is ever trained on. The phrase table AND the prototype bank are built /
shaped from TRAIN rows only. No blind/held-out private split is touched.

P04 full-split scale-up (lane-owned copy of n03_job.py; backbone, seed,
hyperparameters incl. --lambda-div, loss and decode unchanged):
  D3. Eval covers the FULL public val/test split from offset 8
      (sst2 864, arc 1164, hellaswag 10034, gsm8k 1311). cruxeval (test-only,
      800 rows) uses eval 400 / train 360 / cal 40; humaneval (test-only,
      164 rows) uses eval 84 / train 60 / cal 20 -- exhaustive disjoint
      allocations, stated here. Revision pins are attempted exactly as in
      N03 and any UNPINNED_FALLBACK is recorded, never silent.
  D4. The closed-set baseline encodes each family's option strings in one
      flattened pass instead of one encode call per row; per-row cosine
      argmax values are unchanged (batching only).

Usage (on the VM, invoked via `colab run --keep`):
  python n03_job.py --regime eval --variants control,diverse,openbank \
      --outdir /content/n03_out [tuning flags]

Outputs in outdir per variant V: metrics_<regime>_<V>.json,
config_<regime>_<V>.json; shared: phrases_<regime>.json. Also prints
COMPACT_JSON=<json> per variant on stdout.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import re
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------- metrics (bench/metrics.py, verbatim semantics)


def normalize_answer(text) -> str:
    collapsed = " ".join(str(text).split()).lower()
    try:
        value = float(collapsed)
    except ValueError:
        return collapsed
    if value.is_integer():
        return str(int(value))
    return repr(value)


def option_hit(gold_answer, predicted_options) -> bool:
    gold = normalize_answer(gold_answer)
    return any(normalize_answer(o) == gold for o in predicted_options)


def hits_at_k(gold_answers, predicted_option_sets, k: int):
    if not isinstance(k, int) or isinstance(k, bool):
        raise ValueError(f"k must be an int, got {k!r}")
    if k < 0:
        raise ValueError(f"k must be >= 0, got {k}")
    golds = list(gold_answers)
    option_sets = list(predicted_option_sets)
    if len(golds) != len(option_sets):
        raise ValueError("length mismatch")
    if k == 0:
        return [False] * len(golds)
    return [option_hit(g, list(o)[:k]) for g, o in zip(golds, option_sets)]


def option_set_recall_at_k(gold_answers, predicted_option_sets, k: int) -> float:
    hits = hits_at_k(gold_answers, predicted_option_sets, k)
    if not hits:
        return 0.0
    return sum(hits) / len(hits)


# ------------------------------------------------- architecture (src/candid, same semantics)


class OptionQueryModule(nn.Module):
    def __init__(self, dim: int, n_options: int, n_heads: int = 8, seed: int = 0) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.n_options = n_options
        self.dim = dim
        self.query_embed = nn.Parameter(torch.randn(n_options, dim, generator=g) * 0.1)
        self.cross_attn = nn.MultiheadAttention(dim, n_heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, pooled: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        B = pooled.shape[0]
        q = self.query_embed.unsqueeze(0).expand(B, -1, -1) + pooled.unsqueeze(1)
        attn_out, _ = self.cross_attn(q, memory, memory)
        h = self.norm1(q + attn_out)
        return self.norm2(h + self.mlp(h))


class OptionDistributionHead(nn.Module):
    def __init__(self, dim: int, seed: int = 0) -> None:
        super().__init__()
        self.scorer = nn.Sequential(nn.Linear(dim, dim), nn.Tanh(), nn.Linear(dim, 1))
        self.abstain_mlp = nn.Sequential(nn.Linear(2 * dim, dim), nn.GELU(), nn.Linear(dim, 1))
        torch.manual_seed(seed)
        for m in list(self.scorer.modules()) + list(self.abstain_mlp.modules()):
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.05)
                nn.init.zeros_(m.bias)

    def forward(self, option_reprs: torch.Tensor, pooled: torch.Tensor) -> torch.Tensor:
        opt_scores = self.scorer(option_reprs).squeeze(-1)
        ctx = torch.cat([pooled, option_reprs.mean(dim=1)], dim=-1)
        abst = self.abstain_mlp(ctx).squeeze(-1)
        return torch.cat([opt_scores, abst.unsqueeze(1)], dim=1)


class OpenPrototypeBank(nn.Module):
    """Learned open-vocabulary option inventory: E prototype vectors (E, D).

    Shaped ONLY by train golds (contrastive pull toward each batch gold's
    nearest prototype + input-to-gold-proto alignment). Holds no text; the
    phrase table is used purely as a string readout at eval time.
    """

    def __init__(self, dim: int, n_proto: int = 512, seed: int = 0) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(seed + 7919)
        self.proto = nn.Parameter(torch.randn(n_proto, dim, generator=g) * 0.05)

    def forward(self) -> torch.Tensor:
        return self.proto


def set_loss_effective(option_reprs, dist_logits, target_embs, lambda_brier=0.5) -> dict:
    """Repo set_loss, K>T path only (D1): per-target greedy slot assignment."""
    B, K, D = option_reprs.shape
    T = target_embs.shape[1]
    assert T <= K
    dev = dist_logits.device
    logp_opt = F.log_softmax(dist_logits[:, :K].detach(), dim=1)
    cls_total, emb_total, brier_total = 0.0, 0.0, 0.0
    qn = F.normalize(option_reprs.detach().float(), dim=-1)
    tn = F.normalize(target_embs.detach().float(), dim=-1)
    all_slots = []
    for b in range(B):
        cost = torch.zeros(K, T)
        for i in range(K):
            for j in range(T):
                cos = float(((qn[b, i] * tn[b, j]).sum()).detach())
                cost[i, j] = float((-logp_opt[b, i]).detach()) + (1.0 - cos)
        slot_for_target, used = [], set()
        for j in range(T):
            cand = sorted(range(K), key=lambda i: float(cost[i, j]))
            slot_for_target.append(next(i for i in cand if i not in used))
            used.add(slot_for_target[-1])
        all_slots.append(slot_for_target)
        for j, i in enumerate(slot_for_target):
            cls_total += float((-logp_opt[b, i]).detach())
            cos = float(((qn[b, i] * tn[b, j]).sum()).detach())
            emb_total += 1.0 - cos
        p = F.softmax(dist_logits[b, :K].detach(), dim=0)
        onehot = torch.zeros(K, device=dev)
        onehot[slot_for_target[0] if T else 0] = 1.0
        brier_total += float((((p - onehot) ** 2).sum()).detach())
    n = max(B, 1)
    total = cls_total / n + emb_total / n + lambda_brier * brier_total / n
    return {"loss": total, "cls": cls_total / n, "emb": emb_total / n,
            "brier": brier_total / n, "slots": all_slots}


def _nll_for_T(logits: np.ndarray, labels: np.ndarray, T: float) -> float:
    z = logits / T
    z = z - z.max(axis=1, keepdims=True)
    exp = np.exp(z)
    probs = exp / exp.sum(axis=1, keepdims=True)
    p = probs[np.arange(len(labels)), labels]
    return float(-np.log(np.clip(p, 1e-12, 1.0)).mean())


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    lo, hi = float(np.log(0.05)), float(np.log(20.0))
    gr = (np.sqrt(5.0) - 1.0) / 2.0
    c = hi - gr * (hi - lo)
    d = lo + gr * (hi - lo)
    fc = _nll_for_T(logits, labels, float(np.exp(c)))
    fd = _nll_for_T(logits, labels, float(np.exp(d)))
    for _ in range(100):
        if fc < fd:
            hi, fd = d, fc
            d = c
            c = hi - gr * (hi - lo)
            fc = _nll_for_T(logits, labels, float(np.exp(c)))
        else:
            lo, fc = c, fd
            c = d
            d = lo + gr * (hi - lo)
            fd = _nll_for_T(logits, labels, float(np.exp(d)))
    return float(np.exp((lo + hi) / 2.0))


def fit_qhat(cal_probs: np.ndarray, cal_labels: np.ndarray, alpha=0.1) -> float:
    cal_probs = np.asarray(cal_probs, dtype=np.float64)
    cal_labels = np.asarray(cal_labels, dtype=np.int64)
    p_true = cal_probs[np.arange(len(cal_labels)), cal_labels]
    scores = 1.0 - p_true
    n = len(scores)
    level = min(max(float(np.ceil((n + 1) * (1.0 - alpha)) / n), 0.0), 1.0)
    return float(np.quantile(scores, level, method="higher"))


# ---------------------------------------------------------------- data specs (N01 pins, verbatim)


FAMILY_SPECS = {
    "sst2": ("stanfordnlp/sst2", "default",
             "8d51e7e4887a4caaa95b3fbebbf53c0490b58bbb",
             ("train", 0, None), ("train", None, None), ("validation", 8, None), "evaluation"),
    "arc_challenge": ("allenai/ai2_arc", "ARC-Challenge",
                      "210d026faf9955652af8916fad021475a3f00453",
                      ("train", 0, None), ("train", None, None), ("test", 8, None), "evaluation"),
    "hellaswag": ("Rowan/hellaswag", "default",
                  "218ec52e09a7e7462a5400043bb9a69a41d06b76",
                  ("train", 0, None), ("train", None, None), ("validation", 8, None), "evaluation"),
    "gsm8k": ("openai/gsm8k", "socratic",
              "740312add88f781978c0658806c59bc2815b9866",
              ("train", 0, None), ("train", None, None), ("test", 8, None), "simulation"),
    "cruxeval": ("cruxeval-org/cruxeval", "default",
                 "b96af0450242eb4da433032b90998f25588a5d0f",
                 ("test", None, None), ("test", None, None), ("test", 0, None), "simulation"),
    "humaneval": ("openai/openai_humaneval", "openai_humaneval",
                  "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544",
                  ("test", None, None), ("test", None, None), ("test", 0, None), "simulation"),
}

REGIMES = {"eval": ["sst2", "arc_challenge", "hellaswag"],
           "sim": ["gsm8k", "cruxeval", "humaneval"]}

BACKBONE_ID = "answerdotai/ModernBERT-base"


def gsm8k_gold(answer: str) -> str:
    m = re.search(r"####\s*(.+)", answer)
    assert m, f"no #### gold in {answer!r}"
    return m.group(1).strip()


def gsm8k_options(gold: str) -> list:
    value = float(gold)
    if value.is_integer():
        v = int(value)
        cands = [str(v), str(v + 1), str(v - 1), str(v * 2), str(v + 10)]
    else:
        cands = [gold, normalize_answer(str(value + 1)), normalize_answer(str(value - 1)),
                 normalize_answer(str(value * 2)), normalize_answer(str(value + 10))]
    opts = [cands[0]]
    for c in cands[1:]:
        if normalize_answer(c) not in {normalize_answer(o) for o in opts}:
            if value.is_integer() and int(c) < 0:
                continue
            opts.append(c)
    return opts


def gsm8k_items(raw_answer: str):
    m = re.search(r"####\s*(.+)", raw_answer)
    if not m:
        return None
    cleaned = m.group(1).strip().replace(",", "").replace(" ", "")
    try:
        value = float(cleaned)
    except ValueError:
        return None
    gold = str(int(value)) if value.is_integer() else repr(value)
    return gold, gsm8k_options(gold)


def with_retrieved_negatives(golds: list, width: int = 3) -> list:
    assert len(golds) > width
    out = []
    for i, g in enumerate(golds):
        opts = [g]
        for j in range(1, width + 1):
            c = golds[(i + j) % len(golds)]
            if c not in opts:
                opts.append(c)
        out.append(opts)
    return out


def rows_from_hf(family: str, hf_rows: list, subset: str) -> list:
    """Map raw HF rows to (input, gold, option_set) with fixture-identical rules."""
    rows = []
    if family == "sst2":
        names = ["negative", "positive"]
        for i, r in enumerate(hf_rows):
            rows.append({"input": r["sentence"], "gold": names[r["label"]],
                         "options": list(names), "sid": f"sst2-{subset}-{i}"})
    elif family == "arc_challenge":
        for r in hf_rows:
            texts, labels = r["choices"]["text"], r["choices"]["label"]
            gold = texts[labels.index(r["answerKey"])]
            rows.append({"input": r["question"], "gold": gold,
                         "options": list(texts), "sid": r["id"]})
    elif family == "hellaswag":
        for i, r in enumerate(hf_rows):
            gold = r["endings"][int(r["label"])]
            rows.append({"input": r["ctx"], "gold": gold,
                         "options": list(r["endings"]), "sid": f"hellaswag-{subset}-{i}"})
    elif family == "gsm8k":
        skipped = 0
        for i, r in enumerate(hf_rows):
            item = gsm8k_items(r["answer"])
            if item is None:
                skipped += 1
                continue
            gold, opts = item
            rows.append({"input": r["question"], "gold": gold,
                         "options": opts, "sid": f"gsm8k-{subset}-{i}"})
        if skipped:
            print(f"[gsm8k:{subset}] skipped {skipped} non-numeric gold rows", flush=True)
    elif family == "cruxeval":
        golds = [r["output"] for r in hf_rows]
        optsets = with_retrieved_negatives(golds)
        for i, r in enumerate(hf_rows):
            rows.append({"input": f"{r['code']}\n# call: f({r['input']})",
                         "gold": r["output"], "options": optsets[i], "sid": r["id"]})
    elif family == "humaneval":
        golds = [r["canonical_solution"] for r in hf_rows]
        optsets = with_retrieved_negatives(golds)
        for i, r in enumerate(hf_rows):
            rows.append({"input": r["prompt"], "gold": r["canonical_solution"],
          "options": optsets[i], "sid": r["task_id"]})
    for row in rows:
        rest = [o for o in row["options"] if normalize_answer(o) != normalize_answer(row["gold"])]
        row["targets"] = [row["gold"]] + rest
    return rows


@torch.no_grad()
def encode_texts(model, tok, texts, max_len, batch, device):
    embs, pooled = [], []
    for i in range(0, len(texts), batch):
        enc = tok(texts[i:i + batch], padding=True, truncation=True,
                  max_length=max_len, return_tensors="pt").to(device)
        out = model(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1).float()
        p = (out * mask).sum(1) / mask.sum(1).clamp_min(1e-6)
        embs.append(out.cpu())
        pooled.append(p.cpu())
        del enc, out
    return torch.cat(pooled, dim=0)


def diversity_penalty(option_reprs: torch.Tensor) -> torch.Tensor:
    """Mean squared off-diagonal cosine between the K slot vectors (with grad).

    Returns a scalar >= 0; 0 iff all slots are mutually orthogonal (or K < 2).
    """
    qn = F.normalize(option_reprs.float(), dim=-1)  # (B, K, D)
    K = qn.shape[1]
    if K < 2:
        return torch.zeros((), device=option_reprs.device)
    cos = qn @ qn.transpose(1, 2)  # (B, K, K)
    off = cos - torch.eye(K, device=cos.device).unsqueeze(0) * cos
    return (off ** 2).sum(dim=(1, 2)) / (K * (K - 1))


def distinct_decode(order_row, sim_row, phrases, normed_table):
    """Greedy distinct-phrase assignment for one input.

    Slots visited in `order_row` (descending scorer prob); each takes its
    highest-sim phrase whose normalized form is unused. Falls back to the
    raw argmax only when every table phrase is already used (table < K).
    Returns the ranked deduped phrase list (length <= K).
    """
    seen, ranked = set(), []
    for k in order_row:
        sims = sim_row[k]
        best = None
        for j in np.argsort(-sims):
            if normed_table[j] not in seen:
                best = j
                break
        if best is None:
            best = int(np.argmax(sims))
        if normed_table[best] not in seen:
            seen.add(normed_table[best])
            ranked.append(phrases[best])
    return ranked


def run_variant(variant, args, fams, train_rows, cal_rows, eval_rows,
                phrases, phrase_embs_n, phrase_normed, tok, enc, device, dim):
    """Train + evaluate one variant. Returns the metrics payload dict."""
    t0 = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    K = args.n_options

    queries = OptionQueryModule(dim=dim, n_options=K, n_heads=8,
                                seed=args.seed).to(device)
    head = OptionDistributionHead(dim=dim, seed=args.seed).to(device)
    bank = None
    params = list(queries.parameters()) + list(head.parameters())
    if variant == "openbank":
        bank = OpenPrototypeBank(dim=dim, n_proto=args.n_proto, seed=args.seed).to(device)
        params = params + list(bank.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr)

    pool = [(fam, r) for fam in fams for r in train_rows[fam]]
    loss_hist, div_hist, proto_hist = [], [], []
    queries.train()
    head.train()
    if bank is not None:
        bank.train()
    for ep in range(args.epochs):
        tot, nb = 0.0, 0
        idx = torch.randperm(len(pool), generator=torch.Generator().manual_seed(args.seed + ep)).tolist()
        for s in range(0, len(pool), args.batch):
            chunk = [pool[i] for i in idx[s:s + args.batch]]
            texts = [r["input"] for _, r in chunk]
            enc_in = tok(texts, padding=True, truncation=True, max_length=args.max_input_len,
                         return_tensors="pt").to(device)
            h = enc(**enc_in).last_hidden_state
            mask = enc_in["attention_mask"].unsqueeze(-1).float()
            pooled = (h * mask).sum(1) / mask.sum(1).clamp_min(1e-6)
            opt_vec = queries(pooled, h)
            logits = head(opt_vec, pooled)
            with torch.no_grad():
                T = max(len(r["targets"]) for _, r in chunk)
                T = min(T, K)
                tembs = []
                for _, r in chunk:
                    tg = r["targets"][:T]
                    tg = tg + [tg[0]] * (T - len(tg))
                    tembs.append(encode_texts(enc, tok, tg, args.max_phrase_len, 32, device))
                tembs = torch.stack(tembs, dim=0).to(device)
            out = set_loss_effective(opt_vec, logits, tembs)
            opt.zero_grad()
            logp_opt = F.log_softmax(logits[:, :K], dim=1)
            qn = F.normalize(opt_vec.float(), dim=-1)
            cls_t, emb_t, brier_t = 0.0, 0.0, 0.0
            for b_i, slots in enumerate(out["slots"]):
                tn = F.normalize(tembs[b_i].float(), dim=-1)
                for j, i in enumerate(slots):
                    cls_t = cls_t - logp_opt[b_i, i]
                    emb_t = emb_t + (1.0 - (qn[b_i, i] * tn[j]).sum())
                p = F.softmax(logits[b_i, :K], dim=0)
                onehot = torch.zeros(K, device=device)
                onehot[slots[0]] = 1.0
                brier_t = brier_t + ((p - onehot) ** 2).sum()
            n_b = max(len(chunk), 1)
            loss_d = (cls_t + emb_t + 0.5 * brier_t) / n_b
            div_t = None
            if variant == "diverse":
                div_t = diversity_penalty(opt_vec).mean()
                loss_d = loss_d + args.lambda_div * div_t
            proto_t = None
            if bank is not None:
                # Train-gold-shaped only: nearest-proto pull + input alignment.
                with torch.no_grad():
                    gold_txt = [r["gold"] for _, r in chunk]
                    ge = encode_texts(enc, tok, gold_txt, args.max_phrase_len, 32, device).to(device)
                    gn = F.normalize(ge.float(), dim=-1)
                    pn = F.normalize(bank().float(), dim=-1)
                    assign = (gn @ pn.T).argmax(dim=1)
                pa = F.normalize(bank().float(), dim=-1)[assign]  # (B, D)
                proto_t = (1.0 - (gn * pa).sum(dim=1)).mean() + \
                    0.5 * (1.0 - (F.normalize(pooled.float(), dim=-1) * pa).sum(dim=1)).mean()
                loss_d = loss_d + args.lambda_proto * proto_t
            loss_d.backward()
            opt.step()
            tot += float(loss_d.detach().cpu())
            if div_t is not None:
                div_hist.append(float(div_t.detach().cpu()))
            if proto_t is not None:
                proto_hist.append(float(proto_t.detach().cpu()))
            nb += 1
            del enc_in, h, opt_vec, logits, tembs
        loss_hist.append(tot / max(nb, 1))
        print(f"[{variant}][train] epoch={ep} mean_loss={loss_hist[-1]:.4f}", flush=True)

    # ---- calibration fit on disjoint cal split (slot-index labels, N01 semantics)
    queries.eval()
    head.eval()
    if bank is not None:
        bank.eval()
    cal_texts = [r["input"] for fam in fams for r in cal_rows[fam]]
    cal_golds = [r["gold"] for fam in fams for r in cal_rows[fam]]
    cal_logits_list, cal_labels = [], []
    with torch.no_grad():
        for s in range(0, len(cal_texts), args.batch):
            texts = cal_texts[s:s + args.batch]
            golds_b = cal_golds[s:s + args.batch]
            enc_in = tok(texts, padding=True, truncation=True, max_length=args.max_input_len,
                         return_tensors="pt").to(device)
            h = enc(**enc_in).last_hidden_state
            mask = enc_in["attention_mask"].unsqueeze(-1).float()
            pooled = (h * mask).sum(1) / mask.sum(1).clamp_min(1e-6)
            opt_vec = queries(pooled, h)
            logits = head(opt_vec, pooled)
            cal_logits_list.append(logits.cpu().numpy())
            ge = encode_texts(enc, tok, golds_b, args.max_phrase_len, 32, device).to(device)
            qn = F.normalize(opt_vec.float(), dim=-1)
            gn = F.normalize(ge.float(), dim=-1)
            sim = torch.einsum("bkd,bd->bk", qn, gn)
            cal_labels.extend(sim.argmax(dim=1).cpu().tolist())
            del enc_in, h, opt_vec, ge
    cal_logits = np.concatenate(cal_logits_list, axis=0)
    cal_labels = np.array(cal_labels, dtype=np.int64)
    temperature = fit_temperature(cal_logits, cal_labels)
    cal_probs = np.exp((cal_logits - cal_logits.max(axis=1, keepdims=True)) / temperature)
    cal_probs = cal_probs / cal_probs.sum(axis=1, keepdims=True)
    qhat = fit_qhat(cal_probs, cal_labels, alpha=0.1)
    print(f"[{variant}][cal] n={len(cal_labels)} T={temperature:.3f} qhat={qhat:.4f}", flush=True)

    # ---- eval per family
    KLIST = [1, 2, 4, 8, 16]
    per_family = {}
    proto_map = None
    if bank is not None:
        with torch.no_grad():
            pn = F.normalize(bank().float(), dim=-1).cpu()
            proto_map = (pn @ phrase_embs_n.T.cpu()).argmax(dim=1).tolist()
    with torch.no_grad():
        for fam in fams:
            rows = eval_rows[fam]
            texts = [r["input"] for r in rows]
            golds = [r["gold"] for r in rows]
            # P04 D4: one flattened option-encode pass per family; per-row
            # cosine argmax values are unchanged (batching only).
            offsets = [0]
            for r in rows:
                offsets.append(offsets[-1] + len(r["options"]))
            flat_embs = encode_texts(enc, tok, [o for r in rows for o in r["options"]],
                                     args.max_phrase_len, 256, device)
            flat_n = F.normalize(flat_embs.float(), dim=1).cpu()
            del flat_embs
            base_correct = 0
            for s in range(0, len(rows), args.batch):
                tb = texts[s:s + args.batch]
                enc_in = tok(tb, padding=True, truncation=True, max_length=args.max_input_len,
                             return_tensors="pt").to(device)
                h = enc(**enc_in).last_hidden_state
                mask = enc_in["attention_mask"].unsqueeze(-1).float()
                pooled = (h * mask).sum(1) / mask.sum(1).clamp_min(1e-6)
                pn = F.normalize(pooled.float(), dim=1).cpu()
                for b_i, r in enumerate(rows[s:s + args.batch]):
                    lo, hi = offsets[s + b_i], offsets[s + b_i + 1]
                    sim = pn[b_i] @ flat_n[lo:hi].T
                    if normalize_answer(r["options"][int(sim.argmax())]) == normalize_answer(r["gold"]):
                        base_correct += 1
                del enc_in, h, pooled
            baseline_acc = base_correct / max(len(rows), 1)
            pred_sets, top1, abst = [], [], 0
            uniq_counts = []
            table_repeat_fallbacks = 0
            for s in range(0, len(rows), args.batch):
                tb = texts[s:s + args.batch]
                enc_in = tok(tb, padding=True, truncation=True, max_length=args.max_input_len,
                             return_tensors="pt").to(device)
                h = enc(**enc_in).last_hidden_state
                mask = enc_in["attention_mask"].unsqueeze(-1).float()
                pooled = (h * mask).sum(1) / mask.sum(1).clamp_min(1e-6)
                if variant == "openbank":
                    assert proto_map is not None
                    pn = F.normalize(bank().float(), dim=-1)
                    qn_in = F.normalize(pooled.float(), dim=-1)
                    rank = torch.argsort(-(qn_in @ pn.T), dim=1).cpu().tolist()
                    # Abstention still comes from the jointly trained scorer
                    # head (same calibration semantics as control); only the
                    # option RANKING comes from the prototype bank.
                    opt_vec = queries(pooled, h)
                    logits = head(opt_vec, pooled).cpu().numpy()
                    z = (logits - logits.max(axis=1, keepdims=True)) / temperature
                    e = np.exp(z)
                    probs = e / e.sum(axis=1, keepdims=True)
                    thresh = 1.0 - qhat
                    for b_i in range(len(tb)):
                        cand_phrases = [phrases[proto_map[e]] for e in rank[b_i][:K]]
                        seen, ded = set(), []
                        for p in cand_phrases:
                            nnorm = normalize_answer(p)
                            if nnorm not in seen:
                                seen.add(nnorm)
                                ded.append(p)
                        pred_sets.append(ded)
                        uniq_counts.append(len(ded))
                        top1.append(ded[0] if ded else "__none__")
                        pred_set = set(np.flatnonzero(probs[b_i] >= thresh).tolist())
                        if len(pred_set) != 1:
                            abst += 1
                    del enc_in, h
                    continue
                opt_vec = queries(pooled, h)
                logits = head(opt_vec, pooled).cpu().numpy()
                z = (logits - logits.max(axis=1, keepdims=True)) / temperature
                e = np.exp(z)
                probs = e / e.sum(axis=1, keepdims=True)
                order = np.argsort(-probs[:, :K], axis=1)
                qn = F.normalize(opt_vec.float(), dim=-1).cpu() @ phrase_embs_n.T
                slot_phrase = qn.argmax(dim=-1).tolist()
                sims = qn.numpy()
                thresh = 1.0 - qhat
                for b_i in range(len(tb)):
                    if variant == "diverse":
                        ranked = distinct_decode(order[b_i].tolist(), sims[b_i],
                                                 phrases, phrase_normed)
                        if len(ranked) < K:
                            table_repeat_fallbacks += 1
                    else:
                        ranked_all = [phrases[slot_phrase[b_i][k]] for k in order[b_i].tolist()]
                        seen, ranked = set(), []
                        for p in ranked_all:
                            nnorm = normalize_answer(p)
                            if nnorm not in seen:
                                seen.add(nnorm)
                                ranked.append(p)
                    pred_sets.append(ranked)
                    uniq_counts.append(len(ranked))
                    top1.append(ranked[0] if ranked else "__none__")
                    pred_set = set(np.flatnonzero(probs[b_i] >= thresh).tolist())
                    if len(pred_set) != 1:
                        abst += 1
                del enc_in, h, opt_vec
            fam_out = {"n": len(rows), "closed_set_baseline_acc": baseline_acc,
                       "gold_given_ceiling": baseline_acc,
                       "abstention_rate": abst / max(len(rows), 1),
                       "mean_unique_options": float(np.mean(uniq_counts)) if uniq_counts else 0.0,
                       "leak_gold_in_table_frac": None,  # filled by caller (shared audit)
                       "table_repeat_fallbacks": table_repeat_fallbacks,
                       "at_k": {}}
            for k in KLIST:
                rec = option_set_recall_at_k(golds, pred_sets, k)
                hits = hits_at_k(golds, pred_sets, k)
                hit_idx = [i for i, h_ in enumerate(hits) if h_]
                correct = [normalize_answer(t) == normalize_answer(g)
                           for t, g in zip(top1, golds)]
                acc = float(np.mean(correct)) if correct else 0.0
                cond = (float(np.mean([correct[i] for i in hit_idx])) if hit_idx else None)
                fam_out["at_k"][str(k)] = {"recall": rec, "accuracy": acc,
                                           "cond_acc_given_recall": cond,
                                           "oracle_ceiling": rec, "n_hits": len(hit_idx)}
            per_family[fam] = fam_out
            print(f"[{variant}][eval:{fam}] " + json.dumps(fam_out), flush=True)

    wall = time.time() - t0
    return {"per_family": per_family, "wall_seconds": wall, "loss_per_epoch": loss_hist,
            "mean_div_penalty": float(np.mean(div_hist)) if div_hist else None,
            "mean_proto_loss": float(np.mean(proto_hist)) if proto_hist else None,
            "temperature": temperature, "qhat": qhat}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--regime", choices=["eval", "sim"], default="eval")
    ap.add_argument("--variants", default="control",
                    help="comma-separated subset of control,diverse,openbank")
    ap.add_argument("--outdir", default="/content/n03_out")
    ap.add_argument("--only-family", default=None)
    ap.add_argument("--n-train", type=int, default=1500)
    ap.add_argument("--n-cal", type=int, default=100)
    ap.add_argument("--n-eval", type=int, default=1000000)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--n-options", type=int, default=16)
    ap.add_argument("--n-proto", type=int, default=512)
    ap.add_argument("--lambda-div", type=float, default=1.0)
    ap.add_argument("--lambda-proto", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-input-len", type=int, default=256)
    ap.add_argument("--max-phrase-len", type=int, default=128)
    ap.add_argument("--phrase-cap", type=int, default=6000)
    args = ap.parse_args()
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    for v in variants:
        assert v in ("control", "diverse", "openbank"), f"unknown variant {v!r}"

    t_all = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    from datasets import load_dataset  # noqa: E402
    from transformers import AutoModel, AutoTokenizer  # noqa: E402

    fams = [args.only_family] if args.only_family else REGIMES[args.regime]
    train_rows, cal_rows, eval_rows = {}, {}, {}
    revisions_used = {}
    for fam in fams:
        hf_id, config, rev, _, _, _, _ = FAMILY_SPECS[fam]
        try:
            ds = load_dataset(hf_id, config, revision=rev, trust_remote_code=False)
            revisions_used[fam] = rev
        except Exception as e:
            print(f"[{fam}] revision pin failed ({e}); retrying without pin", flush=True)
            ds = load_dataset(hf_id, config, trust_remote_code=False)
            revisions_used[fam] = "UNPINNED_FALLBACK"
        if fam in ("sst2", "arc_challenge", "hellaswag", "gsm8k"):
            L = len(ds["train"])
            want_cal = 60 if fam == "arc_challenge" else args.n_cal
            n_tr = max(min(args.n_train, L - want_cal - 1), 1)
            n_ca = max(min(want_cal, L - n_tr - 1), 0)
            tr = ds["train"].select(range(0, n_tr))
            ca = ds["train"].select(range(n_tr, n_tr + n_ca)) if n_ca else []
            evkey = "validation" if fam in ("sst2", "hellaswag") else "test"
            ev = ds[evkey].select(range(8, min(8 + args.n_eval, len(ds[evkey]))))
            train_rows[fam] = rows_from_hf(fam, list(tr), "train")
            cal_rows[fam] = rows_from_hf(fam, list(ca), "cal")
            eval_rows[fam] = rows_from_hf(fam, list(ev), "eval")
        elif fam == "cruxeval":
            E = min(args.n_eval, 400)
            N = min(args.n_train, 360)
            C = min(args.n_cal, 40)
            eval_rows[fam] = rows_from_hf(fam, list(ds["test"].select(range(0, E))), "eval")
            train_rows[fam] = rows_from_hf(fam, list(ds["test"].select(range(E, E + N))), "train")
            cal_rows[fam] = rows_from_hf(fam, list(ds["test"].select(range(E + N, E + N + C))), "cal")
        elif fam == "humaneval":
            E = min(args.n_eval, 84)
            rest = 164 - E
            N = min(args.n_train, rest - 20)
            C = rest - N
            eval_rows[fam] = rows_from_hf(fam, list(ds["test"].select(range(0, E))), "eval")
            train_rows[fam] = rows_from_hf(fam, list(ds["test"].select(range(E, E + N))), "train")
            cal_rows[fam] = rows_from_hf(fam, list(ds["test"].select(range(E + N, E + N + C))), "cal")
        print(f"[{fam}] n_train={len(train_rows[fam])} n_cal={len(cal_rows[fam])} "
              f"n_eval={len(eval_rows[fam])} rev={revisions_used[fam]}", flush=True)

    tok = AutoTokenizer.from_pretrained(BACKBONE_ID)
    enc = AutoModel.from_pretrained(BACKBONE_ID).to(device).eval()
    for p in enc.parameters():
        p.requires_grad_(False)
    dim = enc.config.hidden_size
    print(f"[model] backbone={BACKBONE_ID} hidden={dim} device={device}", flush=True)

    # Phrase table from TRAIN option sets only (never eval golds by construction).
    phrases = []
    for fam in fams:
        for r in train_rows[fam]:
            for o in r["options"]:
                if o not in phrases:
                    phrases.append(o)
                if len(phrases) >= args.phrase_cap:
                    break
            if len(phrases) >= args.phrase_cap:
                break
    phrase_embs = encode_texts(enc, tok, phrases, args.max_phrase_len, 32, device)
    phrase_embs_n = F.normalize(phrase_embs.float(), dim=1)
    phrase_normed = [normalize_answer(p) for p in phrases]
    print(f"[phrases] table_size={len(phrases)}", flush=True)

    # Leak audit: normalized eval gold present in normalized table?
    # Construction guarantee: table rows come from TRAIN splits only; eval
    # rows (validation/test ranges, or disjoint test ranges) never enter.
    table_norm = {normalize_answer(p) for p in phrases}
    leak = {}
    for fam in fams:
        hits = sum(1 for r in eval_rows[fam] if normalize_answer(r["gold"]) in table_norm)
        leak[fam] = {"n_eval": len(eval_rows[fam]), "gold_in_table": hits,
                     "fraction": hits / max(len(eval_rows[fam]), 1)}

    os.makedirs(args.outdir, exist_ok=True)
    with open(os.path.join(args.outdir, f"phrases_{args.regime}.json"), "w") as f:
        json.dump({"backbone": BACKBONE_ID, "phrases": phrases}, f)

    for variant in variants:
        res = run_variant(variant, args, fams, train_rows, cal_rows, eval_rows,
                          phrases, phrase_embs_n, phrase_normed, tok, enc, device, dim)
        for fam in fams:
            res["per_family"][fam]["leak_gold_in_table_frac"] = leak[fam]["fraction"]
        payload = {"variant": variant, "regime": args.regime, "families": fams,
                   "backbone": BACKBONE_ID, "backbone_frozen": True,
                   "n_options": args.n_options, "n_proto": args.n_proto if variant == "openbank" else None,
                   "lambda_div": args.lambda_div if variant == "diverse" else None,
                   "lambda_proto": args.lambda_proto if variant == "openbank" else None,
                   "revisions": revisions_used,
                   "train_counts": {f: len(train_rows[f]) for f in fams},
                   "cal_counts": {f: len(cal_rows[f]) for f in fams},
                   "eval_counts": {f: len(eval_rows[f]) for f in fams},
                   "loss_per_epoch": res["loss_per_epoch"],
                   "mean_div_penalty": res["mean_div_penalty"],
                   "mean_proto_loss": res["mean_proto_loss"],
                   "temperature": res["temperature"], "qhat": res["qhat"],
                   "phrase_table_size": len(phrases), "leak_audit": leak,
                   "per_family": res["per_family"], "wall_seconds": res["wall_seconds"],
                   "seed": args.seed, "epochs": args.epochs}
        with open(os.path.join(args.outdir, f"metrics_{args.regime}_{variant}.json"), "w") as f:
            json.dump(payload, f, indent=2)
        with open(os.path.join(args.outdir, f"config_{args.regime}_{variant}.json"), "w") as f:
            json.dump({"backbone": BACKBONE_ID, "frozen": True, "dim": dim,
                       "variant": variant, "n_options": args.n_options,
                       "seed": args.seed, "args": vars(args)}, f, indent=2)
        print("COMPACT_JSON=" + json.dumps(
            {"regime": args.regime, "variant": variant,
             "wall_s": round(res["wall_seconds"], 1),
             "loss": [round(x, 4) for x in res["loss_per_epoch"]],
             "unique": {f: round(d["mean_unique_options"], 3) for f, d in res["per_family"].items()},
             "recall16": {f: d["at_k"]["16"]["recall"] for f, d in res["per_family"].items()},
             "acc": {f: d["at_k"]["16"]["accuracy"] for f, d in res["per_family"].items()}}),
            flush=True)

    print(f"[done] all_variants={variants} total_wall_s={round(time.time() - t_all, 1)}", flush=True)


if __name__ == "__main__":
    main()
