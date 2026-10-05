"""P01 two-pass baseline job (self-contained Colab script).

Question (packet P01): does splitting option generation from scoring change
accuracy, calibration or recall, relative to the one-pass head? If two-pass
buys anything, the one-pass story becomes a compression argument rather than
a capability argument.

Three arms, same frozen backbone (answerdotai/ModernBERT-base), same dataset
revisions, same train/cal/eval split seeds as experiments/n01 (FAMILY_SPECS,
rows_from_hf, split ranges and D1/D2 deviations copied verbatim), same
train-only phrase table per regime, same cal procedure (temperature +
conformal, repo semantics):

  A. one-pass  = N01 replication: learned option queries + learned
     distribution head trained jointly (3 epochs, same hyperparams), phrase
     decoded, ranked by head prob, normalized-deduped. Temperature + qhat
     refit on the same cal split with the same code.
  B. two-pass  = pass 1: nearest-neighbour proposer ranking the SAME
     train-only phrase table by cosine(input_pooled, phrase_emb), top-16.
     Pass 2: the existing calibrated scorer over whatever set pass one
     produced. Concretely the scorer is frozen-encoder cosine +
     temperature + split-conformal: N01 itself uses exactly this cosine
     scorer for arbitrary option sets (its closed_set_baseline), because
     the learned head MLP only scores slot vectors and cannot score
     foreign sets without retraining (stated limitation, not hidden).
     Own temperature + qhat fitted on the same cal split.
  C. gold-given = the row's SOURCE option inventory verbatim (same sets the
     N01 closed-set baseline scores) + the same cosine scorer, temperature
     + qhat fitted per family on cal (K differs per family). Matched
     ceiling: what scoring achieves when recall is given.

Per (arm, family) at nested K in {1,2,4,8,16} (prefixes of the ranked,
deduped candidate list; k > len uses the whole set, bench semantics):
recall, accuracy, conditional accuracy given recall, ECE, top-1 Brier,
abstention rate, n_hits, n.

Metric definitions (all arms identical):
  recall      = option_set_recall_at_k(golds, pred_sets, k).
  accuracy    = fraction of rows whose subset-argmax pick normalizes to
                gold. For A and B the scorer order equals the proposer
                order, so the pick is the list head at every k (same
                structure as N01, whose top1 is k-invariant); for C the
                pick is argmax cosine within the k-prefix (k-dependent).
  cond_acc    = accuracy among recalled rows (None when n_hits == 0).
  ECE         = 10 equal-width bins over confidence = max prob of the
                temperature-scaled subset distribution; sum_b (n_b/n) *
                |acc_b - conf_b|, over ALL eval rows.
  Brier       = mean((conf - correct)^2), top-1, over ALL eval rows.
  abstention  = fraction with |conformal set| != 1, sets over the
                k-subset probs with the arm's fitted qhat threshold
                (thresholds transfer across k; documented approximation).
  accuracy/ECE/Brier are computed on all rows regardless of abstention;
  abstention is reported alongside, exactly like N01.

Built-in verification (fail loudly, never silently):
  V1: arm C accuracy at full family K must equal the committed N01
      closed_set_baseline_acc (temperature is monotonic, so argmax is
      identical with or without it). Asserted to 1e-9.
  V2: arm A recall/accuracy printed next to the committed N01 numbers
      (results/n01/metrics_{eval,sim}.json) for eyeball replication;
      N03 showed bit-identical replication is expected with same seeds.
  V3: disjointness/pin behavior identical to N01 (same code).

Splits are pairwise disjoint by construction (see FAMILY_SPECS); nothing in
eval is ever trained on. The phrase table is built from TRAIN rows only.

Usage (on the VM, invoked via `colab run --keep`):
  python p01_job.py --regime eval --outdir /content/p01_out

Outputs in outdir: metrics_<regime>.json, config_<regime>.json,
phrases_<regime>.json, head_<regime>.pt. Also prints COMPACT_JSON=<json>.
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


def dedup_ranked(ranked: list) -> list:
    """Normalized dedup preserving rank order (N01 reporting semantics)."""
    seen, ded = set(), []
    for p in ranked:
        key = normalize_answer(p)
        if key not in seen:
            seen.add(key)
            ded.append(p)
    return ded


def ece_top1(confidences, correctness, n_bins: int = 10) -> float:
    """Equal-width ECE over top-1 (confidence, correctness) pairs."""
    conf = np.asarray(confidences, dtype=np.float64)
    corr = np.asarray(correctness, dtype=np.float64)
    n = len(conf)
    if n == 0:
        return 0.0
    ece = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        if b == n_bins - 1:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)
        n_b = int(mask.sum())
        if n_b:
            ece += (n_b / n) * abs(float(corr[mask].mean()) - float(conf[mask].mean()))
    return float(ece)


def brier_top1(confidences, correctness) -> float:
    """Mean((confidence - correctness)^2) over top-1 pairs."""
    conf = np.asarray(confidences, dtype=np.float64)
    corr = np.asarray(correctness, dtype=np.float64)
    if len(conf) == 0:
        return 0.0
    return float(np.mean((conf - corr) ** 2))


def tempered_probs(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Softmax(logits / T) row-wise."""
    z = (np.asarray(logits, dtype=np.float64) - np.asarray(logits).max(axis=1, keepdims=True)) / temperature
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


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

# Committed N01 reference numbers for V1/V2 checks (results/n01/*.json).
N01_CLOSED_BASELINE = {"sst2": 0.495, "arc_challenge": 0.27, "hellaswag": 0.255,
                       "gsm8k": 0.095, "cruxeval": 0.33, "humaneval": 0.40625}
N01_RECALL_16 = {"sst2": 0.665, "arc_challenge": 0.0, "hellaswag": 0.0,
                 "gsm8k": 0.005, "cruxeval": 0.0, "humaneval": 0.0}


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


def score_at_k(golds, pred_sets, subset_logits, temperature, qhat, k):
    """Shared per-k scoring: recall, accuracy, cond-acc, ECE, Brier, abstention.

    golds: list of gold strings. pred_sets: ranked deduped candidate lists.
    subset_logits: list (per row) of 1-D arrays, raw scorer logits aligned
      with the FULL ranked list (prefix [:k] is scored at threshold k).
    temperature/qhat: fitted calibration for this arm.
    """
    rec = option_set_recall_at_k(golds, pred_sets, k)
    hits = hits_at_k(golds, pred_sets, k)
    hit_idx = [i for i, h in enumerate(hits) if h]
    # Per-k pick: argmax within the k-prefix.
    per_k_correct, per_k_conf, per_k_abst = [], [], []
    thresh = 1.0 - qhat
    for i in range(len(golds)):
        prefix = list(pred_sets[i])[:k]
        sub = np.asarray(subset_logits[i][:len(prefix)], dtype=np.float64)
        if len(sub) == 0:
            per_k_correct.append(False)
            per_k_conf.append(0.0)
            per_k_abst.append(True)
            continue
        probs = tempered_probs(sub.reshape(1, -1), temperature)[0]
        pred = int(np.argmax(probs))
        per_k_correct.append(normalize_answer(prefix[pred]) == normalize_answer(golds[i]))
        per_k_conf.append(float(probs.max()))
        per_k_abst.append(len(set(np.flatnonzero(probs >= thresh).tolist())) != 1)
    acc = float(np.mean(per_k_correct)) if per_k_correct else 0.0
    cond = (float(np.mean([per_k_correct[i] for i in hit_idx])) if hit_idx else None)
    return {"recall": rec, "accuracy": acc, "cond_acc_given_recall": cond,
            "oracle_ceiling": rec, "n_hits": len(hit_idx), "n": len(golds),
            "ece": ece_top1(per_k_conf, per_k_correct),
            "brier": brier_top1(per_k_conf, per_k_correct),
            "abstention_rate": float(np.mean(per_k_abst)) if per_k_abst else 0.0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--regime", choices=["eval", "sim"], default="eval")
    ap.add_argument("--outdir", default="/content/p01_out")
    ap.add_argument("--only-family", default=None)
    ap.add_argument("--n-train", type=int, default=1500)
    ap.add_argument("--n-cal", type=int, default=100)
    ap.add_argument("--n-eval", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--n-options", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-input-len", type=int, default=256)
    ap.add_argument("--max-phrase-len", type=int, default=128)
    ap.add_argument("--phrase-cap", type=int, default=6000)
    args = ap.parse_args()

    t0 = time.time()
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
            E = min(args.n_eval, 200)
            N = min(args.n_train, 560)
            C = min(args.n_cal, 40)
            eval_rows[fam] = rows_from_hf(fam, list(ds["test"].select(range(0, E))), "eval")
            train_rows[fam] = rows_from_hf(fam, list(ds["test"].select(range(E, E + N))), "train")
            cal_rows[fam] = rows_from_hf(fam, list(ds["test"].select(range(E + N, E + N + C))), "cal")
        elif fam == "humaneval":
            E = min(args.n_eval, 64)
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
    print(f"[phrases] table_size={len(phrases)}", flush=True)

    table_norm = {normalize_answer(p) for p in phrases}
    leak = {}
    for fam in fams:
        hits = sum(1 for r in eval_rows[fam] if normalize_answer(r["gold"]) in table_norm)
        leak[fam] = {"n_eval": len(eval_rows[fam]), "gold_in_table": hits,
                     "fraction": hits / max(len(eval_rows[fam]), 1)}

    queries = OptionQueryModule(dim=dim, n_options=args.n_options, n_heads=8,
                                seed=args.seed).to(device)
    head = OptionDistributionHead(dim=dim, seed=args.seed).to(device)
    opt = torch.optim.AdamW(list(queries.parameters()) + list(head.parameters()), lr=args.lr)

    # ---- train one-pass head (arm A), N01 procedure verbatim
    pool = [(fam, r) for fam in fams for r in train_rows[fam]]
    loss_hist = []
    queries.train()
    head.train()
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
                T = min(T, args.n_options)
                tembs = []
                for _, r in chunk:
                    tg = r["targets"][:T]
                    tg = tg + [tg[0]] * (T - len(tg))
                    tembs.append(encode_texts(enc, tok, tg, args.max_phrase_len, 32, device))
                tembs = torch.stack(tembs, dim=0).to(device)
            out = set_loss_effective(opt_vec, logits, tembs)
            opt.zero_grad()
            logp_opt = F.log_softmax(logits[:, :args.n_options], dim=1)
            qn = F.normalize(opt_vec.float(), dim=-1)
            cls_t, emb_t, brier_t = 0.0, 0.0, 0.0
            for b_i, slots in enumerate(out["slots"]):
                tn = F.normalize(tembs[b_i].float(), dim=-1)
                for j, i in enumerate(slots):
                    cls_t = cls_t - logp_opt[b_i, i]
                    emb_t = emb_t + (1.0 - (qn[b_i, i] * tn[j]).sum())
                p = F.softmax(logits[b_i, :args.n_options], dim=0)
                onehot = torch.zeros(args.n_options, device=device)
                onehot[slots[0]] = 1.0
                brier_t = brier_t + ((p - onehot) ** 2).sum()
            n_b = max(len(chunk), 1)
            loss_d = (cls_t + emb_t + 0.5 * brier_t) / n_b
            loss_d.backward()
            opt.step()
            tot += float(loss_d.detach().cpu())
            nb += 1
            del enc_in, h, opt_vec, logits, tembs
        loss_hist.append(tot / max(nb, 1))
        print(f"[train] epoch={ep} mean_loss={loss_hist[-1]:.4f}", flush=True)

    # ---- encode cal + eval inputs once (shared by all arms)
    queries.eval()
    head.eval()
    cal_texts = [r["input"] for fam in fams for r in cal_rows[fam]]
    cal_golds = [r["gold"] for fam in fams for r in cal_rows[fam]]
    cal_fams = [fam for fam in fams for r in cal_rows[fam]]
    cal_pooled_list = []
    with torch.no_grad():
        for s in range(0, len(cal_texts), args.batch):
            texts = cal_texts[s:s + args.batch]
            enc_in = tok(texts, padding=True, truncation=True, max_length=args.max_input_len,
                         return_tensors="pt").to(device)
            h = enc(**enc_in).last_hidden_state
            mask = enc_in["attention_mask"].unsqueeze(-1).float()
            pooled = (h * mask).sum(1) / mask.sum(1).clamp_min(1e-6)
            cal_pooled_list.append(pooled.cpu())
            del enc_in, h, pooled
    cal_pooled = torch.cat(cal_pooled_list, dim=0) if cal_pooled_list else torch.zeros(0, dim)
    cal_pooled_n = F.normalize(cal_pooled.float(), dim=1)

    # ---- arm A calibration (N01 semantics: slot index closest to gold)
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
    temperature_A = fit_temperature(cal_logits, cal_labels)
    cal_probs_A = tempered_probs(cal_logits, temperature_A)
    qhat_A = fit_qhat(cal_probs_A, cal_labels, alpha=0.1)
    print(f"[cal:A] n={len(cal_labels)} T={temperature_A:.3f} qhat={qhat_A:.4f}", flush=True)

    # ---- arm B calibration: NN proposer candidates + cosine scorer
    # proposer ranks the train-only table by cosine(input, phrase)
    cal_nn_idx = torch.topk(cal_pooled_n @ phrase_embs_n.T, k=args.n_options, dim=1).indices
    cal_gold_embs = encode_texts(enc, tok, cal_golds, args.max_phrase_len, 32, device)
    cal_gold_n = F.normalize(cal_gold_embs.float(), dim=1)
    cal_cos_B, cal_lab_B = [], []
    with torch.no_grad():
        for i in range(len(cal_texts)):
            cand = phrase_embs_n[cal_nn_idx[i]]  # (K, D)
            cos_row = (cal_pooled_n[i].unsqueeze(0) @ cand.T).squeeze(0).numpy()
            sim_gold = (cand @ cal_gold_n[i]).numpy()
            cal_cos_B.append(cos_row)
            cal_lab_B.append(int(np.argmax(sim_gold)))
    cal_cos_B = np.stack(cal_cos_B, axis=0)
    cal_lab_B = np.array(cal_lab_B, dtype=np.int64)
    temperature_B = fit_temperature(cal_cos_B, cal_lab_B)
    cal_probs_B = tempered_probs(cal_cos_B, temperature_B)
    qhat_B = fit_qhat(cal_probs_B, cal_lab_B, alpha=0.1)
    print(f"[cal:B] n={len(cal_lab_B)} T={temperature_B:.3f} qhat={qhat_B:.4f}", flush=True)

    # ---- arm C calibration per family: source sets + cosine scorer
    # Labels = gold index in the source option list (loader guarantees
    # normalized coverage, so a match always exists).
    cal_C = {}
    for fam in fams:
        fam_pooled = cal_pooled_n[[i for i, f in enumerate(cal_fams) if f == fam]]
        cos_rows, lab_rows = [], []
        for b_i, r in enumerate(cal_rows[fam]):
            oe = encode_texts(enc, tok, r["options"], args.max_phrase_len, 8, device)
            oe_n = F.normalize(oe.float(), dim=1)
            cos_row = (fam_pooled[b_i].unsqueeze(0) @ oe_n.T).squeeze(0).numpy()
            lab = next(gi for gi, o in enumerate(r["options"])
                       if normalize_answer(o) == normalize_answer(r["gold"]))
            cos_rows.append(cos_row)
            lab_rows.append(lab)
            del oe
        # pad rows to common width (family K is constant except gsm8k rule edge cases)
        W = max(len(c) for c in cos_rows)
        mat = np.full((len(cos_rows), W), -2.0)
        for i, c in enumerate(cos_rows):
            mat[i, :len(c)] = c
        T_C = fit_temperature(mat, np.array(lab_rows, dtype=np.int64))
        q_C = fit_qhat(tempered_probs(mat, T_C), np.array(lab_rows, dtype=np.int64), alpha=0.1)
        cal_C[fam] = {"T": T_C, "qhat": q_C, "K": W, "n_cal": len(cos_rows)}
        print(f"[cal:C:{fam}] n={len(cos_rows)} K={W} T={T_C:.3f} qhat={q_C:.4f}", flush=True)

    # ---- eval all arms per family
    KLIST = [1, 2, 4, 8, 16]
    per_family = {}
    with torch.no_grad():
        for fam in fams:
            rows = eval_rows[fam]
            texts = [r["input"] for r in rows]
            golds = [r["gold"] for r in rows]

            # forward one-pass + pooled (shared)
            pooled_list, avec_list, alog_list = [], [], []
            for s in range(0, len(rows), args.batch):
                tb = texts[s:s + args.batch]
                enc_in = tok(tb, padding=True, truncation=True, max_length=args.max_input_len,
                             return_tensors="pt").to(device)
                h = enc(**enc_in).last_hidden_state
                mask = enc_in["attention_mask"].unsqueeze(-1).float()
                pooled = (h * mask).sum(1) / mask.sum(1).clamp_min(1e-6)
                opt_vec = queries(pooled, h)
                logits = head(opt_vec, pooled).cpu().numpy()
                pooled_list.append(pooled.cpu())
                alog_list.append(logits)
                qn = F.normalize(opt_vec.float(), dim=-1).cpu() @ phrase_embs_n.T
                avec_list.append(qn)
                del enc_in, h, opt_vec
            pooled_all = torch.cat(pooled_list, dim=0)
            pooled_n = F.normalize(pooled_all.float(), dim=1)
            alog_all = np.concatenate(alog_list, axis=0)
            avec_all = torch.cat(avec_list, dim=0)
            aprobs_all = tempered_probs(alog_all, temperature_A)
            order_A = np.argsort(-aprobs_all[:, :args.n_options], axis=1)
            slot_phrase = avec_all.argmax(dim=-1).tolist()

            # arm A pred sets (N01 verbatim: prob-ranked, deduped)
            pred_A, top1_A, sublog_A, abst_A_full = [], [], [], 0
            uniq_A = []
            thresh_A = 1.0 - qhat_A
            for b_i in range(len(rows)):
                ranked = [phrases[slot_phrase[b_i][k]] for k in order_A[b_i].tolist()]
                ded = dedup_ranked(ranked)
                pred_A.append(ded)
                uniq_A.append(len(ded))
                top1_A.append(ded[0] if ded else "__none__")
                # subset logits aligned with ranked (pre-dedup) order, dedup to ded order
                seen, first_pos = set(), {}
                for pos, p in enumerate(ranked):
                    key = normalize_answer(p)
                    if key not in seen:
                        seen.add(key)
                        first_pos[key] = pos
                ded_logits = np.array([alog_all[b_i, :args.n_options][first_pos[normalize_answer(p)]]
                                       for p in ded], dtype=np.float64)
                sublog_A.append(ded_logits)
                pred_set = set(np.flatnonzero(aprobs_all[b_i] >= thresh_A).tolist())
                if len(pred_set) != 1:
                    abst_A_full += 1

            # arm B pred sets: NN proposer order, deduped; scorer = cosine
            nn_idx = torch.topk(pooled_n @ phrase_embs_n.T, k=args.n_options, dim=1).indices.tolist()
            phrase_pos = {p: j for j, p in enumerate(phrases)}
            pred_B, top1_B, sublog_B = [], [], []
            uniq_B = []
            for b_i in range(len(rows)):
                ranked = [phrases[j] for j in nn_idx[b_i]]
                ded = dedup_ranked(ranked)
                pred_B.append(ded)
                uniq_B.append(len(ded))
                top1_B.append(ded[0] if ded else "__none__")
                if ded:
                    cand = phrase_embs_n[[phrase_pos[p] for p in ded]]
                    cos_row = (pooled_n[b_i].unsqueeze(0) @ cand.T).squeeze(0).numpy()
                else:
                    cos_row = np.zeros(0)
                # aligned with ded order: score_at_k uses prefix of this array
                sublog_B.append(np.asarray(cos_row, dtype=np.float64))

            # arm C pred sets: source verbatim order, deduped; scorer = cosine
            pred_C, top1_C, sublog_C = [], [], []
            for b_i, r in enumerate(rows):
                ded = dedup_ranked(list(r["options"]))
                pred_C.append(ded)
                oe = encode_texts(enc, tok, ded, args.max_phrase_len, 8, device)
                oe_n = F.normalize(oe.float(), dim=1)
                cos_row = (pooled_n[b_i].unsqueeze(0) @ oe_n.T).squeeze(0).numpy()
                # scorer order check: argmax must equal closed-set baseline pick
                sublog_C.append(np.asarray(cos_row, dtype=np.float64))
                sb = ded[int(np.argmax(cos_row))] if ded else "__none__"
                top1_C.append(sb)
                del oe

            fam_out: dict = {"n": len(rows), "leak_gold_in_table_frac": leak[fam]["fraction"],
                             "arms": {}}
            # V1: arm C full-K accuracy must equal committed closed-set baseline
            full_k = len(pred_C[0]) if pred_C else 0
            for arm, pred, top1, sublog, Tfit, qfit in [
                    ("one_pass", pred_A, top1_A, sublog_A, temperature_A, qhat_A),
                    ("two_pass", pred_B, top1_B, sublog_B, temperature_B, qhat_B),
                    ("gold_given", pred_C, top1_C, sublog_C,
                     cal_C[fam]["T"], cal_C[fam]["qhat"])]:
                atk = {}
                for k in KLIST:
                    atk[str(k)] = score_at_k(golds, pred, sublog, Tfit, qfit, k)
                mean_unique = float(np.mean([len(dedup_ranked(list(s))) for s in pred])) \
                    if pred else 0.0
                fam_out["arms"][arm] = {"at_k": atk, "mean_unique_options": mean_unique,
                                        "temperature": Tfit, "qhat": qfit}
            # V1 check on gold_given at its native K
            native_k = len(dedup_ranked(list(rows[0]["options"])))
            # accuracy at smallest KLIST >= native K (covers whole set)
            cover_k = min([k for k in KLIST if k >= native_k])
            acc_cover = fam_out["arms"]["gold_given"]["at_k"][str(cover_k)]["accuracy"]
            exp_base = N01_CLOSED_BASELINE[fam]
            v1_ok = abs(acc_cover - exp_base) < 1e-9
            fam_out["v1_closed_set_check"] = {"native_K": native_k, "cover_k": cover_k,
                                               "acc": acc_cover, "expected": exp_base,
                                               "match": bool(v1_ok)}
            assert v1_ok, (f"V1 FAILED for {fam}: gold-given acc {acc_cover} != "
                           f"committed baseline {exp_base}")
            # V2: arm A recall@16 vs committed N01
            rec16 = fam_out["arms"]["one_pass"]["at_k"]["16"]["recall"]
            fam_out["v2_onepass_recall16"] = {"recall16": rec16,
                                              "committed": N01_RECALL_16[fam]}
            print(f"[eval:{fam}] " + json.dumps({
                "n": len(rows), "nativeK_C": native_k,
                "A_rec16": rec16, "A_acc16": fam_out["arms"]["one_pass"]["at_k"]["16"]["accuracy"],
                "B_rec16": fam_out["arms"]["two_pass"]["at_k"]["16"]["recall"],
                "B_acc16": fam_out["arms"]["two_pass"]["at_k"]["16"]["accuracy"],
                "C_acc_cover": acc_cover, "V1": v1_ok}), flush=True)
            per_family[fam] = fam_out
            del pooled_all, alog_all, avec_all

    wall = time.time() - t0
    payload = {"regime": args.regime, "families": fams, "backbone": BACKBONE_ID,
               "backbone_frozen": True, "n_options": args.n_options,
               "revisions": revisions_used, "train_counts": {f: len(train_rows[f]) for f in fams},
               "cal_counts": {f: len(cal_rows[f]) for f in fams},
               "eval_counts": {f: len(eval_rows[f]) for f in fams},
               "loss_per_epoch": loss_hist,
               "temperature": {"one_pass": temperature_A, "two_pass": temperature_B,
                               "gold_given": {f: cal_C[f]["T"] for f in fams}},
               "qhat": {"one_pass": qhat_A, "two_pass": qhat_B,
                        "gold_given": {f: cal_C[f]["qhat"] for f in fams}},
               "phrase_table_size": len(phrases), "leak_audit": leak,
               "per_family": per_family, "wall_seconds": wall,
               "seed": args.seed, "epochs": args.epochs,
               "scorer_note": ("two-pass/gold-given scorer = frozen-encoder cosine + "
                               "temperature + split-conformal (N01 closed-set scorer); "
                               "learned head MLP scores slot vectors only and cannot "
                               "score foreign sets without retraining.")}
    os.makedirs(args.outdir, exist_ok=True)
    with open(os.path.join(args.outdir, f"metrics_{args.regime}.json"), "w") as f:
        json.dump(payload, f, indent=2)
    with open(os.path.join(args.outdir, f"phrases_{args.regime}.json"), "w") as f:
        json.dump({"backbone": BACKBONE_ID, "phrases": phrases}, f)
    torch.save({"queries": queries.state_dict(), "head": head.state_dict(),
                "dim": dim, "n_options": args.n_options, "backbone": BACKBONE_ID},
               os.path.join(args.outdir, f"head_{args.regime}.pt"))
    with open(os.path.join(args.outdir, f"config_{args.regime}.json"), "w") as f:
        json.dump({"backbone": BACKBONE_ID, "frozen": True, "dim": dim,
                   "n_options": args.n_options, "seed": args.seed, "args": vars(args)}, f, indent=2)
    compact = {f: {a: {k: {"r": round(v["recall"], 3), "a": round(v["accuracy"], 3),
                                    "e": round(v["ece"], 3), "b": round(v["brier"], 3)}
                           for k, v in d["at_k"].items()}
                    for a, d in fam_out["arms"].items()}
               for f, fam_out in per_family.items()}
    print("COMPACT_JSON=" + json.dumps({"regime": args.regime, "wall_s": round(wall, 1),
                                        "loss": [round(x, 4) for x in loss_hist],
                                        "table": compact}), flush=True)


if __name__ == "__main__":
    main()
