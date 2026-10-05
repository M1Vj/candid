"""N02 closed-set comparison arms (owned by this lane; nothing outside n02).

Three arms over the same six families with the same scorer, isolating the
effect of option-set construction (R@K) from scorer quality:

- ``oracle``: option set = [gold] only (K=1). R@K == 1 by construction;
  accuracy == 1 by construction (no wrong choice exists). The ceiling.
- ``realistic`` (gold-plus-distractors): option set = the fixture's own
  ``gold_option_set`` verbatim (K = 2..5 by family). R@K == 1 (the loader
  guarantees gold coverage). Accuracy = scorer's pick among K.
- ``random``: K random options guaranteed NOT to contain gold, K matched to
  the realistic arm's K for the same row. R@K == 0 by construction
  (verified; raises if violated). Exact-match accuracy == 0 by construction.

Interface mapping to the option-query arm (``CandidModel.decide`` returns
options + probs(K+1, last = noul/abstain) + abstain flag): ``decide``
below returns the same triple -- predicted option string, probs over the
presented options plus a zero abstain channel, abstain=False always --
except the options are caller-supplied (closed set) rather than generated.
Closed-set arms never abstain; this is stated, not hidden.

Scorer (same backbone family as the library): ``TinyBackbone``
(embedding-bag encoder, ``src/candid/backbone.py``, imported read-only)
over hash-tokenized text; option score = cosine(pooled(input),
pooled(option)) * SCALE, probs = softmax(temperature 1.0). The scorer is
UNCALIBRATED (no TemperatureScaler fit here; calibration discipline from
``src/candid`` is respected by making no calibrated claim). Randomness
(backbone init, random-option sampling, tie-breaking) is fully seeded.

No training, no downloads, CPU only, stdlib + torch + numpy only.
"""

from __future__ import annotations

import hashlib
import random as _random

import numpy as np
import torch
import torch.nn.functional as F

from candid.backbone import TinyBackbone

VOCAB_SIZE = 512
DIM = 32
SCALE = 5.0
MAX_TOKENS = 256

ARMS = ("oracle", "realistic", "random")


def tokenize(text: str, vocab_size: int = VOCAB_SIZE, max_tokens: int = MAX_TOKENS) -> list[int]:
    """Stable whitespace tokenizer: md5(token) % vocab (no hash randomization)."""
    toks = str(text).lower().split()[:max_tokens] or ["__empty__"]
    ids = []
    for tok in toks:
        digest = hashlib.md5(tok.encode("utf-8")).digest()
        ids.append(int.from_bytes(digest[:4], "little") % vocab_size)
    return ids


def make_backbone(seed: int) -> TinyBackbone:
    """Same backbone family as the library: embedding-bag encoder, seeded init."""
    return TinyBackbone(vocab_size=VOCAB_SIZE, dim=DIM, seed=seed)


@torch.no_grad()
def _pooled(backbone: TinyBackbone, text: str) -> torch.Tensor:
    ids = torch.tensor([tokenize(text)], dtype=torch.long)
    return backbone(ids).pooled[0]


@torch.no_grad()
def score_options(backbone: TinyBackbone, input_text: str, options: list[str]) -> np.ndarray:
    """Cosine(input, option) * SCALE per option; deterministic given backbone."""
    backbone.eval()
    h_in = _pooled(backbone, input_text)
    n_in = F.normalize(h_in, dim=0)
    logits = []
    for opt in options:
        h_o = _pooled(backbone, opt)
        cos = float((n_in * F.normalize(h_o, dim=0)).sum())
        logits.append(cos * SCALE)
    return np.asarray(logits, dtype=np.float64)


def softmax(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def decide(
    backbone: TinyBackbone,
    input_text: str,
    options: list[str],
    seed: int = 0,
) -> dict:
    """Closed-set decision with the shared scorer.

    Returns ``{"pred_idx", "pred_option", "probs", "abstain"}`` where probs
    has length K+1 (K options + zero abstain channel) summing to 1 and
    abstain is always False. Ties within 1e-9 of the max are broken by a
    seeded RNG (documented randomness source #3).
    """
    assert len(options) >= 1, "need >=1 option"
    logits = score_options(backbone, input_text, options)
    probs_k = softmax(logits)
    best = float(probs_k.max())
    tied = [i for i, p in enumerate(probs_k.tolist()) if abs(p - best) <= 1e-9]
    rng = _random.Random(seed)
    pred_idx = rng.choice(tied) if len(tied) > 1 else int(np.argmax(probs_k))
    probs = np.concatenate([probs_k, [0.0]])
    return {
        "pred_idx": int(pred_idx),
        "pred_option": options[int(pred_idx)],
        "probs": probs,
        "abstain": False,
    }


def oracle_option_set(gold_answer: str) -> list[str]:
    """Ceiling arm: the gold alone."""
    return [gold_answer]


def realistic_option_set(gold_option_set: list[str]) -> list[str]:
    """Realistic closed set: the fixture's own option list, verbatim order."""
    return list(gold_option_set)


def random_option_set(
    gold_answer: str,
    pool: list[str],
    k: int,
    seed: int = 0,
    normalize=None,
) -> list[str]:
    """K options guaranteed to exclude gold (verified; raises otherwise).

    Draws without replacement from ``pool`` (other rows' golds), skipping
    any normalize-match to gold; pads with ``__random_distractor_<i>__``
    synthetic strings (also verified non-matching) if the pool runs short.
    """
    from bench.metrics import normalize_answer as _norm

    norm = normalize or _norm
    gold_n = norm(gold_answer)
    rng = _random.Random(seed)
    candidates = [c for c in pool if norm(c) != gold_n]
    rng.shuffle(candidates)
    picked = candidates[:k]
    i = 0
    while len(picked) < k:
        synth = f"__random_distractor_{seed}_{i}__"
        assert norm(synth) != gold_n
        picked.append(synth)
        i += 1
    chosen = picked[:k]
    assert all(norm(c) != gold_n for c in chosen), "random set leaked gold"
    return chosen
