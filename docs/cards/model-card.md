# Model Card: CANDID one-pass option-generating head

## Model Details

- **Model name:** CANDID one-pass head (`src/candid/model.py:CandidModel`).
- **What it is:** a bank of K learned option queries conditioned on the pooled input, cross-attending to backbone memory in one forward pass → `(B, K, D)` option representations (`src/candid/queries.py`), a per-option scorer plus a separate abstain MLP over (pooled, mean-option) context (`src/candid/distribution.py`, `src/candid/model.py:91-99`), and phrase-table retrieval or learned-classifier decoding to strings (`src/candid/decoding.py`). Output per input: K candidate strings + a calibrated distribution over the K+1 (options + `noul` abstain) channels. One forward pass, no autoregressive decoding.
- **Backbone:** trained runs use frozen `answerdotai/ModernBERT-base` (`results/n01/metrics_eval.json:backbone`, `backbone_frozen: true`). Unit tests and the CPU-only N02/P02/P03 arms use a tiny embedding-bag encoder (`src/candid/backbone.py:TinyBackbone`) or a hash-embedding closed-set scorer (`experiments/n02/closed_set.py`) — not the HF weights.
- **Training:** bipartite (Hungarian) matching loss — classification NLL on matched pairs + cosine distance + λ-weighted Brier proper-scoring term (`src/candid/losses.py`); exact enumeration for K≤8, greedy fallback above. Pilot config shared by all trained runs: K = 16, 3 epochs, batch 32, lr 1e-4, seed 0 (source `results/p01/summary.md`; counts/revisions/seed cross-checked in `results/p04/SUMMARY.md`).
- **Calibration discipline:** temperature (`TemperatureScaler`, golden-section search on log-T in [log 0.05, log 20]) and split-conformal thresholds are fitted **only** inside `fit_calibration` on an explicitly passed held-out split; `decide()` never updates them and `is_calibrated` is False until the fit happens (`src/candid/model.py:91-99`, `src/candid/backbone.py:76-88`). No calibrated claim precedes its evidence.
- **Version / status:** code at repo HEAD; pilot checkpoints `results/n01/head_*.pt` exist (pilot-scale, seed 0) but **no model has been uploaded to Hugging Face and no production release is claimed**. This card describes the repository artifact, not a hosted checkpoint.
- **License (code):** Apache-2.0 (`pyproject.toml`). Dataset licences are per-family; see the dataset card.
- **Citation:** see `docs/paper.md` (draft v0.1) and `docs/novelty-claim.md` for the narrow claim and its falsifier.

## Intended Use

- **Intended:** research into whether option-set construction (`R@K`) explains the evaluation/simulation performance boundary of decision models; a testbed for one-pass set-prediction with calibrated abstention.
- **Not intended:** production classification, executable-code generation, math-answer generation, or any safety-critical decision. The head fails outright on 5/6 pilot families (recall ≈ 0 outside sst2) and must not be deployed as a solver.
- **Out-of-scope uses:** free-text answer generation (rejected by design — it breaks one-pass comparability); scoring foreign phrase sets with the slot MLP without retraining (stated limitation in `results/p01/summary.md` — the two-pass comparison uses frozen-encoder cosine as its scorer for exactly this reason).

## How to Use

```python
from candid import CandidModel
model = CandidModel(vocab_size=64, dim=32, n_options=4,
                    phrases=[...], phrase_embs=...)
out = model.decide(ids)                    # uncalibrated until fitted
model.fit_calibration(cal_ids, cal_labels) # held-out split only
out = model.decide(ids)                    # calibrated=True
# out.options: (B, K) strings; out.probs: (B, K+1); out.abstain: (B,) bool
```

Kill-experiment (no training, CPU): `PYTHONPATH=src python3 -m experiments.n02.run`. Full command list: `REPRODUCE.md`.

## Evaluation

All numbers below are from frozen files; the honest headline is that the measurement settled one question and exposed a harder one.

- **Intervention (N02 fixtures, `results/n02/metrics.json`):** realistic-minus-random gaps +0.575 / +0.275 / +0.200 / +0.150 / +0.325 / +0.375 across sst2 / arc / hellaswag / gsm8k / cruxeval / humaneval; 6/6 positive, sign test p = 0.015625; pooled φ = 0.434 (n = 480); oracle 1.0 on 6/6 (ceiling, not a result).
- **Scale (P04 full splits, `results/p04/n02_full/table.md`, `results/p04/SUMMARY.md`):** 14,369 rows, 215,535 decisions, rerun bit-identical; gaps +0.488 / +0.244 / +0.260 / +0.201 / +0.358 / +0.324; 6/6 positive, p = 0.0156, φ = 0.398 (n = 143,690). At full size the scorer sits at/below chance on sst2 (0.488 vs 0.500), arc (0.244 vs 0.250), gsm8k (0.201 vs 0.202) — the surviving inference is the within-task R@K contrast, not beating chance.
- **Bound (N01 pilots, `results/n01/correlation.json`):** pooled Pearson r = 0.999, Spearman ρ = 0.998 over 30 family×K points; accuracy ≤ recall on all 30/30 cells.
- **Negative (N03 + P04 trained, `results/n03/summary.md`, `results/p04/trained_full_table.md`):** diverse variant fixes slot collapse (unique 1.2–2.7 → 16.0) and lifts sst2 recall (fixture 0.665 → 1.000; full 0.480 → 0.704) while accuracy does not follow (fixture 0.59 → 0.57; full 0.444 → 0.374); recall ≈ 0 on the other five families either way. Recall is necessary, not sufficient.
- **Localisation (P01, `results/p01/summary.md`):** two-pass baseline 0 recall / 0 accuracy on 6/6 families at every K; gold-given scoring 0.495 / 0.270 / 0.255 / 0.095 / 0.330 / 0.406 with ECE 0.006 / 0.018 / 0.025 / 0.110 / 0.038 / 0.051 — the scorer works when the gold is present, so the bottleneck is generation.
- **Robustness (P03, `results/p03/summary.md`):** within-task effect positive in 60/60 difficulty bins; gsm8k distractor authoring moves accuracy ≤ 0.007 at fixed R@K=1 (`results/p03/distractor_metrics.json:max_spread_acc` 0.0068). The pooled correlation itself is partly tautological (R0 accuracy identically 0.0 by construction — say so; never cite φ or the LR p-value as the finding).
- **Solver (P02, `results/p02/table.md`):** fixed-diagonal matching 0.278 alignment (n = 690) vs 0.848 exact / 0.849 cosine / 0.929 idf with a real assignment solver; assignment is load-bearing.
- **Tests:** `python3 -m pytest tests bench/tests -q` → 46 passed.

## Limitations and Risks

- Trained generation is unproven beyond sst2; 5/6 families sit at recall 0. Diversity without gold-alignment buys coverage, not correctness.
- Calibration over self-generated sets at scale is unmeasured; one-pass ECE is poor (0.40 sst2, 0.87–0.94 elsewhere — temperature fitted on slot-index labels does not calibrate top-1 correctness; source `results/p01/summary.md`).
- Fixture-scale pilots (8-row dev fixtures) for N01–N03/P01–P02; only the CPU arms were repeated at full size (5 seeds) — trained full-size runs are seed 0 only.
- `normalize_answer` does not strip thousands separators (`"2,125" != "2125"`); 14/1319 gsm8k golds needed comma-rendered distractors to keep R@K=1 exact.
- ARC revision drift: live HF SHA differs by one hex char from the recorded pin; content drift unassessed (see dataset card).
- Misuse risk is low (the artifact underperforms by design outside sst2) but the standard warning applies: do not deploy pilot checkpoints for real decisions.

## Training Data

Six-family suite; see the dataset card (`docs/cards/dataset-card.md`) for sources, revisions, licences, splits, and distractor provenance. Train/cal/eval partitions for the full-size trained runs are disjoint by construction (cruxeval 360/40/400, humaneval 60/20/84; other families offset-8 held-out eval) — source `results/p04/SUMMARY.md`.
