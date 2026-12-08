# CANDID prior-art register

Adjudication input for the CANDID novelty claim. Every entry was verified live on
2026-10-05 through the proxy-bypass route (`nx`, which unsets the LLM-only
`HTTPS_PROXY`/`HTTP_PROXY`); the export-arXiv API was unreachable (HTTP 000) so
`arxiv.org/abs` pages plus OpenAlex/Crossref/GitHub/docs endpoints were used instead.
Field key: **Emits** = what comes out of one forward pass; **Set** = GIVEN (caller
supplies the options) or GENERATED (model produces them); **Cal** = calibrated
distribution over the emitted set: YES / NO / PARTIAL.

CANDID claim under test: a model that emits its own candidate option set AND a
calibrated distribution over that set AND an abstain channel, in a single forward
pass with no autoregressive decoding.

## A. One-pass set-prediction primitives

### **A1. DETR — End-to-End Object Detection with Transformers.** Title: DETR — End-to-End Object Detection with Transformers. Identifier:
arXiv 2005.12872. Date: 2020-05-26 (abs page "Submitted on 26 May 2020"). Emits:
N=100 fixed slots, each a (class incl. no-object, box) pair. Set: GIVEN — slots are
fixed queries over a fixed class inventory, not generated options. Cal: NO — raw
softmax, uncalibrated out of box. Verified: https://arxiv.org/abs/2005.12872
HTTP 200, title match. (My first-guess ID 1706.03762 title-checked as "Attention Is
All You Need" — recorded as a caught misremember, not a fact.)

### **A2. Deformable DETR.** Title: Deformable DETR. Identifier: arXiv 2010.04159. Date: 2020-10. Emits: same
N-slot set as DETR with deformable attention (~10x faster convergence). Set: GIVEN.
Cal: NO. Verified: https://arxiv.org/abs/2010.04159 HTTP 200, title
"Deformable DETR: Deformable Transformers for End-to-End Object Detection".

### **A3. DAB-DETR.** Title: DAB-DETR. Identifier: arXiv 2201.12329. Date: 2022-01. Emits: same slot set,
box coordinates used as queries and updated layer by layer. Set: GIVEN. Cal: NO.
Verified: https://arxiv.org/abs/2201.12329 HTTP 200, title
"DAB-DETR: Dynamic Anchor Boxes are Better Queries for DETR".

### **A4. Deep Set Prediction Networks (Zhang/Hare/Prorok).** Title: Deep Set Prediction Networks (Zhang/Hare/Prorok). Identifier: arXiv
1906.06565. Date: 2019-06-15 (OpenAlex). Emits: an unordered set from a single feature
vector via an inner gradient-descent loop on a set encoder. Set: GENERATED
(permutation-respecting set output). Cal: NO — Hungarian/Chamfer set loss, no
probabilistic readout. Verified: https://arxiv.org/abs/1906.06565 HTTP 200, title
"Deep Set Prediction Networks"; OpenAlex W2953116911 HTTP 200. (First-guess ID
1906.01959 title-checked as a coamoeba paper — caught misremember.)

### **A5. Set Transformer.** Title: Set Transformer. Identifier: arXiv 1810.00825 + `juho-lee/set_transformer`.
Date: 2018-10. Emits: permutation-invariant encoding of an input set; PMA decoder
emits k pooled outputs in one pass. Set: GIVEN (pools a supplied input set; k fixed).
Cal: NO — task-head loss only. Verified: https://arxiv.org/abs/1810.00825 HTTP 200;
https://api.github.com/repos/juho-lee/set_transformer HTTP 200.

### **A6. Slot Attention.** Title: Slot Attention. Identifier: arXiv 2006.15055 + `lucidrains/slot-attention`.
Date: 2020-06. Emits: K exchangeable slots bound to objects via competitive
attention, decoded in parallel. Set: GENERATED-ish (slots bind input content) but
over the input scene, not a decision-option set; K fixed. Cal: NO — reconstruction +
downstream CE. Verified: https://arxiv.org/abs/2006.15055 HTTP 200;
https://api.github.com/repos/lucidrains/slot-attention HTTP 200.

### **A7. Perceiver IO.** Title: Perceiver IO. Identifier: arXiv 2107.14795 + `lucidrains/perceiver-pytorch`.
Date: 2021-07. Emits: arbitrary structured outputs (sets, scores) from an
output-query array in one pass. Set: GIVEN (output queries are supplied). Cal: NO —
task loss on decoded queries. Verified: https://arxiv.org/abs/2107.14795 HTTP 200;
https://api.github.com/repos/lucidrains/perceiver-pytorch HTTP 200.

### **A8. Pointer Networks.** Title: Pointer Networks. Identifier: arXiv 1506.03134. Date: 2015-06. Emits: a
distribution over INPUT positions per output step (attention as pointer). Set: GIVEN
(points into the input). Cal: NO — and sequential over output steps except
single-pointer uses. Verified: https://arxiv.org/abs/1506.03134 HTTP 200, title
"Pointer Networks".

### **A9. Pointer-Generator Networks.** Title: Pointer-Generator Networks. Identifier: arXiv 1704.04368. Date: 2017-04.
Emits: per-step scalar p_gen + vocab distribution + copy distribution. Set: GIVEN
(vocab + input). Cal: NO — NLL training; autoregressive, relevant only as a
copy/score head pattern. Verified: https://arxiv.org/abs/1704.04368 HTTP 200, title
"Get To The Point: Summarization with Pointer-Generator Networks".

### **A10. Non-Autoregressive Neural Machine Translation (Gu et al.).** Title: Non-Autoregressive Neural Machine Translation (Gu et al.). Identifier: arXiv
1711.02281. Date: 2017-11-07 (OpenAlex). Emits: all target tokens in parallel with
input-token fertilities as latent variable. Set: GIVEN (target length/fertility
model over a fixed vocab). Cal: NO — needs distillation from an AR teacher.
Verified: https://arxiv.org/abs/1711.02281 HTTP 200, title match; OpenAlex
W2767206889 HTTP 200. (First-guess ID 1711.01813 title-checked as a MIMO paper —
caught misremember.)

### **A11. BERT multiple-choice head.** Title: BERT multiple-choice head. Identifier: `BertForMultipleChoice`, Hugging Face
Transformers docs. Date: current docs (pattern dates to BERT, 2018). Emits: K scores
over (stem + K options) in one pass, CE over K. Set: GIVEN. Cal: NO — raw logits,
needs post-hoc scaling. Verified:
https://huggingface.co/docs/transformers/en/model_doc/bert HTTP 200.

### **A12. Hungarian assignment routine.** Title: Hungarian assignment routine. Identifier:
`scipy.optimize.linear_sum_assignment`. Date: current SciPy docs. Emits: the optimal
bipartite assignment — the exact solver every DETR-style set loss calls. Set: n/a
(optimizer, not a model). Cal: n/a. Verified:
https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html
HTTP 200.

### **A13. facebookresearch/detr (canonical implementation).** Title: facebookresearch/detr (canonical implementation). Identifier: GitHub
`facebookresearch/detr`. Date: repo live 2026-10-05. Emits: reference DETR training
code (see A1). Set: GIVEN. Cal: NO. Verified:
https://api.github.com/repos/facebookresearch/detr HTTP 200.

## B. Open-vocabulary / taxonomy / discovery (the generate side)

### **B1. TaxoGen.** Title: TaxoGen. Identifier: arXiv 1812.09551. Date: 2018-12. Emits: a topic taxonomy
(term-cluster nodes + relations) from a corpus. Set: GENERATED (the label hierarchy
itself). Cal: NO — no per-input distribution. Verified:
https://arxiv.org/abs/1812.09551 HTTP 200, title
"TaxoGen: Unsupervised Topic Taxonomy Construction by Adaptive Term Embedding and
Clustering".

### **B2. TaxoExpan.** Title: TaxoExpan. Identifier: arXiv 2001.09522. Date: 2020-01. Emits: attachment
positions for new terms. Set: GIVEN (existing backbone taxonomy) + generated
attachments. Cal: NO. Verified: https://arxiv.org/abs/2001.09522 HTTP 200, title
"TaxoExpan: Self-supervised Taxonomy Expansion with Position-Enhanced Graph Neural
Network".

### **B3. Chain-of-Layer.** Title: Chain-of-Layer. Identifier: arXiv 2402.07386. Date: 2024-02. Emits: taxonomy
layers from an entity set via iterative LLM prompting + Ensemble Ranking Filter.
Set: GENERATED. Cal: NO — filter ranks, uncalibrated. Verified:
https://arxiv.org/abs/2402.07386 HTTP 200, title match.

### **B4. Yin et al. zero-shot entailment benchmark.** Title: Yin et al. zero-shot entailment benchmark. Identifier: arXiv 1909.00161.
Date: 2019-09-03. Emits: entailment scores for arbitrary label strings. Set: GIVEN
per inference (label strings open-vocabulary but fixed per forward pass). Cal: NO.
Verified: https://arxiv.org/abs/1909.00161 HTTP 200, title
"Benchmarking Zero-shot Text Classification: Datasets, Evaluation and Entailment
Approach".

### **B5. GLiClass.** Title: GLiClass. Identifier: arXiv 2508.07662. Date: 2025-08. Emits: logits over
arbitrary label strings supplied per forward pass. Set: GIVEN per pass. Cal: NO —
logits over that pass only, no cross-set calibration. Verified:
https://arxiv.org/abs/2508.07662 HTTP 200, title
"GLiClass: Generalist Lightweight Model for Sequence Classification Tasks".

### **B6. UFET (ultra-fine entity typing).** Title: UFET (ultra-fine entity typing). Identifier: arXiv 1807.04905. Date:
2018-07-11. Emits: free-form type phrases for an entity mention. Set: GIVEN
inventory at eval (open-ended formulation, fixed inventory scored). Cal: NO.
Verified: https://arxiv.org/abs/1807.04905 HTTP 200, title "Ultra-Fine Entity
Typing". (The often-cited 10,331-type inventory size was NOT re-verified this run.)

### **B7. AttentionXML.** Title: AttentionXML. Identifier: arXiv 1811.01727. Date: 2018-11-05. Emits: ranking
over a label tree. Set: GIVEN (fixed millions-scale tree). Cal: NO. Verified:
https://arxiv.org/abs/1811.01727 HTTP 200, title match.

### **B8. XR-Transformer.** Title: XR-Transformer. Identifier: arXiv 2110.00685. Date: 2021-10-04. Emits:
recursive transformer ranking. Set: GIVEN (fixed extreme label collection). Cal:
NO. Verified: https://arxiv.org/abs/2110.00685 HTTP 200, title
"Fast Multi-Resolution Transformer Fine-tuning for Extreme Multi-label Text
Classification".

### **B9. PET.** Title: PET. Identifier: arXiv 2001.07676. Date: 2020-01. Emits: cloze-style
predictions with a HUMAN verbalizer. Set: GIVEN. Cal: NO. Verified:
https://arxiv.org/abs/2001.07676 HTTP 200, title
"Exploiting Cloze Questions for Few Shot Text Classification and Natural Language
Inference".

### **B10. LM-BFF.** Title: LM-BFF. Identifier: arXiv 2012.15723. Date: 2020-12. Emits: generated
verbalizers/templates for few-shot tuning. Set: GIVEN label set (mappings
generated, inventory fixed). Cal: NO. Verified: https://arxiv.org/abs/2012.15723
HTTP 200, title "Making Pre-trained Language Models Better Few-shot Learners".

### **B11. KnowPrompt.** Title: KnowPrompt. Identifier: arXiv 2104.07650. Date: 2021-04. Emits: virtual
answer words from a label graph. Set: GIVEN (fixed relations). Cal: NO. Verified:
https://arxiv.org/abs/2104.07650 HTTP 200, title match.

### **B12. DeepAligned clustering (Deep Aligned Clustering).** Title: DeepAligned clustering (Deep Aligned Clustering). Identifier: arXiv
2012.08987. Date: 2020-12. Emits: cluster assignments / pseudo-labels for unknown
intents via k-means + alignment. Set: GENERATED (novel assignments). Cal: NO — eval
is clustering accuracy, no probabilities. Verified: https://arxiv.org/abs/2012.08987
HTTP 200, title "Discovering New Intents with Deep Aligned Clustering".

### **B13. Generalized Category Discovery.** Title: Generalized Category Discovery. Identifier: arXiv 2201.02609. Date:
2022-01-07. Emits: category assignments for unlabeled images from known AND novel
classes. Set: GENERATED (novel-class assignments). Cal: NO. Verified:
https://arxiv.org/abs/2201.02609 HTTP 200, title "Generalized Category Discovery".

### **B14. GENRE (Autoregressive Entity Retrieval).** Title: GENRE (Autoregressive Entity Retrieval). Identifier: arXiv 2010.00904.
Date: 2020-10-02. Emits: entity names via constrained beam search over the fixed
Wikipedia-title KB. Set: GIVEN (fixed KB). Cal: NO — likelihoods uncalibrated.
Verified: https://arxiv.org/abs/2010.00904 HTTP 200. Note: autoregressive, so
excluded from the one-pass class on two independent grounds.

### **B15. HiAGM (Hierarchy-Aware Global Model).** Title: HiAGM (Hierarchy-Aware Global Model). Identifier: ACL 2020.acl-main.104
(no arXiv). Date: 2020-07 (ACL 2020). Emits: text-to-hierarchy predictions fusing a
fixed label tree. Set: GIVEN. Cal: NO. Verified:
https://aclanthology.org/2020.acl-main.104/ HTTP 200, title match. (First-guess
arXiv ID 1908.09562 title-checked as a meson-decay paper — caught misremember.)

## C. Calibration / abstention (the distribution side)

### **C1. Guo et al. temperature scaling.** Title: Guo et al. temperature scaling. Identifier: arXiv 1706.04599. Date:
2017-06-14 ("Submitted on 14 Jun 2017"). Emits: post-hoc recalibrated confidences
(one temperature parameter fit on held-out data). Set: GIVEN. Cal: YES — but
post-hoc, needs a fixed set + held-out split; says nothing about generating the
set. Verified: https://arxiv.org/abs/1706.04599 HTTP 200, title "On Calibration of
Modern Neural Networks".

### **C2. Gneiting & Raftery, strictly proper scoring rules.** Title: Gneiting & Raftery, strictly proper scoring rules. Identifier: JASA 2007,
DOI 10.1198/016214506000001437. Date: 2007-02-04 (OpenAlex). Emits: the identity
argmin_f E[S(f,Y)|x] = true P(Y|x) for strictly proper S (log, Brier) — the
mathematical basis for CANDID's proper-scoring training term. Set: n/a (theory).
Cal: YES (defines what calibration means). Verified: OpenAlex W2025720061 HTTP 200;
https://api.crossref.org/works/10.1198/016214506000001437 HTTP 200. (First-guess
DOI suffix ...000000050 404'd — corrected via OpenAlex search.)

### **C3. Sparsemax.** Title: Sparsemax. Identifier: arXiv 1602.02068. Date: 2016-02-08. Emits: sparse
simplex projection of scores. Set: GIVEN. Cal: PARTIAL — sparsity, not calibration;
a projection CANDID could reuse, not a predecessor of the claim. Verified:
https://arxiv.org/abs/1602.02068 HTTP 200, title
"From Softmax to Sparsemax: A Sparse Model of Attention and Multi-Label
Classification".

### **C4. Angelopoulos et al. conformal prediction introduction.** Title: Angelopoulos et al. conformal prediction introduction. Identifier: arXiv
2107.07511. Date: 2021-07-19. Emits: distribution-free prediction sets with coverage
guarantees — the abstention-adjacent machinery (predict a SET with a guarantee
rather than abstaining). Set: GIVEN label space. Cal: PARTIAL (coverage, not a
calibrated distribution over self-generated options). Verified:
https://arxiv.org/abs/2107.07511 HTTP 200, title "A Gentle Introduction to
Conformal Prediction and Distribution-Free Uncertainty Quantification".

### **C5. SelectiveNet.** Title: SelectiveNet. Identifier: arXiv 1901.09192. Date: 2019-01-26 (OpenAlex).
Emits: prediction + selection (reject option) heads trained jointly — the closest
classical abstain-channel precedent. Set: GIVEN. Cal: NO (accuracy/coverage
tradeoff, not calibrated). Verified: https://arxiv.org/abs/1901.09192 HTTP 200,
title "SelectiveNet: A Deep Neural Network with an Integrated Reject Option";
OpenAlex search HTTP 200. (First-guess ID 1906.01835 title-checked as a hyperbolic
geometry paper — caught misremember.)

### **C6. Bendale & Boult open-set deep networks.** Title: Bendale & Boult open-set deep networks. Identifier: arXiv 1511.06233. Date:
2015-11-18. Emits: nearest-mean-style open-set decisions with an implicit
"unknown" outcome. Set: GIVEN known classes + unknown. Cal: NO. Verified:
https://arxiv.org/abs/1511.06233 HTTP 200, title "Towards Open Set Deep Networks".

### **C7. Kadavath et al. P(True).** Title: Kadavath et al. P(True). Identifier: arXiv 2207.05221. Date: 2022-07-19.
Emits: proposed answers, THEN a separately evaluated P(True) per answer. Set:
GENERATED (answers proposed) but scored in a second step. Cal: PARTIAL (per-answer
scalar, "encouraging performance, calibration, and scaling for P(True)"). NOT one
pass, NOT a distribution over the set. Verified: https://arxiv.org/abs/2207.05221
HTTP 200; full abstract read. Threatening sentence: "we can approach
self-evaluation on open-ended sampling tasks by asking models to first propose
answers, and then to evaluate the probability 'P(True)' that their answers are
correct." (First-guess ID 2207.05211 title-checked as a Cayley-graphs paper —
caught misremember.)

## D. 2026 System One / decision-model work

### **D1. Vendor choice primitive (TypeSafe docs).** Title: Vendor choice primitive (TypeSafe docs). Identifier:
https://docs.typesafe.ai/primitives/choice. Date: reviewed 2026-10-02 (K01 lane).
Emits: "selecting one option from a defined set"; "not trained to generate text —
extract options first, then pick." Set: GIVEN by definition. Cal: YES (typed
calibrated outputs) over the given set. Verified:
https://docs.typesafe.ai/primitives/choice HTTP 200. This is the gap statement
itself, not prior art against the claim.

### **D2. JevSpawn.** Title: JevSpawn. Identifier: arXiv 2610.00437. Date: 2026-10. Emits: a
compositional policy coupling parallel action spawning with feedback-driven branch
selection. Set: GENERATED at runtime (actions derived from NL instructions) — the
closest 2026 work on the "who makes the options" question. Cal: PARTIAL (Jev-style
probabilities per composed call). NOT one pass — composes multiple closed-set
calls. Verified: https://arxiv.org/abs/2610.00437 HTTP 200; full abstract read.
Threatening sentence: "Jev-style models offer fast probabilistic predictions over
finite fields, but require those fields to be specified in advance. This
requirement limits autonomous task solving, where the available actions must be
derived from natural language instructions and adapted through interaction."

### **D3. LAVOIR.** Title: LAVOIR. Identifier: arXiv 2609.30706. Date: 2026-09. Emits: in ONE forward
pass, a decision distribution PLUS per-slot expected value-of-information for
missing-information slots. Set: GIVEN (candidate missing-info slots placed in the
input next to the answer options). Cal: YES over the given decision set. The
strongest structural precedent for "one pass, distribution + extra channel" — but
the extra channel scores caller-supplied slots, it does not generate options.
Verified: https://arxiv.org/abs/2609.30706 HTTP 200; full abstract read.
Threatening sentence: "one forward pass returns both the decision distribution
and, for every slot, the expected gain in the probability of the correct decision
if the user were asked about it."

### **D4. Sys1Cal.** Title: Sys1Cal. Identifier: arXiv 2609.35342. Date: 2026-09. Emits: a calibration
dataset (Sys1Cal-v1) showing Jev "thinks 'I don't know', but doesn't say it." Set:
GIVEN. Cal: measures miscalibration; does not generate options. Verified:
https://arxiv.org/abs/2609.35342 HTTP 200, title match.

### **D5. PACT.** Title: PACT. Identifier: arXiv 2609.35865. Date: 2026-09. Emits: pairwise-anchored
calibrated tuning for single-token typed decisions. Set: GIVEN. Cal: YES (the
calibration method CANDID's readout must beat or borrow). Verified:
https://arxiv.org/abs/2609.35865 HTTP 200, title match.

### **D6. kev-0.8b (open decision backbone).** Title: kev-0.8b (open decision backbone). Identifier: Hugging Face
`jaredpalmer/kev-0.8b` + GitHub `jaredpalmer/kev`. Date: measured on T4 2026-10-04
(COLAB-RUNBOOK §5). Emits: typed `choice` probabilities + `noul` abstention score in
one pass. Set: GIVEN. Cal: PARTIAL (temperature 2.35, deterministic). Verified:
https://api.github.com/repos/jaredpalmer/kev HTTP 200; T4 measurements in runbook
(cold 295.0 ms, warm 95.5 ms, deterministic repeat output).

## Scoreboard

40 Phase 1 entries (A1–A13, B1–B15, C1–C7, D1–D6) + 24 Phase 2 entries (E1–E24, verified live 2026-12-04). No entry has Set=GENERATED together with Cal=YES in one forward pass: the generate side (A4 partial, B1–B3, B6, B12–B13, C7, D2) is uncalibrated or multi-pass; the calibrated side (C1–C2, D1, D3–D6, E22) assumes a caller-supplied set. LAVOIR (D3/E13), D5P4 (E14), CAELUM (E19), TAP (E21), and SHIFT-JEV (E22) are the five closest 2026 neighbors — explicitly bounded in `novelty-claim.md` and `PREREGISTRATION.md`.

---

## E. Phase 2 Frontier Addendum (2021–2026, Live-Verified 2026-12-04)

Every entry below was verified directly via HTTP 200 GET against `https://arxiv.org/abs/<id>` on 2026-12-04.

| ID | Verified Paper Title & Authors | Date | Verified arXiv URL | Technical Role / Boundary vs CANDID Phase 2 |
|---|---|---|---|---|
| **E1** | *Simple and Effective Masked Diffusion Language Models* (MDLM) — Sahoo et al. | 2024-06 | https://arxiv.org/abs/2406.07524 | Absorbing-state masked diffusion ELBO reduces to a weighted MLM mixture. |
| **E2** | *Large Language Diffusion Models* (LLaDA) — Nie et al. | 2025-02 | https://arxiv.org/abs/2502.09992 | 8B bidirectional masked diffusion matching AR LLMs on math/code/ICL. |
| **E3** | *Improved Large Language Diffusion Models* (iLLaDA) — Nie et al. | 2026-06 | https://arxiv.org/abs/2606.25331 | Variable-length diffusion + confidence-based MC scoring (+14.9 ARC-C, +16.5 HumanEval). |
| **E4** | *Block Diffusion: Interpolating Between Autoregressive and Diffusion Language Models* (BD3-LMs) — Arriola et al. | 2025-03 | https://arxiv.org/abs/2503.09573 | AR across blocks (KV-cache + variable length) with parallel discrete diffusion inside blocks. |
| **E5** | *Dream 7B: Diffusion Large Language Models* — Ye et al. | 2025-08 | https://arxiv.org/abs/2508.15487 | Primary Phase 2 diffusion backbone (`7,615,616,512` BF16 params, exact match to `Qwen2.5-7B-Instruct`). |
| **E6** | *SDAR: A Synergistic Diffusion-AutoRegression Paradigm for Scalable Sequence Generation* — Cheng et al. | 2025-10 | https://arxiv.org/abs/2510.06303 | AR-to-block-diffusion paradigm (demoted to fallback after live HF `modeling_sdar.py` 404/crash audit). |
| **E7** | *Fast-dLLM: Training-free Acceleration of Diffusion LLM by Enabling KV Cache and Parallel Decoding* — Wu et al. | 2025-05 | https://arxiv.org/abs/2505.22618 | Prefix KV-cache + parallel confidence unmasking for Dream-7B; upstream `L517-520` hardcodes batch-0 (fixed in Phase 2 `dream_fast_dllm.py`). |
| **E8** | *Fast-dLLM v2: Efficient Block-Diffusion LLM* — Wu et al. | 2025-09 | https://arxiv.org/abs/2509.26328 | Hierarchical block KV-cache adaptation achieving up to 2.5x AR speedup. |
| **E9** | *DiffuCoder: Understanding and Improving Masked Diffusion Models for Code Generation* — Gong et al. | 2025-06 | https://arxiv.org/abs/2506.20639 | Coupled-GRPO variance-reduced RL + Gumbel unmasking-order diversity for masked diffusion code models. |
| **E10** | *Winner-takes-all learners are geometry-aware conditional density estimators* — Letzelter et al. | 2024-06 | https://arxiv.org/abs/2406.04706 | Proves WTA hypotheses converge to Centroidal Voronoi Tessellations of $`p(y\mid x)`$. |
| **E11** | *Annealed Multiple Choice Learning: Overcoming limitations of Winner-takes-all with annealing* (aMCL) — Perera et al. | 2024-07 | https://arxiv.org/abs/2407.15580 | Temperature-annealed softmin assignment eliminating dead slots and barycenter collapse. |
| **E12** | *Multiple Choice Learning of Low-Rank Adapters for Language Modeling* (LoRA-MCL) — Letzelter et al. | 2025-07 | https://arxiv.org/abs/2507.10419 | $K$ lightweight LoRA hypothesis adapters trained with WTA/MCL. |
| **E13** | *LAVOIR: Teaching a Single-Pass Decision Encoder When and What to Ask with Amortized Value of Information* — Yılmaz, Taşdemir, Gözay | 2026-09 | https://arxiv.org/abs/2609.30706 | Unfrozen `ModernBERT-large` $T=1$ over caller-supplied options + interactive clarification; no self-generation, no open-set miss, no conformal risk control. |
| **E14** | *D5P4: Partition Determinantal Point Process for Diversity in Parallel Discrete Diffusion Decoding* — Lys et al. | 2026-03 | https://arxiv.org/abs/2603.19146 | Inference-only Partition-DPP greedy Cholesky MAP on pure $T=L$ (128–256 step) uncached MDLM/LLaDA; adopted as our block-level pruning primitive (non-claim). |
| **E15** | *Post-training Large Language Models for Diverse High-Quality Responses* (DQO) — Chen et al. | 2025-09 | https://arxiv.org/abs/2509.04784 | Semantic-kernel log-determinant volume bonus inside RL post-training. |
| **E16** | *Generative Verifiers: Reward Modeling as Next-Token Prediction* (GenRM) — Zhang et al. | 2024-08 | https://arxiv.org/abs/2408.15240 | Next-token `"Yes"/"No"` verification outperforming discriminative RMs on GSM8K Best-of-N. |
| **E17** | *On Calibration of Large Language Models: From Response To Capability* — Yang et al. | 2026-02 | https://arxiv.org/abs/2602.13540 | Separates Capability Calibration $`P(\exists k: c_k = y)`$ from Response Calibration $`P(c_k = y)`$. |
| **E18** | *Geometry-Calibrated Conformal Abstention for Language Models* — Xu et al. | 2026-04 | https://arxiv.org/abs/2604.27914 | Finite-sample conformal abstention using internal representation geometry $`r_{\text{geo}}(x)`$. |
| **E19** | *Matchability-Aware Conformal Prediction for Open-Ended Language Model Generation* (CAELUM) — Azizi | 2026-11 | https://arxiv.org/abs/2611.10738 | Proves matchability ceiling $`\pi=P(M=1)`$ + von Neumann kernel entropy + Appendix S.7 1D CRC catch-all over 50 black-box AR samples/query; contrasted with white-box $K=8$ parallel generation + trained Null-Slot $`\varnothing`$ + dual `OS-CRC-1D`/`OS-LTT` + zero-leakage attribution. |
| **E20** | *Learn then Test* (LTT) & *Conformal Risk Control* (CRC) — Angelopoulos et al. | 2021-10 / 2022-08 | https://arxiv.org/abs/2110.01052 · https://arxiv.org/abs/2208.02814 | Mathematical foundation for right-continuous 1D CRC (`marginal_selective_risk`) and exact-binomial LTT (`conditional_selective_risk`). |
| **E21** | *TAP: Policy Interfaces for Diffusion Language Models* — (v2.1 Spec P1-1 live-verified) | 2026-11 | https://arxiv.org/abs/2611.30406 | Selective-generation policy attachment (answer/wait/clarify/refuse) directly on `Dream-7B` and `LLaDA-8B` (shared-vocab, dedicated slot, and CLS external heads). Boundary: TAP attaches a single-response policy head without parallel $K$-candidate option generation, `D5P4`/Reward-Masked `DQO`, firewalled Cross-Candidate Verification, or dual `OS-CRC-1D`/`OS-LTT` guarantees. |
| **E22** | *SHIFT-JEV: Certified Abstention and Gain-Gated Continual Adaptation for LLM-Based Decision Models under Distribution Shift* — (v2.1 Spec P1-1 live-verified) | 2026-10 | https://arxiv.org/abs/2610.34329 | Uses Learn-then-Test (LTT) for certified abstention on closed-option `Jev/Kev` decision models under shift. Boundary: SHIFT-JEV assumes caller-supplied option sets and adapts under covariate shift; CANDID Phase 2 addresses self-generated open option sets where proposal misses ($`y \notin \mathcal{S}_K`$) violate closed-set calibration and combines `OS-CRC-1D` + `OS-LTT` + Null-Slot $`\varnothing`$. |
| **E23** | *Fast-dLLM++* — (v2.1 Spec P1-1 live-verified) | 2026-06 | https://arxiv.org/abs/2606.02955 | Late-2026 block-diffusion acceleration state of the art extending Fast-dLLM caching/unmasking. |
| **E24** | *ReMaRL* — (v2.1 Spec P1-1 live-verified) | 2026-11 | https://arxiv.org/abs/2611.22576 | Late-2026 reinforcement learning advances for masked diffusion language models. |
