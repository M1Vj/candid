# CANDID redteam: hostile review of the frozen package

Status: adversarial review, 2026-10-05. Reviewer did not write any of this and
has no stake in it. Every number below names the repo file it came from.
Nothing here rewrites the paper; it lists what must be fixed before release.
Test suite: 46 passed before this change (`python3 -m pytest tests
bench/tests -q`); this file adds no code.

Headline: the package is honest about its negatives and that honesty is its
strongest asset. The three most damaging objections (ranked at the bottom) all
survive that honesty and would each independently sink a strong-venue
submission or a hard interview if left unaddressed.

## Axis 1. Is the two-factor claim novel given LAVOIR, P(True), GLiClass, taxonomy induction?

Objection: the novelty boundary rests entirely on the word "generated", and
the paper's own definition of it is never written down precisely enough to
exclude the two conceded near misses. LAVOIR (arXiv 2609.30706,
`docs/prior-art.md` D3) returns a decision distribution plus a per-slot
channel in one forward pass; if its slots count as options, CANDID is a
framing dispute, and the paper concedes the GIVEN-vs-GENERATED reading of
slots is "a judgement call, not a verified fact"
(`docs/novelty-claim.md` unknown 4). Kadavath P(True) (arXiv 2207.05221,
prior-art C7) owns generate-then-score with "encouraging performance,
calibration, and scaling" and is cited as conceptual parent — a reviewer will
ask what, scientifically, one-pass buys over P(True)'s two steps beyond an
implementation preference. GLiClass (B5) and taxonomy induction (B1–B3) are
correctly fenced off, but the fence ("no calibrated distribution over the
self-generated set") has never been tested against the obvious combination a
reviewer will propose: DETR-style queries + a calibration head, which the memo
itself names as the highest-risk unknown (`docs/novelty-claim.md` unknown 1).

Worse, the GIVEN/GENERATED boundary the paper uses against LAVOIR cuts against
CANDID too. The trained model's options are decoded by phrase-table retrieval
(`docs/paper.md` §3: "phrase-table retrieval or a learned classifier
decoder"), i.e. retrieval from a fixed trainer-supplied bank — the inventory
originates in the training corpus, selected by learned queries. A hostile
reviewer will say: LAVOIR scores caller-supplied slots, CANDID retrieves from
trainer-supplied phrases; both inventories are fixed banks, and "generated"
is doing rhetorical work in both cases.

Verdict: PARTIALLY LANDS. The register is real work (41 entries, live-verified
2026-10-05) and the narrow claim is correctly fenced against everything except
the two conceded threats — but the single load-bearing word is undefined, and
the phrase-table fact gives a reviewer a clean tu-quoque.

Cheapest defuse (docs-only, no experiments): write the definition down once,
in `docs/novelty-claim.md` and `docs/paper.md` §3: "generated" means the
inventory originates in the model's parameters/activations at inference time
and is not present in the caller's input — a vocabulary/phrase table is part
of the model artifact (like a decoder vocab), not the input; LAVOIR's slots
are in the input. Then add one sentence conceding that under a
bank-agnostic reading of "generated", the claim reduces to "first calibrated
readout over retrieval-based option sets", and state which reading the paper
defends. Second-cheapest: give the one-pass-vs-two-pass distinction a
principled leg (joint training through the set loss, single latency budget)
instead of leaving it as an architectural taste — P01 currently cannot carry
that weight (see Axis 3).

## Axis 2. Is the within-task effect confounded by one weak scorer supplying treatment and difficulty proxy?

Objection: N02/P03/P04 use a single weak scorer for everything. The treatment
(R@K 0 vs 1, `experiments/n02/closed_set.py`) is scored by an untrained
hash-tokenizer embedding-bag cosine (`closed_set.py:22-28`, SCALE=5.0,
temperature 1.0, uncalibrated by design). The difficulty proxies in P03
(`results/p03/summary.md` §1: `ceiling`, `conf`, `pgold`) are computed from
the SAME scorer's R1-arm outputs. So the stratification that "rules out"
difficulty stratifies by the scorer's own confidence — control derived from
the treatment instrument. An external notion of difficulty (item grade level,
a strong-model surprisal, human ratings) never appears. Moreover the scorer
sits at or below chance on the realistic arm in most families (fixture:
hellaswag 0.200 vs 0.250 chance, gsm8k 0.150 vs 0.200,
`results/n02/table.md`; full size: sst2 0.488 vs 0.500, arc 0.244 vs 0.250,
gsm8k 0.201 vs 0.202, `results/p04/SUMMARY.md` §"Headline numbers"), so the
confidence bins doing the controlling come from a chance-level instrument.

There is a second, sharper edge. The random arm scores exactly 0.000 by
construction (exact match against a gold-absent set can never match;
`run.py:68-73` asserts it). So the celebrated sign test (6/6 positive,
p = 0.0156, `results/n02/metrics.json` sign_test_gaps) tests nothing more
than "the scorer picks the gold at least once per family when present" —
realistic accuracies of 0.150–0.575 clear that bar trivially, and with n=6
coins p=0.0156 is the minimum attainable value: a single flipped family gives
p=0.109 and the headline dies. The p-value looks strong; the bar was
"any correct pick anywhere".

Verdict: LANDS IN PART, and the package already concedes the mechanism
(P03 §3.1: "the pooled correlation and the likelihood-ratio test are
degenerate-in-favour... never cite φ or LR p as the finding"). What is NOT
yet conceded is the circularity of the difficulty proxy and the fragility of
the 6-coin test. The within-task gap (60/60 bins positive over 143,690
trials, `results/p03/summary.md` §2) is the finding worth defending; the
φ≈0.43 and the exact p=0.0156 are decorative and a sceptic will say so.

Cheapest defuse: (a) one CPU-only rerun of the P03 stratification with an
external difficulty proxy the scorer never touched — e.g. per-item
gold-given ModernBERT-cosine `pgold` (already computed: N01
`closed_set_baseline_acc` 0.095–0.495, `results/p01/summary.md` V1) or even
input length — and report whether 60/60 survives; (b) move φ and the LR test
out of the abstract's evidence parenthesis into a "degenerate by
construction" footnote, citing only the stratified gap; (c) state the
fragility plainly: "with six families the sign test saturates at p=0.0156;
one failed family would give p=0.109 — the full-size replication
(`results/p04/n02_full`) is therefore the load-bearing evidence, not the
fixture p-value."

## Axis 3. Does the five-of-six failure of our own generator make this a critique, not a method?

Objection: the trained generator fails almost everywhere. Fixture size:
recall 0.0 on arc/hellaswag/cruxeval/humaneval, 0.005 on gsm8k, 0.665 only on
sst2 (`results/n03/summary.md` table). Full size: control recall 0.0 on four
families, 0.003 gsm8k, 0.480 sst2; the diversity variant raises sst2 recall
0.480→0.704 while accuracy FALLS 0.444→0.374
(`results/p04/SUMMARY.md`). P01's verdict, read hostiley: the decoupled
two-pass baseline scores 0/0 everywhere AND one-pass scores 0/0 on five of
six families too — "splitting generation from scoring buys nothing" because
neither arm can generate. And P01's two-pass proposer is an untrained
nearest-neighbour shortlist over the same phrase table N03-openbank already
proved dead (`results/p01/summary.md`: "stated limitation, not a strawman" —
a reviewer will call it a strawman anyway). The real competitor — a strong
proposer (LLM) plus a P(True)-style scorer — was never run. So "one-pass is
a capability claim, not a compression one" overreaches: all that was shown is
that one particular untrained two-pass fails, which N03 already knew.

Verdict: LANDS. This is the most consequential objection. As it stands the
artifact is a measurement/benchmark paper with an honest negative and an
unproven architecture — publishable as such, but not as a model paper, and
the current draft's §3 presents the architecture as the contribution while
§8 admits generation is unproven. A hiring manager who asks "did you build a
model that works?" gets "no, on five of six tasks" — unless the framing
leads with the kill-experiment + negative-result story, which is genuinely
good research taste.

Cheapest defuse (no new training): (a) reframe the paper NOW as
claim-plus-bench-plus-negative ("a paradigm paper, not an application paper"
is already in §10 — promote that sentence to the abstract and title gloss,
e.g. "CANDID: ... I. Option-set recall as the load-bearing quantity");
(b) downgrade the P01 "capability claim" sentence to what was actually
shown — "an untrained decoupled proposer fails identically, consistent with
N03; a strong-proposer two-pass remains untested (explicit unknown)" — and
add that unknown to §12's checklist; (c) the decision the owner must make:
either train the set-loss architecture (§3) until one simulation family
shows R@K clearly above 0, or ship the honest-negative paper. There is no
cheap third option, and pretending otherwise is the fastest way to fail an
interview.

## Axis 4. Is the benchmark's distractor design defensible, given the gsm8k arithmetic rule?

Objection: three of six families use verbatim source inventories (sst2/arc/
hellaswag — fine), but gsm8k distractors are synthetic arithmetic neighbours
`[n, n+1, n−1, 2n, n+10]` (`bench/SOURCES.md:52`) and cruxeval/humaneval use
cyclic retrieved negatives from the same subset. The gsm8k rule produces
implausible options no real MCQ would contain, and gold-first ordering
("deduped, gold first", same line) means position robustness was never
tested. A sceptic says the simulation-side effect is measured on toy options.

Verdict: DOES NOT LAND as a confound, but LANDS as an audit flag. P03
already ran the exact ablation that answers it: varying only distractor
plausibility at fixed R@K=1 (arithmetic vs retrieved-neighbour vs random
strings, n=1319 full gsm8k) moves accuracy by at most 0.007
(`results/p03/summary.md` §2, `distractor_metrics.json`). That is the right
experiment and it came out clean. What remains: (i) gold-first ordering is
unexploited only because every scorer in the repo is position-free
(independent cosine per option, `closed_set.py:73-84`) — true but never
demonstrated; (ii) two metric-boundary warts are documented but unfixed:
`normalize_answer` does not strip thousands separators ("2,125" != "2125",
14/1319 gsm8k golds needed comma-rendered distractors, P03 §4) and K varies
within family at full size (arc {3,4,5}, gsm8k {2,4,5}, cruxeval {3,4}).

Cheapest defuse (all CPU-cheap): (a) one seeded shuffle-order rerun of N02
to prove position-freeness empirically (assert identical decisions);
(b) fix the thousands-separator case in `bench/metrics.py:20-35` and note it
in SOURCES.md; (c) keep per-item K-matching (already the design) and say so
in the paper's §4 — the K-variation is already handled, it just needs one
sentence so a reviewer does not "discover" it.

## Axis 5. Would a hiring manager see research or plumbing?

Objection, steelmanned: six thin wrappers around public datasets, a toy
hash-embedding scorer, 8-row fixtures behind the headline numbers, no trained
model that works, no latency/cost table, no demo, no Hugging Face artifact —
i.e. benchmark plumbing plus literature review. The "46 tests pass" line
tests harness code, not a model. A hiring manager skims for: a falsifiable
claim (present), an experiment that could have killed it (present,
preregistered in `experiments/n02/run.py`), an honest negative (present,
N03/P04-diverse), scale (now present: 14,369 rows / 215,535 decisions,
bit-identical rerun, `results/p04/SUMMARY.md` reproducibility note) — but
also for a thing that works, and there is no such thing yet.

Verdict: SPLIT. As a research artifact this is already above the bar for
honesty and preregistration hygiene — kill criteria declared in code before
results (`results/n02/falsification.md`), negatives reported in the same
voice as positives, full-size replication with determinism proof. That IS
research taste, and a good interviewer recognises it. As a portfolio
artifact it is incomplete: the paper draft (v0.1, 2026-10-05) is STALE
relative to the repo it describes — §12's checklist still lists "full-split
N02 re-run" as PENDING though `results/p04/n02_full` did it; §3/§9 say
"36/36 tests pass" though the suite is now 46 (`python3 -m pytest tests
bench/tests -q` → 46 passed); the abstract's "pooled Pearson r=0.999 over 30
points" describes the N01 fixture correlation (`results/n01/correlation.json`
pooled r=0.9987), which P03 itself says is the mechanical bound and must
never be cited as a finding. A manager who diffs the paper against the repo
finds rot on day zero.

Cheapest defuse, ordered: (a) resync the draft to the repo before anyone
external reads it — 46 tests, P04 full-size numbers promoted into §5/§6,
stale PENDINGs checked off, N01 r=0.999 demoted out of the abstract;
(b) add the missing portfolio surface: a one-command repro
(`PYTHONPATH=src python -m experiments.n02.run` already exists — verify it
bit-reproduces `results/n02/` from clean) plus a latency/cost table (all
numbers already logged: 0.57 s fixture, 438 s full-size CPU, ~0.8–1.1 CU
GPU); (c) decide the story: "we killed our own generator twice and can tell
you exactly where the bottleneck lives" is a STRONG interview narrative —
but only if the paper leads with it instead of burying it in §8.

## Axis 6. Which single sentence is most likely to be called an overclaim?

Candidate (paper §2, predictions (i)): "`R@K` predicts accuracy better than
any capability measure" (`docs/paper.md:73-74`). The package never runs any
competing capability measure — no difficulty covariate, no scorer-quality
covariate, no baseline predictor of any kind. "Better than any" is supported
by zero comparisons. A reviewer circles exactly this sentence: it is the
broadest claim in the paper and the only one with no experiment behind it.
Runner-up: the abstract's evidence parenthesis "(pooled recall–accuracy
φ = 0.434 ...)" — P03 §3.1 says citing φ restates the construction; the
abstract cites it as support anyway (`docs/paper.md:20`).

Verdict: LANDS. Both sentences must change.

Cheapest defuse: replace (i) with the measured claim — "within-task,
matched-K, same-scorer R@K contrasts predict accuracy sign in 6/6 families
(sign p=0.0156, fragile: n=6) and 60/60 difficulty strata at full size" —
and demote φ to the methods section labelled "degenerate by construction,
reported for completeness". One sentence each; no new data needed.

## The three most damaging objections, ranked

1. **The generator does not work, so there is no method yet (Axis 3).**
   Lands where: `results/p04/SUMMARY.md:57-64` (diverse recall 0.704 vs
   accuracy 0.374 — stronger negative at full size); `results/p01/summary.md:3-9`
   (two-pass 0/0 everywhere, one-pass 0/0 on 5/6); `docs/paper.md:79-113`
   (§3 architecture presented as contribution while §8 concedes generation
   unproven). Kills the model-paper framing; survives only as
   claim-plus-bench-plus-negative.
2. **The headline inference leans on a mechanical zero plus a saturated
   6-coin test (Axes 2+6).** Lands where: `experiments/n02/run.py:68-73`
   (random-arm 0 asserted by construction); `results/n02/metrics.json:516-526`
   (sign_test_gaps: minimum attainable p, one flip → 0.109);
   `docs/paper.md:73-74` ("better than any capability measure", zero
   baselines) and `docs/paper.md:20` (φ=0.434 cited as evidence despite
   P03 §3.1). Individually each is disclosed; jointly they let a sceptic
   redescribe the finding as "scorer picks gold at least once per family".
3. **The novelty word "generated" is undefined and the phrase table
   undermines it (Axis 1).** Lands where: `docs/novelty-claim.md:84-86`
   (unknown 4: GIVEN-vs-GENERATED is a judgement call);
   `docs/paper.md:111-113` (phrase-table retrieval keeps R@K computable —
   the fixed bank a reviewer will point at); `docs/prior-art.md:264-273`
   (D3 LAVOIR, the framing-dispute threat). A single definitional paragraph
   plus the bank-agnostic concession defuses most of it.

## Prioritised fix list (root execution order — damage order, cheapest first)

1. [docs, 30 min] Resync `docs/paper.md` to the repo: 46 tests (not 36;
   §3, §9), P04 full-size N02 numbers into §5/§6 (gaps +0.488/+0.244/
   +0.260/+0.201/+0.358/+0.324, φ=0.398 n=143690, scorer at/below chance
   on 3/6), check off the done §12 items (full-split N02). Unmeasured:
   nothing new needed — all numbers exist.
2. [docs, 30 min] Rewrite the two overclaim sentences (Axis 6): §2
   prediction (i) → measured within-task claim; abstract φ parenthesis →
   methods footnote labelled degenerate-by-construction. Unmeasured:
   the "better than any" comparison (mark UNMEASURED; add a competing-
   predictor experiment to §12 if the owner wants it).
3. [docs, 30 min] Define "generated" once and concede the bank-agnostic
   reading (Axis 1); give one-pass a principled leg or stop claiming it
   (joint training through set loss / latency budget).
4. [docs+framing, 1 h] Promote the honest-negative story to the abstract
   and title gloss (Axis 3/5): claim + bench + two killed generators.
   Owner decision required: train set-loss architecture to R@K>0 on one
   simulation family, or ship the negative-result paper. Unmeasured: any
   trained-model R@K>0 on simulation families.
5. [code+CPU, 1–2 h] Audit-flag reruns (Axis 4): seeded shuffle-order N02
   (prove position-freeness); thousands-separator fix in
   `bench/metrics.py:20-35`; one sentence on per-item K-matching in §4.
   Unmeasured until run: shuffle-invariance, post-fix gsm8k recall.
6. [code+CPU, 2–4 h] External-difficulty-proxy stratification rerun
   (Axis 2): ModernBERT-cosine pgold or input length as proxy; report
   whether the 60/60 survival holds. Unmeasured until run: proxy-
   independent stratification.
7. [scope decision] Strong-proposer two-pass (LLM proposer + P(True)
   scorer) is the untested real competitor (Axis 3/P01). Either run it or
   list it as an explicit unknown in §12 — do not let a reviewer be the
   first to name it. Unmeasured: full two-pass with a competent proposer.

## Unrun checks (explicit)

- No Colab/GPU used; no sessions created or stopped by this lane.
- Network verification of prior-art IDs not re-run (register records its
  own 2026-10-05 live verification per entry; re-checking 41 URLs adds
  nothing to the six axes).
- Shuffle-order rerun, metric-fix rerun, external-proxy stratification,
  strong-proposer two-pass: all UNMEASURED — named above, none attempted.
- Suite `python3 -m pytest tests bench/tests -q` → 46 passed, before and
  after (this change adds one markdown file, no code).
