# N02 falsification statement (computed from this lane's own numbers)

Central claim under test (CANDID-DESIGN.md): option-set recall R@K predicts
accuracy better than any capability measure, and the published 99%-vs-12%
spread collapses once R@K is controlled for.

What would falsify it (pre-declared): EITHER (a) the matched-K contrast
fails -- the random-options arm (R@K=0) matches or beats gold-plus-distractors
(R@K=1) within the same family, i.e. any family gap <= 0; OR (b) the
within-task association vanishes -- pooled recall-accuracy phi <= 0; OR (c)
the oracle arm fails its ceiling (accuracy < 1.0 anywhere, which would show
a broken harness rather than a live effect).

Observed: family gaps (B minus C) = {'sst2': 0.575, 'arc_challenge': 0.275, 'hellaswag': 0.2, 'gsm8k': 0.15, 'cruxeval': 0.325, 'humaneval': 0.375};
all six positive: True. Sign test (6 families as 6 coins): one-sided
p = 0.0156. Pooled phi (descriptive, binary
data) = 0.434. Oracle ceiling 1.0 on
6/6 families; random arm at 0.0 (<= chance)
on 6/6 families.

Verdict on this lane's evidence: the claim SURVIVES this kill experiment --
raising R@K from 0 to 1 at matched K, same scorer, same task, raises accuracy
in all six families spanning both task types. It would have DIED on any
non-positive gap, any non-positive phi, or a sub-ceiling oracle.
