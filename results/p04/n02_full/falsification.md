# N02-full falsification statement (computed from this lane's own numbers)

Full public splits (n=14369 rows total), same three arms, same scorer, 5 seeds.

Observed family gaps (B minus C) = {'sst2': 0.4883, 'arc_challenge': 0.2439, 'hellaswag': 0.2597, 'gsm8k': 0.2005, 'cruxeval': 0.3583, 'humaneval': 0.3244};
all six positive: True. Sign test (6 families as 6 coins): one-sided
p = 0.0156. Pooled phi (descriptive, binary
data) = 0.398 (n=143690). Oracle ceiling 1.0 on
6/6 families; random arm at/below chance on 6/6.

Verdict on this lane's evidence: the claim SURVIVES at full split size --
raising R@K from 0 to 1 at matched K, same scorer, same task, raises accuracy
in all six families spanning both task types. It would have DIED on any
non-positive gap, any non-positive phi, or a sub-ceiling oracle.
