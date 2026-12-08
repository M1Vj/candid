# Dataset Card: CANDID six-family option-recall suite

## Dataset Details

- **What it is:** six benchmark families assembled to straddle the evaluation/simulation boundary, each row carrying the verbatim gold answer plus the gold option set so option-set recall `R@K` is computable. Loaders `bench/loaders.py`; metric `bench/metrics.py`; provenance `bench/SOURCES.md` (fetched 2026-10-05 over the proxy-bypass route, every HTTP status observed directly).
- **Task-type tags** cite the boundary reasoning in `bench/SOURCES.md`: *evaluation* = the right option can be judged from what the input describes; *simulation* = the right option depends on computing or predicting something not in the input.
- **Splits used (public val/test; no private data):**

| family | type | HF id | config / split | rows | fixture K | full-split K |
|---|---|---|---|---|---|---|
| sst2 | evaluation | `stanfordnlp/sst2` | `default` / validation | 872 | 2 | 2 |
| arc_challenge | evaluation | `allenai/ai2_arc` | `ARC-Challenge` / test | 1172 | 4 | 3, 4, 5 |
| hellaswag | evaluation | `Rowan/hellaswag` | `default` / validation | 10042 | 4 | 4 |
| gsm8k | simulation | `openai/gsm8k` | `socratic` / test | 1319 | 5 | 2, 4, 5 |
| cruxeval | simulation | `cruxeval-org/cruxeval` | `default` / test | 800 | 4 | 3, 4 |
| humaneval | simulation | `openai/openai_humaneval` | `openai_humaneval` / test | 164 | 4 | 4 |

Total 14,369 rows (872 + 1172 + 10042 + 1319 + 800 + 164). Full-split K varies because fixture 8-rows were constant-K by luck; chance is per-row `1/K` with a K-subgroup breakdown in `results/p04/n02_full/table.md` (source `results/p04/SUMMARY.md`).

## Pinned Revisions and Licences

Dataset SHAs below are the `bench/SOURCES.md` pins (HF API, HTTP 200 at fetch time). They are **not** git-resolvable revisions (probing them via `hf_hub` tree/download 404s — these datasets ship native parquet); continuity is proved instead by first-8-rows-equal-fixtures-verbatim on all six families plus matching totals, with per-file content SHA256 as the true pin (source `results/p04/fetch_manifest.json`, `results/p04/SUMMARY.md`).

| family | SOURCES.md pin | content SHA256 (prefix) | licence (per HF `cardData` at fetch) |
|---|---|---|---|
| sst2 | `8d51e7e4887a4caaa95b3fbebbf53c0490b58bbb` | `fb00fe00…` | `unknown` — upstream SST-2 ships with no explicit licence; recorded as unknown, not assumed |
| arc_challenge | `210d026faf9955652af8916fad021475a3f00453` | `62f03257…` | `cc-by-sa-4.0` |
| hellaswag | `218ec52e09a7e7462a5400043bb9a69a41d06b76` | `89981307…` | mirror `cardData` null → recorded unknown on the mirror; upstream HellaSwag is MIT (not re-verified this lane) |
| gsm8k | `740312add88f781978c0658806c59bc2815b9866` | `477dba70…` | `mit` |
| cruxeval | `b96af0450242eb4da433032b90998f25588a5d0f` | `8368b810…` | `mit` |
| humaneval | `7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544` | `2f2871a1…` | `mit` |

Known drift: the live HF API SHA for ARC differs by one hex char from the recorded pin (`…5653af…` live vs `…5652af…` recorded); a sibling lane's cached HF ref agrees with live; row count still 1172/1172; content drift unassessed; `bench/SOURCES.md` not edited outside lane ownership (source `results/p03/summary.md` §4).

## Distractor / Option-Set Provenance (per family)

- **sst2 / arc / hellaswag:** verbatim source inventories in source order (sst2 `["negative","positive"]`; arc 4 choice texts at `answerKey`; hellaswag 4 `endings`) — so `R@K` is exact.
- **gsm8k:** gold is the verbatim number after `#### ` (regex `####\s*(.+)`; all 8 sampled golds integers); distractors by documented synthetic rule `[n, n+1, n−1 (if ≥ 0), 2n, n+10]` as strings, deduped, gold first. Distractors derived, gold verbatim.
- **cruxeval / humaneval:** gold verbatim (`output` / `canonical_solution`); option set = gold + outputs/solutions of the next 3 fixture rows (cyclic retrieved negatives — real labels only, no invention).
- **Matching rule** (`bench/metrics.py:20-35`): surrounding whitespace stripped, internal whitespace collapsed, lowercased; numeric answers compared by value (`"18"` matches `"18.0"`). Limitation: thousands separators not stripped (`"2,125" != "2125"`); 14/1319 gsm8k golds needed comma-rendered distractors to keep R@K=1 exact.

## Partitions

- **Dev fixtures:** `bench/fixtures/*.jsonl`, 8 rows each (48 total, ~30 KB), built by `bench/build_fixtures.py` from raw `rows` payloads.
- **N02 / P02 / P03-CPU arms:** fixtures (N02/P02) or exhaustive full splits (P03/P04-N02-full: all 14,369 rows).
- **Trained pilots (N01/N03/P01):** fixture-offset splits (e.g. eval-regime train 1500/1058/1500, cal 100/60/100, eval 200×3 — source `results/n01/metrics_eval.json`).
- **Trained full-size (P04):** eval = public rows from offset 8 (sst2 864, arc 1164, hellaswag 10034, gsm8k 1311); cruxeval/humaneval ship test-only so the full split is exhaustively partitioned into disjoint train/cal/eval (cruxeval 360/40/400 = 800; humaneval 60/20/84 = 164). Nothing held out twice; no row trained-on and evaluated-on (source `results/p04/SUMMARY.md`).

## Intended Use and Limits

- **Use:** measuring `R@K` and its within-task effect on accuracy with a fixed scorer at matched K — the kill experiment the suite was built for.
- **Do not use** fixture accuracies as model-quality numbers (the P03/N02 scorers are deliberately weak hash-embedding scorers so gold presence is the only lever; gsm8k R1 accuracy sits at chance by construction).
- **Not included:** PlanBench instances (GitHub lookups 404'd — no labels fabricated); BBH held as backup; non-English / non-arXiv / industry-internal sources untouched.

## How to Load

```bash
PYTHONPATH=src python3 -c "from bench.loaders import load_all; d=load_all(); print({k: len(v) for k,v in d.items()})"
PYTHONPATH=src python3 -m experiments.n02.run   # 720 CPU decisions → results/n02/
```

Full-split fetch (network, `nx` route): `python3 experiments/p04/fetch_full.py` (≈10.8 s) → `results/p04/fetch_manifest.json` + `results/p04/n02_full_rows/*.jsonl`.
