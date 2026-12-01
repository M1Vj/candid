# REPRODUCE.md — exact environment and commands

All paths are relative to the repo root (`/Users/vjmabansag/projects/candid` unless you cloned elsewhere). No step requires a GPU except the ones marked `[GPU]`. Nothing requires uploading, publishing, or committing.

## 1. Environment

Observed working environment (2026-10-05, local Mac):

- `python3 --version` → `Python 3.14.7`
- `python3 -c "import torch; print(torch.__version__)"` → `2.11.0`
- `python3 -c "import numpy; print(numpy.__version__)"` → `2.4.4`
- `python3 -m pytest --version` → `pytest 9.1.1`
- Install: `pip install -e '.[test]'` (package `candid 0.1.0`, `pyproject.toml`; runtime deps `torch>=2.0`, `numpy>=1.24`; test extra `pytest>=7`).

GPU jobs (trained pilots, already run — do NOT re-run to verify this release) used Colab T4-class accelerators, ~39 GPU-min total for the four P04 jobs (≈0.8 CU at T4 burn 1.19 CU/hr, ≈1.1 CU at L4 1.71 CU/hr; source `results/p04/SUMMARY.md`). Verifying this release needs 0 CU.

## 2. Network / proxy bypass (mandatory on this machine)

`HTTPS_PROXY` / `HTTP_PROXY` point at `127.0.0.1:58444`, an LLM-only dispatcher that 403s every other host. Every Google/HF fetch must bypass it:

```bash
NX=(env -u HTTPS_PROXY -u HTTP_PROXY -u https_proxy -u http_proxy)
$NX colab --auth adc ls
```

- Always pass `--auth adc` before the `colab` subcommand (the CLI default token belongs to a different account without the paid-plan entitlement; symptom without the flag: `Backend rejected accelerator ... You may not have quota or entitlement`).
- The `nx` wrapper (`/var/folders/46/0ws3y4716x75ky8sfg0p3jb00000gn/T/opencode/jevlab/nx`) does the same bypass for HTTP: `.../nx curl -s "<url>"`.
- Full skill text: `~/.config/opencode/skills/colab-gpu-remote-compute/SKILL.md`.

## 3. Checks (before and after any change)

```bash
python3 -m pytest tests bench/tests -q
```

The original research release recorded `46 passed` before and after its release-surface change (see `docs/paper.md` §9). That number describes the historical release, not the current suite.

### Export the reviewed portfolio (offline)

`python3 build_portfolio.py` writes a byte-for-byte copy of the checked-in
`PORTFOLIO.md` to stdout. Use `--output portfolio-copy.md` to write a new
file without overwriting an existing one. Do not redirect stdout to
`PORTFOLIO.md`: the shell truncates the file before Python starts. The exporter
does not rebuild research claims from aggregate results, fetch data, or change source files.
Run `python3 -m unittest discover -s tests -p test_build_portfolio.py` for these CLI checks.

## 4. Headline table (the one command from README.md)

```bash
PYTHONPATH=src python3 -m experiments.n02.run
```

- What it does: 3 arms (oracle / realistic / random) × 6 families × 8 fixture rows × 5 seeds = 720 CPU decisions, same scorer throughout. Local CPU only (≈0.6 s observed), no downloads, no training.
- Writes: `results/n02/{metrics.json,table.csv,table.md,figure.svg,falsification.md}`.
- Verify: `git diff --stat results/n02/` should show no content change on a healthy rerun (wall-seconds field excepted); the P04 rerun of the full-size analogue was byte-identical except `cpu_wall_seconds` (source `results/p04/SUMMARY.md`).

## 5. Full-size kill experiment (CPU; provenance fetch needs network)

```bash
PYTHONPATH=src python3 experiments/p04/n02_full.py
```

- Reads `results/p04/n02_full_rows/*.jsonl` (built by `experiments/p04/fetch_full.py` over the `nx` proxy-bypass route; fetch ≈10.8 s wall; row counts match `bench/SOURCES.md` on 6/6 families — source `results/p04/fetch_manifest.json`).
- Writes `results/p04/n02_full/{metrics.json,table.csv,table.md,falsification.md}` (≈438 s local Mac CPU, 215,535 decisions, 0 CU).
- K varies within arc `{3,4,5}`, gsm8k `{2,4,5}`, cruxeval `{3,4}`; chance is per-row `1/K` with a K-subgroup breakdown in the table. Do not compare raw accuracies across items with different K.

## 6. Controls (CPU)

```bash
PYTHONPATH=src python3 experiments/p03/run_within.py      # within-task stratification → results/p03/within_metrics.json, within_table.md/csv
PYTHONPATH=src python3 experiments/p03/run_distractors.py # gsm8k distractor regimes → results/p03/distractor_metrics.json
PYTHONPATH=src python3 experiments/p02/run.py             # solver assignment check → results/p02/metrics.json, table.md
```

All three are local-CPU (within ≈4 min wall, distractors ≈6 s, P02 ≈0.3 s). P02 needs no GPU. P03 fetch step (`experiments/p03/fetch_full.py`, `build_full.py`) is the only network step; everything else is offline.

## 7. Trained pilots [GPU — already run; listed for provenance, not for re-execution]

```bash
# DO NOT re-run to verify the release. Each line is a Colab T4 job (see skill §3 for the run/download/stop pattern).
python3 experiments/n01/n01_job.py        # pilot training → results/n01/metrics_eval.json, metrics_sim.json, correlation.json
python3 experiments/n03/n03_job.py        # control/diverse/openbank → results/n03/summary.md + metrics_*.json
python3 experiments/p01/p01_job.py --regime eval|sim  # then: python3 experiments/p01/analyze.py results/p01/metrics_eval.json results/p01/metrics_sim.json results/p01
python3 experiments/p04/p04_n01_job.py    # full-size control/diverse retrains → results/p04/trained_full_table.md/csv
python3 experiments/p04/p04_n03_job.py
```

- Config shared by all trained runs: frozen `answerdotai/ModernBERT-base`, K = 16 option queries, 3 epochs, batch 32, lr 1e-4, seed 0 (sources `results/n01/metrics_eval.json`, `results/p01/summary.md`).
- P04 lane diffs vs N01/N03 are batching-only (46-line diffs, §D3/D4 in the job headers); eval ranges are offset-8 disjoint partitions (cruxeval eval 400 / train 360 / cal 40; humaneval eval 84 / train 60 / cal 20 — source `results/p04/SUMMARY.md`).
- Colab pattern per job: `env -u HTTPS_PROXY ... colab --auth adc run --gpu T4 --session <name> --keep --timeout 3600 <job> ...`, pull each artifact with one `colab download` per file, then `colab --auth adc stop -s <name>`. Never leave a session running; `colab --auth adc ls` must be empty afterwards.
- P01 cost observed: eval 490.3 s + sim 369.0 s ≈ 0.28 CU. P04 cost observed: 2347 s total ≈ 0.8–1.1 CU. Far under any cap; still, do not re-burn.

## 8. What is NOT reproduced here

- Trained-model ECE/Brier/selective-risk/abstention-calibration curves and latency tables (paper §5/§12 `[PENDING]`).
- Per-seed trained repeats at full size (seed 0 only).
- N03 openbank variant at full size (out of lane scope, not run).
- `normalize_answer` limitation: thousands separators are not stripped (`"2,125" != "2125"`); 14/1319 gsm8k golds needed comma-rendered distractors to keep R@K=1 exact (source `results/p03/summary.md` §4).
