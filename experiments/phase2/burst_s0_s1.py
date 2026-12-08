"""Combined Stage 0-smoke + Stage 1 Latency Parity & Dream-7B Bake-Off burst.

Reuses the same bootstrapped venv_dream and cached HuggingFace weights inside a single
<=40-min Colab lease (WallClockGuard 2400s), saving checkpoints incrementally after each
sub-step so zero GPU work is ever wasted across leases.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path


def _run(cmd: list[str]) -> int:
    print(f"[burst_s0_s1] Running: {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd).returncode


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--total-wall-guard-sec", type=float, default=1800.0)
    args = ap.parse_args()

    t_start = time.monotonic()
    out = Path(args.outdir)
    smoke_dir = out / "smoke"
    s1_dir = out / "stage1"
    smoke_dir.mkdir(parents=True, exist_ok=True)
    s1_dir.mkdir(parents=True, exist_ok=True)

    here = Path(__file__).resolve().parent
    # 1. Stage 0-smoke (skipped automatically if already passed in synced outdir)
    if not (smoke_dir / "stage0_smoke_report.json").is_file():
        rc = _run([sys.executable, str(here / "stage0_smoke.py"), "--outdir", str(smoke_dir)])
        if rc != 0:
            return rc

    rem_guard = max(300.0, args.total_wall_guard_sec - (time.monotonic() - t_start))
    # 2. Stage 1 latency parity + Dream-7B Fast-dLLM + D5P4 bake-off (T in {4, 8})
    lat_flag = [] if (s1_dir / "latency_parity_pytorch.json").is_file() else ["--run-latency"]
    rc = _run(
        [
            sys.executable,
            str(here / "stage1_bakeoff.py"),
            "--outdir",
            str(s1_dir),
            *lat_flag,
            "--families",
            "humaneval,cruxeval,gsm8k",
            "--steps",
            "4,8",
            "--humaneval-cap",
            "84",
            "--cruxeval-cap",
            "150",
            "--gsm8k-cap",
            "150",
            "--seed",
            str(args.seed),
            "--wall-guard-sec",
            f"{rem_guard:.1f}",
        ]
    )
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
