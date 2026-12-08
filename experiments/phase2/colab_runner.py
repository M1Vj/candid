"""Privacy-clean Colab burst runner delegating GPU leases to the external lease broker.

Never stores any account email, profile name, or OAuth token in this repository.
Builds a lightweight staging directory (src/candid, bench/metrics.py, experiments/phase2)
for fast ~1-2s upload, runs the worker strictly inside isolated venv_dream or venv_vllm
(v2.1 Spec P0-2), and syncs checkpoints + SHA-256 manifests back before VM stop.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from experiments.phase2.venv_bootstrap import build_venv_bootstrap_shell

def resolve_lease_broker(cli_broker: str | None = None) -> Path:
    """Resolve the external GPU lease broker path from ``--broker`` or ``CANDID_COLAB_BROKER``."""
    raw = (cli_broker or os.environ.get("CANDID_COLAB_BROKER", "")).strip()
    if not raw:
        raise ValueError(
            "Lease broker path is required: pass --broker /path/to/lease_broker.py "
            "or set the CANDID_COLAB_BROKER environment variable."
        )
    return Path(raw).expanduser()


def build_staging_dir(repo_root: Path, staging_dir: Path) -> None:
    """Copy only the lightweight code tree needed on Colab (excludes .git and large results)."""
    for rel in (
        "src/candid",
        "bench/__init__.py",
        "bench/metrics.py",
        "experiments/__init__.py",
        "experiments/phase2",
        "results/p04/fetch_manifest.json",
    ):
        src = repo_root / rel
        if not src.exists():
            continue
        dst = staging_dir / rel
        if src.is_dir():
            shutil.copytree(
                src,
                dst,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store"),
            )
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    # Ensure experiments/__init__.py exists for clean imports
    init_exp = staging_dir / "experiments" / "__init__.py"
    if not init_exp.exists():
        init_exp.parent.mkdir(parents=True, exist_ok=True)
        init_exp.write_text("", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="Launch an atomic <=40-min Colab GPU burst.")
    ap.add_argument(
        "--broker",
        default=None,
        help="Path to the external GPU lease broker executable (or set CANDID_COLAB_BROKER).",
    )
    ap.add_argument("--worker", required=True, help="Worker module path, e.g. experiments/phase2/stage0_smoke.py")
    ap.add_argument("--venv", choices=["venv_dream", "venv_vllm"], default="venv_dream")
    ap.add_argument("--gpu", default="A100", choices=["H100", "A100", "L4", "T4", "G4"])
    ap.add_argument("--gpu-pool", default=None, help="Optional GPU pool name forwarded to the external lease broker")
    ap.add_argument("--wait-timeout-sec", type=int, default=None, help="Optional broker slot wait timeout in seconds")
    ap.add_argument("--high-mem", action="store_true")
    ap.add_argument("--session", required=True)
    ap.add_argument("--local-out", required=True, help="Local directory under results/phase2/ to sync down")
    ap.add_argument(
        "--skip-sync-local-out-up",
        action="store_true",
        help="Skip uploading existing local-out files before running the worker",
    )
    ap.add_argument("--timeout", type=int, default=2700)
    ap.add_argument("--max-queue-retries", type=int, default=4, help="Re-enter lease broker queue on 3600s slot wait timeout")
    ap.add_argument("--extra-sync-up", default=None, help="Optional local dir of checkpoints/LoRAs to upload to /content/candid_p2/inputs")
    ap.add_argument("worker_args", nargs=argparse.REMAINDER, help="Arguments passed after -- to worker script")
    args = ap.parse_args()

    try:
        lease_broker = resolve_lease_broker(args.broker)
    except ValueError as exc:
        ap.error(str(exc))

    repo_root = Path(__file__).resolve().parents[2]
    local_out = Path(args.local_out).resolve()
    local_out.mkdir(parents=True, exist_ok=True)

    worker_args = list(args.worker_args)
    if worker_args and worker_args[0] == "--":
        worker_args = worker_args[1:]

    remote_root = "/content/candid_p2"
    remote_out = f"{remote_root}/out"
    venv_dir = f"/content/{args.venv}"
    bootstrap_sh = build_venv_bootstrap_shell(args.venv, venv_dir=venv_dir)

    # Ephemeral launcher script run by the external lease broker inside Colab Jupyter kernel
    worker_cmd = [
        f"{venv_dir}/bin/python",
        f"{remote_root}/{args.worker}",
        "--outdir",
        remote_out,
        *worker_args,
    ]
    launcher_code = f"""
import os, subprocess, sys
os.makedirs({remote_out!r}, exist_ok=True)
def _run_stream(cmd, env=None):
    p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert p.stdout is not None
    for line in p.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
    return p.wait()

bootstrap = {bootstrap_sh!r}
print("[colab_runner] Bootstrapping {args.venv}...", flush=True)
rc0 = _run_stream(["bash", "-lc", bootstrap])
if rc0 != 0:
    raise SystemExit(rc0)
env = os.environ.copy()
env["PYTHONPATH"] = f"{remote_root}/src:{remote_root}"
env["TOKENIZERS_PARALLELISM"] = "false"
env["HF_HUB_DISABLE_TELEMETRY"] = "1"
cmd = {worker_cmd!r}
print("[colab_runner] Launching:", " ".join(cmd), flush=True)
rc1 = _run_stream(cmd, env=env)
if rc1 != 0:
    raise SystemExit(rc1)
"""

    with tempfile.TemporaryDirectory(prefix="candid_stage_") as tmp:
        tmp_path = Path(tmp)
        stage_dir = tmp_path / "pkg"
        build_staging_dir(repo_root, stage_dir)
        if args.extra_sync_up:
            extra_src = Path(args.extra_sync_up).resolve()
            if extra_src.is_dir():
                shutil.copytree(extra_src, stage_dir / "inputs", dirs_exist_ok=True)
        # Also sync existing local_out checkpoints up for seamless resume, always excluding
        # binary model weight files so uploads stay well below Colab's 128 MiB Contents API limit.
        if not args.skip_sync_local_out_up and any(local_out.iterdir()):
            shutil.copytree(
                local_out,
                stage_dir / "out",
                dirs_exist_ok=True,
                ignore=shutil.ignore_patterns("*.safetensors", "*.bin", "*.pt", ".DS_Store"),
            )
        launcher_file = tmp_path / f"launch_{args.session}.py"
        launcher_file.write_text(launcher_code, encoding="utf-8")

        broker_cmd = [
            str(lease_broker),
            "run-script",
            "--project",
            "candid-p2",
            "--gpu",
            args.gpu,
            "--session",
            args.session,
            "--remote-dir",
            remote_root,
            "--sync-up",
            str(stage_dir),
            "--script",
            str(launcher_file),
            "--sync-down-remote",
            remote_out,
            "--sync-down-local",
            str(local_out),
            "--timeout",
            str(args.timeout),
        ]
        if args.high_mem:
            broker_cmd.append("--high-mem")
        if args.gpu_pool:
            broker_cmd.extend(["--gpu-pool", str(args.gpu_pool)])
        if args.wait_timeout_sec is not None:
            broker_cmd.extend(["--wait-timeout-sec", str(args.wait_timeout_sec)])
        for attempt in range(1, max(1, args.max_queue_retries) + 1):
            proc = subprocess.run(broker_cmd)
            if proc.returncode == 0:
                return 0
            # Only retry if no remote output was produced yet (e.g. slot queue timeout or transient 503)
            if attempt < args.max_queue_retries:
                print(
                    f"[colab_runner] Attempt {attempt}/{args.max_queue_retries} exited {proc.returncode}; "
                    f"re-entering lease broker queue in 5s...",
                    flush=True,
                )
                import time

                time.sleep(5.0)
        return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
