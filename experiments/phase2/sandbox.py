"""Isolated subprocess sandbox for HumanEval, CRUXEval, and MBPP verification.

Executes untrusted generated Python code in a fresh isolated subprocess with:
  - Strict wall-clock timeout (default 3.0s) and POSIX process-group kill on timeout.
  - CPU time cap (RLIMIT_CPU) and file-write restriction (temp working directory +
    socket disabled inside child).
  - Zero unhandled exceptions returned to caller.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from typing import Optional, Sequence


_SANDBOX_PREAMBLE = """
import resource, socket, sys
try:
    resource.setrlimit(resource.RLIMIT_CPU, ({cpu_sec}, {cpu_sec}))
except Exception:
    pass
def _blocked(*args, **kwargs):
    raise RuntimeError("network disabled in sandbox")
socket.socket = _blocked
socket.create_connection = _blocked
"""


@dataclass
class SandboxResult:
    passed: bool
    error: Optional[str] = None
    timed_out: bool = False


def run_python_sandbox(
    code: str,
    *,
    timeout_sec: float = 3.0,
    cpu_sec: int = 3,
) -> SandboxResult:
    """Execute ``code`` in an isolated subprocess with strict wall/CPU/network guards."""
    script = _SANDBOX_PREAMBLE.format(cpu_sec=int(cpu_sec)) + "\n" + code
    with tempfile.TemporaryDirectory(prefix="candid_sbx_") as tmpdir:
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
            "HOME": tmpdir,
            "TMPDIR": tmpdir,
        }
        proc = subprocess.Popen(
            [sys.executable, "-I", "-c", script],
            cwd=tmpdir,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            _, stderr = proc.communicate(timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                proc.kill()
            proc.communicate()
            return SandboxResult(passed=False, error="timeout", timed_out=True)

        if proc.returncode == 0:
            return SandboxResult(passed=True, error=None, timed_out=False)
        err_tail = (stderr or "").strip().splitlines()
        msg = err_tail[-1] if err_tail else f"exit_code={proc.returncode}"
        return SandboxResult(passed=False, error=msg[:240], timed_out=False)


def evaluate_humaneval_candidate(
    prompt: str,
    candidate_completion: str,
    test_code: str,
    entry_point: str,
    timeout_sec: float = 3.0,
) -> SandboxResult:
    """Run official HumanEval unit test harness against a candidate completion."""
    # Handle models that either emit full function body or repeat the def signature
    comp = candidate_completion
    if f"def {entry_point}" in comp:
        program = f"{comp}\n\n{test_code}\ncheck({entry_point})\n"
    else:
        program = f"{prompt}{comp}\n\n{test_code}\ncheck({entry_point})\n"
    return run_python_sandbox(program, timeout_sec=timeout_sec)


def evaluate_mbpp_candidate(
    candidate_code: str,
    test_list: Sequence[str],
    test_setup_code: str = "",
    timeout_sec: float = 3.0,
) -> SandboxResult:
    """Run MBPP unit tests against a candidate Python function."""
    tests = "\n".join(test_list)
    program = f"{test_setup_code}\n{candidate_code}\n{tests}\n"
    return run_python_sandbox(program, timeout_sec=timeout_sec)
