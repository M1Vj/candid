"""Colab isolated venv bootstrap specs (v2.1 Spec P0-2).

NEVER install vllm into venv_dream!
  - ``venv_dream``: transformers==4.49.0 (required by Dream-7B; avoids HKUNLP/Dream#83
    crash on transformers>=5.x), peft>=0.14.0,<0.16, accelerate, datasets, sentencepiece,
    protobuf. Runs ModernBERT-large, Dream-7B, DeBERTa-v3-large NLI, and Qwen2.5-7B PyTorch-SDPA.
  - ``venv_vllm``: isolated vLLM venv strictly for Qwen2.5-7B-Instruct vLLM latency ceiling
    (Stage 1) and Stage 3c Bo8 generation bursts.

Uses ``virtualenv --system-site-packages`` (not stdlib ``venv``) because Colab Ubuntu
images omit ``python3-venv`` / ``ensurepip``.
"""

from __future__ import annotations

VENV_DREAM_PACKAGES = [
    "transformers==4.49.0",
    "peft>=0.14.0,<0.16",
    "accelerate>=1.2.0",
    "bitsandbytes>=0.45.0",
    "datasets>=3.2.0,<4.0",
    "sentencepiece",
    "protobuf",
    "einops",
    "scipy",
]

VENV_VLLM_PACKAGES = [
    "vllm",
    "datasets>=3.2.0,<4.0",
]


def build_venv_bootstrap_shell(venv_name: str, venv_dir: str | None = None) -> str:
    """Return bash snippet creating/reusing an isolated Colab venv reusing system torch."""
    if venv_name not in ("venv_dream", "venv_vllm"):
        raise ValueError(f"Unknown venv_name {venv_name!r}")
    target = venv_dir or f"/content/{venv_name}"
    if venv_name == "venv_dream":
        # Install virtualenv (works on all Colab images without apt python3-venv),
        # inherit system CUDA torch via --system-site-packages, then isolate exact
        # transformers==4.49.0 (NO vllm!) inside venv_dream.
        pkgs = " ".join(f'"{p}"' for p in VENV_DREAM_PACKAGES)
        return (
            f'set -euo pipefail\n'
            f'if [ ! -f "{target}/.ready" ]; then\n'
            f'  python3 -m pip install -q virtualenv\n'
            f'  python3 -m virtualenv --system-site-packages "{target}"\n'
            f'  "{target}/bin/pip" install -q --ignore-installed --no-deps "transformers==4.49.0"\n'
            f'  "{target}/bin/pip" install -q {pkgs}\n'
            f'  touch "{target}/.ready"\n'
            f'fi\n'
        )
    # Isolated vllm venv (does NOT touch venv_dream)
    pkgs = " ".join(f'"{p}"' for p in VENV_VLLM_PACKAGES)
    return (
        f'set -euo pipefail\n'
        f'if [ ! -f "{target}/.ready" ]; then\n'
        f'  python3 -m pip install -q virtualenv\n'
        f'  python3 -m virtualenv --system-site-packages "{target}"\n'
        f'  "{target}/bin/pip" install -q {pkgs}\n'
        f'  touch "{target}/.ready"\n'
        f'fi\n'
    )
