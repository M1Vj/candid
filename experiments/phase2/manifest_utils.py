"""Deterministic SHA-256 manifest & atomic checkpoint utilities for CANDID Phase 2."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Optional


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(path: Path | str, payload: Dict[str, Any]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, p)
    return p


def gpu_hardware_summary() -> Dict[str, Any]:
    """Return privacy-safe hardware metadata (no hostnames/emails/user paths)."""
    info: Dict[str, Any] = {
        "python": platform.python_version(),
        "cuda_available": False,
        "gpu_name": "cpu",
        "gpu_vram_gb": 0.0,
    }
    try:
        import torch

        info["torch_version"] = torch.__version__
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info["cuda_available"] = True
            info["gpu_name"] = props.name
            info["gpu_vram_gb"] = round(props.total_memory / (1024.0 ** 3), 2)
            info["peak_vram_allocated_gb"] = round(
                torch.cuda.max_memory_allocated() / (1024.0 ** 3), 3
            )
    except Exception:
        pass
    return info


BINARY_WEIGHT_EXTENSIONS = frozenset({".safetensors", ".pt", ".pth", ".bin", ".ckpt"})


def write_stage_manifest(
    out_dir: Path | str,
    *,
    stage: str,
    extra: Optional[Dict[str, Any]] = None,
    wall_seconds: Optional[float] = None,
    hardware_override: Optional[Dict[str, Any]] = None,
    compute_provenance: Optional[str] = None,
) -> Path:
    """Write deterministic SHA-256 manifest covering non-weight artifact files in ``out_dir``."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    files: Dict[str, Dict[str, Any]] = {}
    for p in sorted(root.rglob("*")):
        if (
            p.is_file()
            and p.name != "manifest.json"
            and not p.name.endswith(".tmp")
            and p.suffix.lower() not in BINARY_WEIGHT_EXTENSIONS
        ):
            rel = str(p.relative_to(root))
            files[rel] = {
                "sha256": sha256_file(p),
                "bytes": p.stat().st_size,
            }
    hw = dict(hardware_override) if hardware_override is not None else gpu_hardware_summary()
    prov = (
        compute_provenance
        if compute_provenance is not None
        else (
            "dedicated Colab GPU compute"
            if hw.get("cuda_available")
            else "local CPU replay over Colab GPU artifacts"
        )
    )
    manifest = {
        "schema_version": "candid_phase2_manifest_v1",
        "stage": stage,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "wall_seconds": round(float(wall_seconds), 2) if wall_seconds is not None else None,
        "compute_provenance": prov,
        "hardware": hw,
        "files": files,
        "metadata": extra or {},
    }
    return atomic_write_json(root / "manifest.json", manifest)


class WallClockGuard:
    """Enforce internal <= 2400s wall-clock ceiling inside every 2700s Colab lease."""

    def __init__(self, limit_seconds: float = 2400.0) -> None:
        self.t0 = time.monotonic()
        self.limit_seconds = float(limit_seconds)

    def elapsed(self) -> float:
        return time.monotonic() - self.t0

    def remaining(self) -> float:
        return max(0.0, self.limit_seconds - self.elapsed())

    def should_stop(self, margin_seconds: float = 90.0) -> bool:
        return self.remaining() <= margin_seconds
