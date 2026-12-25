"""Pure-stdlib SHA-256 manifest verifier for CANDID Phase 2 result artifacts.

Recursively discovers every ``manifest.json`` under ``--results-dir`` (default:
``results/phase2``), verifies that every recorded file exists and matches its
SHA-256 digest (and byte length when recorded), and emits a deterministic JSON
receipt to stdout.

Exit codes:
    0 -- Zero mismatches, zero missing files, and zero manifest parse errors
         (including when ``--results-dir`` contains no manifests on a sparse
         checkout, unless ``--require-manifests`` is passed).
    1 -- One or more hash/size mismatches, missing files, path-traversal
         entries, malformed manifests, or missing manifests under
         ``--require-manifests``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple


def sha256_file(path: Path) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of ``path`` using streaming reads."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _extract_expected(entry: Any) -> Tuple[Optional[str], Optional[int]]:
    """Support both ``{rel: {"sha256": ..., "bytes": ...}}`` and ``{rel: sha256}``."""
    if isinstance(entry, str):
        sha = entry.strip().lower()
        return (sha if sha else None), None
    if isinstance(entry, dict):
        raw_sha = entry.get("sha256")
        sha = raw_sha.strip().lower() if isinstance(raw_sha, str) and raw_sha.strip() else None
        raw_bytes = entry.get("bytes")
        expected_bytes = (
            raw_bytes
            if isinstance(raw_bytes, int) and not isinstance(raw_bytes, bool) and raw_bytes >= 0
            else None
        )
        return sha, expected_bytes
    return None, None


def _display_results_dir(results_dir: Path) -> str:
    """Return a privacy-safe display path without leaking absolute home prefixes."""
    if not results_dir.is_absolute():
        return results_dir.as_posix()
    try:
        return results_dir.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return results_dir.name or "."


def _relative_manifest_label(manifest_path: Path, results_root: Path) -> str:
    try:
        return manifest_path.resolve().relative_to(results_root.resolve()).as_posix()
    except ValueError:
        return manifest_path.name


GPU_REQUIRED_MANIFESTS = frozenset(
    {
        "s0s1_bundle/smoke/manifest.json",
        "s0s1_bundle/stage1/manifest.json",
        "stage0/smoke/manifest.json",
        "stage0/firewall/manifest.json",
        "stage1/manifest.json",
        "stage1_vllm/manifest.json",
        "stage2/manifest.json",
        "stage2_dqo_eval/manifest.json",
        "stage2_genrm/manifest.json",
        "stage2_genrm_eval/manifest.json",
        "stage2_grpo/manifest.json",
        "stage3/stage3a_firewall/manifest.json",
        "stage3_nli/manifest.json",
        "stage3_vllm_devcal/manifest.json",
    }
)


def verify_manifest(
    manifest_path: Path,
    *,
    results_root: Optional[Path] = None,
    require_gpu_provenance: bool = False,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Set[Path]]:
    """Verify a single ``manifest.json`` file and return summary + error lists."""
    root_for_label = results_root if results_root is not None else manifest_path.parent
    manifest_label = _relative_manifest_label(manifest_path, root_for_label)
    mismatches: List[Dict[str, Any]] = []
    missing_files: List[Dict[str, Any]] = []
    manifest_errors: List[Dict[str, Any]] = []
    verified_paths: Set[Path] = set()

    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        manifest_errors.append(
            {
                "manifest": manifest_label,
                "reason": "manifest_read_or_parse_error",
                "detail": str(exc),
            }
        )
        summary = {
            "manifest": manifest_label,
            "stage": None,
            "schema_version": None,
            "files_expected": 0,
            "files_verified": 0,
            "mismatches": 0,
            "missing_files": 0,
            "ok": False,
        }
        return summary, mismatches, missing_files, manifest_errors, verified_paths

    if not isinstance(payload, dict) or not isinstance(payload.get("files"), dict):
        manifest_errors.append(
            {
                "manifest": manifest_label,
                "reason": "invalid_manifest_schema",
                "detail": "manifest root must be a JSON object with a 'files' mapping",
            }
        )
        summary = {
            "manifest": manifest_label,
            "stage": payload.get("stage") if isinstance(payload, dict) else None,
            "schema_version": payload.get("schema_version") if isinstance(payload, dict) else None,
            "files_expected": 0,
            "files_verified": 0,
            "mismatches": 0,
            "missing_files": 0,
            "ok": False,
        }
        return summary, mismatches, missing_files, manifest_errors, verified_paths

    base_dir = manifest_path.parent.resolve()
    files_map: Dict[str, Any] = payload["files"]
    files_verified = 0

    for relpath in sorted(files_map.keys()):
        entry = files_map[relpath]
        expected_sha, expected_bytes = _extract_expected(entry)
        if not isinstance(relpath, str) or not relpath.strip() or Path(relpath).is_absolute():
            mismatches.append(
                {
                    "manifest": manifest_label,
                    "file": str(relpath),
                    "reason": "invalid_relative_path",
                }
            )
            continue

        candidate = (base_dir / relpath).resolve()
        try:
            candidate.relative_to(base_dir)
        except ValueError:
            mismatches.append(
                {
                    "manifest": manifest_label,
                    "file": relpath,
                    "reason": "path_traversal_rejected",
                }
            )
            continue

        if expected_sha is None:
            mismatches.append(
                {
                    "manifest": manifest_label,
                    "file": relpath,
                    "reason": "missing_expected_sha256",
                }
            )
            continue

        if not candidate.is_file():
            missing_files.append(
                {
                    "manifest": manifest_label,
                    "file": relpath,
                    "reason": "missing",
                }
            )
            continue

        actual_sha = sha256_file(candidate)
        if actual_sha != expected_sha:
            mismatches.append(
                {
                    "manifest": manifest_label,
                    "file": relpath,
                    "reason": "sha256_mismatch",
                    "expected_sha256": expected_sha,
                    "actual_sha256": actual_sha,
                }
            )
            continue

        if expected_bytes is not None:
            actual_bytes = candidate.stat().st_size
            if actual_bytes != expected_bytes:
                mismatches.append(
                    {
                        "manifest": manifest_label,
                        "file": relpath,
                        "reason": "size_mismatch",
                        "expected_bytes": expected_bytes,
                        "actual_bytes": actual_bytes,
                    }
                )
                continue

        files_verified += 1
        verified_paths.add(candidate)

    if require_gpu_provenance and manifest_label in GPU_REQUIRED_MANIFESTS:
        hw = payload.get("hardware") if isinstance(payload.get("hardware"), dict) else {}
        raw_gpu = hw.get("gpu_name")
        gpu_name = raw_gpu.strip().lower() if isinstance(raw_gpu, str) else ""
        raw_cuda = hw.get("cuda_available")
        wall = payload.get("wall_seconds")
        # JSON booleans and strings are not numeric provenance. Positive ints
        # need no float conversion (large JSON integers can overflow it).
        wall_ok = (
            (isinstance(wall, int) and not isinstance(wall, bool) and wall > 0)
            or (isinstance(wall, float) and math.isfinite(wall) and wall > 0.0)
        )
        if raw_cuda is not True or gpu_name in ("", "cpu", "none", "unknown") or not wall_ok:
            # Preserve the existing CPU receipt for genuinely declared CPU
            # hardware, but distinguish malformed input from that condition.
            reason = (
                "gpu_provenance_overwritten_with_cpu"
                if raw_cuda is False or gpu_name == "cpu"
                else "invalid_gpu_provenance"
            )
            manifest_errors.append(
                {
                    "manifest": manifest_label,
                    "reason": reason,
                    "detail": "Expected GPU provenance: cuda_available must be true, gpu_name must be a nonempty non-CPU, non-placeholder string, and wall_seconds must be a finite positive number.",
                }
            )

    summary = {
        "manifest": manifest_label,
        "stage": payload.get("stage"),
        "schema_version": payload.get("schema_version"),
        "files_expected": len(files_map),
        "files_verified": files_verified,
        "mismatches": len(mismatches),
        "missing_files": len(missing_files),
        "ok": len(mismatches) == 0 and len(missing_files) == 0 and len(manifest_errors) == 0,
    }
    return summary, mismatches, missing_files, manifest_errors, verified_paths


def verify_manifests(
    results_dir: Path | str,
    *,
    require_manifests: bool = False,
    require_gpu_provenance: bool = False,
) -> Dict[str, Any]:
    """Recursively verify every ``manifest.json`` under ``results_dir``."""
    root = Path(results_dir)
    display_dir = _display_results_dir(root)

    manifest_paths: List[Path] = (
        sorted(p for p in root.rglob("manifest.json") if p.is_file())
        if root.exists() and root.is_dir()
        else []
    )

    if not manifest_paths:
        status = "failed" if require_manifests else "skipped_no_manifests"
        return {
            "status": status,
            "results_dir": display_dir,
            "manifests_discovered": 0,
            "manifests_verified": 0,
            "files_verified": 0,
            "unique_files_verified": 0,
            "mismatches_count": 0,
            "missing_files_count": 0,
            "manifest_errors_count": 1 if require_manifests else 0,
            "manifests": [],
            "mismatches": [],
            "missing_files": [],
            "manifest_errors": (
                [
                    {
                        "manifest": display_dir,
                        "reason": "no_manifests_found",
                    }
                ]
                if require_manifests
                else []
            ),
        }

    manifest_summaries: List[Dict[str, Any]] = []
    all_mismatches: List[Dict[str, Any]] = []
    all_missing: List[Dict[str, Any]] = []
    all_errors: List[Dict[str, Any]] = []
    unique_verified_paths: Set[Path] = set()
    total_files_verified = 0
    manifests_verified = 0

    for manifest_path in manifest_paths:
        summary, mismatches, missing, errors, verified_paths = verify_manifest(
            manifest_path,
            results_root=root,
            require_gpu_provenance=require_gpu_provenance,
        )
        manifest_summaries.append(summary)
        all_mismatches.extend(mismatches)
        all_missing.extend(missing)
        all_errors.extend(errors)
        unique_verified_paths.update(verified_paths)
        total_files_verified += summary["files_verified"]
        if summary["ok"]:
            manifests_verified += 1

    ok = len(all_mismatches) == 0 and len(all_missing) == 0 and len(all_errors) == 0
    return {
        "status": "ok" if ok else "failed",
        "results_dir": display_dir,
        "manifests_discovered": len(manifest_paths),
        "manifests_verified": manifests_verified,
        "files_verified": total_files_verified,
        "unique_files_verified": len(unique_verified_paths),
        "mismatches_count": len(all_mismatches),
        "missing_files_count": len(all_missing),
        "manifest_errors_count": len(all_errors),
        "manifests": manifest_summaries,
        "mismatches": all_mismatches,
        "missing_files": all_missing,
        "manifest_errors": all_errors,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify SHA-256 manifests under CANDID Phase 2 results directory."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results/phase2"),
        help="Root directory to search recursively for manifest.json files.",
    )
    parser.add_argument(
        "--require-manifests",
        action="store_true",
        help="Fail non-zero if zero manifest.json files are discovered.",
    )
    parser.add_argument(
        "--require-gpu-provenance",
        action="store_true",
        help="Fail non-zero if any GPU-stage manifest records local CPU hardware provenance.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Omit per-manifest breakdown array from the JSON receipt.",
    )
    args = parser.parse_args(argv)

    receipt = verify_manifests(
        args.results_dir,
        require_manifests=args.require_manifests,
        require_gpu_provenance=args.require_gpu_provenance,
    )
    output = dict(receipt)
    if args.quiet:
        output.pop("manifests", None)
    print(json.dumps(output, indent=2, sort_keys=True))

    passed = (
        receipt["mismatches_count"] == 0
        and receipt["missing_files_count"] == 0
        and receipt["manifest_errors_count"] == 0
    )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
