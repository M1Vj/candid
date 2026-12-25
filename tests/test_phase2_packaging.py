"""Packaging, citation, license, CI workflow, and manifest-verifier tests."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict

import pytest

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib  # type: ignore[no-redef]

try:
    import yaml
except ModuleNotFoundError:  # pragma: no cover
    yaml = None  # type: ignore[assignment]


REPO_ROOT = Path(__file__).resolve().parents[1]
VERIFY_MANIFESTS_SCRIPT = REPO_ROOT / "experiments" / "phase2" / "verify_manifests.py"

FORBIDDEN_CORE_DEPS = {
    "transformers",
    "vllm",
    "datasets",
    "accelerate",
    "bitsandbytes",
    "peft",
    "trl",
    "deepspeed",
    "flash-attn",
    "scipy",
    "matplotlib",
}


def _parse_yaml_or_fallback(path: Path) -> Dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    if yaml is not None:
        loaded = yaml.safe_load(text)
        assert isinstance(loaded, dict), f"{path.name} did not parse to a YAML mapping"
        return loaded
    # Minimal stdlib fallback when PyYAML is absent: extract top-level scalar keys.
    parsed: Dict[str, Any] = {}
    for line in text.splitlines():
        if not line or line.startswith((" ", "\t", "#")):
            continue
        if ":" in line:
            key, val = line.split(":", 1)
            parsed[key.strip()] = val.strip().strip('"').strip("'")
    return parsed


def _dep_name(spec: str) -> str:
    match = re.match(r"^\s*([A-Za-z0-9_.-]+)", spec)
    assert match, f"Unparseable dependency spec: {spec!r}"
    return match.group(1).lower()


def test_pyproject_core_dependencies_strictly_torch_and_numpy() -> None:
    pyproject_path = REPO_ROOT / "pyproject.toml"
    assert pyproject_path.is_file(), "pyproject.toml must exist"

    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    project = data["project"]
    deps = project["dependencies"]
    assert isinstance(deps, list)

    dep_names = [_dep_name(spec) for spec in deps]
    assert set(dep_names) == {"torch", "numpy"}, f"Core deps must be strictly torch + numpy, got {deps!r}"
    assert len(dep_names) == 2
    assert set(dep_names).isdisjoint(FORBIDDEN_CORE_DEPS)

    license_field = project.get("license")
    if isinstance(license_field, dict):
        assert license_field.get("text") == "Apache-2.0"
    else:
        assert license_field == "Apache-2.0"

    opt_deps = project.get("optional-dependencies", {})
    test_deps = opt_deps.get("test", [])
    assert isinstance(test_deps, list)
    test_dep_names = {_dep_name(spec) for spec in test_deps}
    assert "pytest" in test_dep_names
    assert "matplotlib" in test_dep_names, f"test extras must include matplotlib, got {test_deps!r}"


def test_citation_cff_valid_and_required_keys() -> None:
    citation_path = REPO_ROOT / "CITATION.cff"
    assert citation_path.is_file(), "CITATION.cff must exist"

    raw = citation_path.read_text(encoding="utf-8")
    parsed = _parse_yaml_or_fallback(citation_path)

    assert str(parsed.get("cff-version")) == "1.2.0"
    assert isinstance(parsed.get("title"), str) and "CANDID" in parsed["title"]
    assert parsed.get("license") == "Apache-2.0"
    assert str(parsed.get("version")) == "0.1.0"
    assert str(parsed.get("date-released")) == "2026-12-07"
    assert parsed.get("repository-code") == "https://github.com/M1Vj/candid"
    assert isinstance(parsed.get("message"), str) and len(parsed["message"]) > 10

    if yaml is not None:
        assert isinstance(parsed.get("abstract"), str) and len(parsed["abstract"]) >= 80
        assert isinstance(parsed.get("authors"), list) and len(parsed["authors"]) >= 1
        author = parsed["authors"][0]
        assert author.get("family-names") == "Mabansag"
        assert author.get("given-names") == "Vj Formaran"
        assert author.get("alias") == "M1Vj"
        assert author.get("orcid") == "https://orcid.org/0009-0003-3716-3129"
        assert author.get("affiliation") == (
            "Visayas State University, Department of Computer Science and Technology"
        )
        assert isinstance(parsed.get("keywords"), list) and len(parsed["keywords"]) >= 4
    else:
        assert 'family-names: "Mabansag"' in raw
        assert 'given-names: "Vj Formaran"' in raw
        assert 'alias: "M1Vj"' in raw
        assert 'orcid: "https://orcid.org/0009-0003-3716-3129"' in raw
        assert 'affiliation: "Visayas State University, Department of Computer Science and Technology"' in raw

    # Privacy checks: zero emails, zero hardcoded local paths.
    assert not re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", raw)
    assert not re.search(r"/" + r"Users/", raw)
    assert not re.search(r"/" + r"home/", raw)


def test_license_is_apache_2_0() -> None:
    license_path = REPO_ROOT / "LICENSE"
    assert license_path.is_file(), "LICENSE must exist"

    text = license_path.read_text(encoding="utf-8")
    assert "Apache License" in text
    assert "Version 2.0" in text
    assert "http://www.apache.org/licenses/" in text
    assert "END OF TERMS AND CONDITIONS" in text
    assert "determining the appropriateness of using or" in text
    assert "shall any Contributor be" in text
    assert "indemnify, defend, and hold each Contributor" in text
    # Guard against garbled text regressions.
    assert "patent, copyright, trademark" not in text
    assert "solving your own appropriateness" not in text
    assert "assume any assumptions" not in text
    assert "and/or harness each" not in text


def test_ci_workflow_valid_and_invokes_pytest_and_verify_manifests() -> None:
    ci_path = REPO_ROOT / ".github" / "workflows" / "ci.yml"
    assert ci_path.is_file(), ".github/workflows/ci.yml must exist"

    raw = ci_path.read_text(encoding="utf-8")
    parsed = _parse_yaml_or_fallback(ci_path)

    assert "pytest" in raw
    assert "experiments/phase2/verify_manifests.py" in raw
    assert "--require-manifests" in raw
    assert "experiments/phase2/verify_paper_numbers.py" in raw
    assert "matplotlib" in raw
    assert "pip install -e . --no-deps" in raw
    assert "https://orcid.org/0009-0003-3716-3129" in raw
    assert "Visayas State University, Department of Computer Science and Technology" in raw
    for required_root in (
        "README.md",
        "journal.md",
        "PREREGISTRATION.md",
        "REPRODUCE.md",
        "docs",
        "experiments",
        "p03",
        "build_portfolio.py",
    ):
        assert required_root in raw

    if yaml is not None:
        # PyYAML parses unquoted YAML 1.1 `on:` key as boolean True.
        triggers = parsed.get("on", parsed.get(True))
        assert triggers is not None
        assert "push" in triggers
        assert "pull_request" in triggers

        jobs = parsed.get("jobs", {})
        assert isinstance(jobs, dict) and len(jobs) >= 1
        all_runs = []
        python_versions = set()
        for job in jobs.values():
            matrix = job.get("strategy", {}).get("matrix", {})
            for ver in matrix.get("python-version", []):
                python_versions.add(str(ver))
            for step in job.get("steps", []):
                run_cmd = step.get("run")
                if isinstance(run_cmd, str):
                    all_runs.append(run_cmd)
        assert {"3.11", "3.12"}.issubset(python_versions)
        joined_runs = "\n".join(all_runs)
        assert "pytest tests bench/tests experiments/p01/test_p01_logic.py -q" in joined_runs
        assert (
            "experiments/phase2/verify_manifests.py --results-dir results/phase2 --require-manifests --require-gpu-provenance"
            in joined_runs
        )
        assert "experiments/phase2/verify_paper_numbers.py" in joined_runs


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _run_verifier(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(VERIFY_MANIFESTS_SCRIPT), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def test_verify_manifests_passes_on_valid_synthetic_manifests(tmp_path: Path) -> None:
    # Stage A: dict entry format {"sha256": ..., "bytes": ...} matching candid_phase2_manifest_v1
    stage_a = tmp_path / "stage_a"
    stage_a.mkdir(parents=True)
    payload_a = b'{"metric": 0.95}\n'
    (stage_a / "metrics.json").write_bytes(payload_a)
    (stage_a / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "candid_phase2_manifest_v1",
                "stage": "synthetic_a",
                "files": {
                    "metrics.json": {
                        "sha256": _sha256_bytes(payload_a),
                        "bytes": len(payload_a),
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    # Stage B: plain string entry format {relpath: sha256}
    stage_b = tmp_path / "stage_b" / "nested"
    stage_b.mkdir(parents=True)
    payload_b = b"hello candid phase2\n"
    (stage_b / "summary.txt").write_bytes(payload_b)
    (tmp_path / "stage_b" / "manifest.json").write_text(
        json.dumps(
            {
                "stage": "synthetic_b",
                "files": {
                    "nested/summary.txt": _sha256_bytes(payload_b),
                },
            }
        ),
        encoding="utf-8",
    )

    proc = _run_verifier("--results-dir", str(tmp_path))
    assert proc.returncode == 0, f"Expected exit 0, stderr={proc.stderr!r}, stdout={proc.stdout!r}"

    receipt = json.loads(proc.stdout)
    assert receipt["status"] == "ok"
    assert receipt["manifests_discovered"] == 2
    assert receipt["manifests_verified"] == 2
    assert receipt["files_verified"] == 2
    assert receipt["unique_files_verified"] == 2
    assert receipt["mismatches_count"] == 0
    assert receipt["missing_files_count"] == 0
    assert receipt["manifest_errors_count"] == 0


def test_verify_manifests_fails_nonzero_on_tampered_sha256(tmp_path: Path) -> None:
    artifact = tmp_path / "artifact.json"
    original = b'{"score": 1.0}\n'
    artifact.write_bytes(original)
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "candid_phase2_manifest_v1",
                "stage": "synthetic_tamper",
                "files": {
                    "artifact.json": {
                        "sha256": _sha256_bytes(original),
                        "bytes": len(original),
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    # Tamper with artifact bytes after manifest creation.
    artifact.write_bytes(b'{"score": 0.0}\n')

    proc = _run_verifier("--results-dir", str(tmp_path))
    assert proc.returncode != 0, f"Expected non-zero exit on tampered SHA-256, got {proc.stdout!r}"

    receipt = json.loads(proc.stdout)
    assert receipt["status"] == "failed"
    assert receipt["mismatches_count"] == 1
    assert receipt["missing_files_count"] == 0
    assert receipt["mismatches"][0]["file"] == "artifact.json"
    assert receipt["mismatches"][0]["reason"] == "sha256_mismatch"


def test_verify_manifests_fails_nonzero_on_missing_file(tmp_path: Path) -> None:
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "candid_phase2_manifest_v1",
                "stage": "synthetic_missing",
                "files": {
                    "deleted.json": {
                        "sha256": "0" * 64,
                        "bytes": 10,
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    proc = _run_verifier("--results-dir", str(tmp_path))
    assert proc.returncode != 0

    receipt = json.loads(proc.stdout)
    assert receipt["status"] == "failed"
    assert receipt["missing_files_count"] == 1
    assert receipt["missing_files"][0]["file"] == "deleted.json"


def test_verify_manifests_skips_cleanly_on_empty_and_missing_dirs(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    missing_dir = tmp_path / "does_not_exist"

    for target in (empty_dir, missing_dir):
        proc = _run_verifier("--results-dir", str(target))
        assert proc.returncode == 0
        receipt = json.loads(proc.stdout)
        assert receipt["status"] == "skipped_no_manifests"
        assert receipt["manifests_discovered"] == 0
        assert receipt["mismatches_count"] == 0
        assert receipt["missing_files_count"] == 0

    strict_proc = _run_verifier("--results-dir", str(empty_dir), "--require-manifests")
    assert strict_proc.returncode != 0
    strict_receipt = json.loads(strict_proc.stdout)
    assert strict_receipt["status"] == "failed"


def test_verify_manifests_rejects_path_traversal(tmp_path: Path) -> None:
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"secret\n")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "manifest.json").write_text(
        json.dumps(
            {
                "stage": "traversal",
                "files": {
                    "../outside.txt": _sha256_bytes(b"secret\n"),
                },
            }
        ),
        encoding="utf-8",
    )

    proc = _run_verifier("--results-dir", str(sub))
    assert proc.returncode != 0
    receipt = json.loads(proc.stdout)
    assert receipt["status"] == "failed"
    assert receipt["mismatches_count"] == 1
    assert receipt["mismatches"][0]["reason"] == "path_traversal_rejected"


def test_verify_manifests_require_gpu_provenance_rejects_cpu_on_gpu_stage(tmp_path: Path) -> None:
    # GPU stage (stage1) with bogus CPU hardware must fail under --require-gpu-provenance
    s1 = tmp_path / "stage1"
    s1.mkdir()
    payload = b'{"ok": true}\n'
    (s1 / "out.json").write_bytes(payload)
    (s1 / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "candid_phase2_manifest_v1",
                "stage": "stage1_bakeoff",
                "hardware": {"cuda_available": False, "gpu_name": "cpu"},
                "files": {"out.json": {"sha256": _sha256_bytes(payload), "bytes": len(payload)}},
            }
        ),
        encoding="utf-8",
    )
    # CPU aggregation stage (stage3) is exempt from GPU requirement
    s3 = tmp_path / "stage3"
    s3.mkdir()
    (s3 / "cal.json").write_bytes(payload)
    (s3 / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "candid_phase2_manifest_v1",
                "stage": "stage3_calibration",
                "hardware": {"cuda_available": False, "gpu_name": "cpu"},
                "files": {"cal.json": {"sha256": _sha256_bytes(payload), "bytes": len(payload)}},
            }
        ),
        encoding="utf-8",
    )

    bad = _run_verifier("--results-dir", str(tmp_path), "--require-manifests", "--require-gpu-provenance")
    assert bad.returncode != 0
    bad_rec = json.loads(bad.stdout)
    assert bad_rec["status"] == "failed"
    assert any("gpu_provenance_overwritten_with_cpu" in str(e.get("reason", "")) for e in bad_rec["manifest_errors"])

    # Restore valid GPU metadata on stage1 -> passes cleanly
    (s1 / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "candid_phase2_manifest_v1",
                "stage": "stage1_bakeoff",
                "wall_seconds": 42.0,
                "hardware": {"cuda_available": True, "gpu_name": "Tesla T4"},
                "files": {"out.json": {"sha256": _sha256_bytes(payload), "bytes": len(payload)}},
            }
        ),
        encoding="utf-8",
    )
    ok = _run_verifier("--results-dir", str(tmp_path), "--require-manifests", "--require-gpu-provenance")
    assert ok.returncode == 0
    ok_rec = json.loads(ok.stdout)
    assert ok_rec["status"] == "ok"
    assert ok_rec["manifest_errors_count"] == 0


@pytest.mark.parametrize(
    ('hardware', 'wall_seconds', 'reason'),
    [
        ({'cuda_available': 'false', 'gpu_name': 'Synthetic GPU'}, 1.0, 'invalid_gpu_provenance'),
        ({'cuda_available': 1, 'gpu_name': 'Synthetic GPU'}, 1.0, 'invalid_gpu_provenance'),
        ({'cuda_available': True, 'gpu_name': 123}, 1.0, 'invalid_gpu_provenance'),
        ({'cuda_available': True, 'gpu_name': '   '}, 1.0, 'invalid_gpu_provenance'),
        ({'cuda_available': True, 'gpu_name': ' CPU '}, 1.0, 'gpu_provenance_overwritten_with_cpu'),
        ({'cuda_available': True, 'gpu_name': ' Unknown '}, 1.0, 'invalid_gpu_provenance'),
        ({'cuda_available': True, 'gpu_name': 'NONE'}, 1.0, 'invalid_gpu_provenance'),
        ({'cuda_available': True, 'gpu_name': 'Synthetic GPU'}, True, 'invalid_gpu_provenance'),
        ({'cuda_available': True, 'gpu_name': 'Synthetic GPU'}, '42', 'invalid_gpu_provenance'),
        ({'cuda_available': True, 'gpu_name': 'Synthetic GPU'}, 'nan', 'invalid_gpu_provenance'),
        ({'cuda_available': True, 'gpu_name': 'Synthetic GPU'}, 'not-a-number', 'invalid_gpu_provenance'),
        ({'cuda_available': True, 'gpu_name': 'Synthetic GPU'}, float('nan'), 'invalid_gpu_provenance'),
        ({'cuda_available': True, 'gpu_name': 'Synthetic GPU'}, float('inf'), 'invalid_gpu_provenance'),
        ({'cuda_available': True, 'gpu_name': 'Synthetic GPU'}, 0, 'invalid_gpu_provenance'),
        ({'cuda_available': True, 'gpu_name': 'Synthetic GPU'}, -1.0, 'invalid_gpu_provenance'),
        ({'cuda_available': True, 'gpu_name': 'Synthetic GPU'}, None, 'invalid_gpu_provenance'),
    ],
)
def test_verify_manifests_gpu_provenance_rejects_malformed_types(
    tmp_path: Path, hardware: Dict[str, Any], wall_seconds: Any, reason: str
) -> None:
    # Synthetic data only; never read or modify archived experiment results.
    stage = tmp_path / 'stage1'
    stage.mkdir()
    data = b'synthetic verifier fixture\n'
    (stage / 'fixture.txt').write_bytes(data)
    manifest = stage / 'manifest.json'
    raw = json.dumps({
        'schema_version': 'candid_phase2_manifest_v1', 'stage': 'stage1_bakeoff',
        'hardware': hardware, 'wall_seconds': wall_seconds,
        'files': {'fixture.txt': {'sha256': _sha256_bytes(data), 'bytes': len(data)}},
    }).encode()
    manifest.write_bytes(raw)
    proc = _run_verifier('--results-dir', str(tmp_path), '--require-manifests', '--require-gpu-provenance')
    # Malformed input must produce the usual machine-readable failure, not a crash.
    receipt = json.loads(proc.stdout)
    assert proc.returncode == 1, receipt
    assert receipt['status'] == 'failed'
    assert receipt['manifest_errors_count'] == 1
    assert receipt['manifest_errors'][0]['reason'] == reason
    assert manifest.read_bytes() == raw
    assert (stage / 'fixture.txt').read_bytes() == data


@pytest.mark.parametrize('wall_seconds', [1, 42.0, 10**400])
def test_verify_manifests_gpu_provenance_accepts_positive_json_numbers(
    tmp_path: Path, wall_seconds: Any
) -> None:
    stage = tmp_path / 'stage1'
    stage.mkdir()
    data = b'synthetic fixture\n'
    (stage / 'fixture.txt').write_bytes(data)
    (stage / 'manifest.json').write_text(json.dumps({
        'stage': 'stage1_bakeoff', 'hardware': {'cuda_available': True, 'gpu_name': ' Synthetic GPU '},
        'wall_seconds': wall_seconds, 'files': {'fixture.txt': _sha256_bytes(data)},
    }), encoding='utf-8')
    proc = _run_verifier('--results-dir', str(tmp_path), '--require-manifests', '--require-gpu-provenance')
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)['status'] == 'ok'
