"""P03 fetch: full family splits via the proxy-bypass `nx` route (owned by this lane).

Usage (repo root): python3 experiments/p03/fetch_full.py

Paginates datasets-server /rows for each of the six bench families and saves
one raw JSON per family under results/p03/raw_full/<name>.json, plus a
manifest with dataset revisions (HF API sha), row counts, HTTP statuses and
wall time. Retries transient failures. No model weights, no repos cloned.

Endpoints and revisions mirror bench/SOURCES.md; revisions are re-read live
from https://huggingface.co/api/datasets/<id> and recorded (a mismatch vs
SOURCES.md is reported, not hidden).
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

NX = "/var/folders/46/0ws3y4716x75ky8sfg0p3jb00000gn/T/opencode/jevlab/nx"
OUT = Path("results/p03/raw_full")
PAGE = 100

FAMILIES = {
    "sst2": {
        "dataset": "stanfordnlp/sst2", "config": "default", "split": "validation",
        "expect_total": 872,
    },
    "arc": {
        "dataset": "allenai/ai2_arc", "config": "ARC-Challenge", "split": "test",
        "expect_total": 1172,
    },
    "hellaswag": {
        "dataset": "Rowan/hellaswag", "config": "default", "split": "validation",
        "expect_total": 10042,
    },
    "gsm8k": {
        "dataset": "openai/gsm8k", "config": "socratic", "split": "test",
        "expect_total": 1319,
    },
    "cruxeval": {
        "dataset": "cruxeval-org/cruxeval", "config": "default", "split": "test",
        "expect_total": 800,
    },
    "humaneval": {
        "dataset": "openai/openai_humaneval", "config": "openai_humaneval",
        "split": "test", "expect_total": 164,
    },
}

# Pinned revisions from bench/SOURCES.md (verified 2026-10-05 there).
PINNED_SHA = {
    "sst2": "8d51e7e4887a4caaa95b3fbebbf53c0490b58bbb",
    "arc": "210d026faf9955652af8916fad021475a3f00453",
    "hellaswag": "218ec52e09a7e7462a5400043bb9a69a41d06b76",
    "gsm8k": "740312add88f781978c0658806c59bc2815b9866",
    "cruxeval": "b96af0450242eb4da433032b90998f25588a5d0f",
    "humaneval": "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544",
}


def nx_curl(url: str, max_time: int = 60, tries: int = 8) -> str:
    last = ""
    for attempt in range(tries):
        p = subprocess.run(
            [NX, "curl", "-s", "--max-time", str(max_time), url],
            capture_output=True, text=True, timeout=max_time + 30,
        )
        last = p.stdout
        try:
            obj = json.loads(last)
            if isinstance(obj, dict) and "rows" in obj:
                return last
        except (json.JSONDecodeError, ValueError):
            pass
        # Gentle pacing: rate limits hit on 2026-10-05 after ~35 rapid
        # pages, so back off hard on HTML/error responses.
        time.sleep(min(300, 10 * (attempt + 1)))
    raise RuntimeError(f"datasets-server fetch failed after {tries} tries: {url[:120]}... last={last[:200]!r}")


def hf_sha(dataset: str) -> dict:
    p = subprocess.run(
        [NX, "curl", "-s", "--max-time", "30",
         f"https://huggingface.co/api/datasets/{dataset}"],
        capture_output=True, text=True, timeout=60,
    )
    try:
        obj = json.loads(p.stdout)
        return {"sha": obj.get("sha"), "http": 200}
    except (json.JSONDecodeError, ValueError, AttributeError):
        return {"sha": None, "http": "unparsed", "body_head": p.stdout[:200]}


def fetch_family(name: str, spec: dict) -> dict:
    from urllib.parse import quote

    ds = quote(spec["dataset"], safe="")
    base = ("https://datasets-server.huggingface.co/rows?dataset="
            f"{ds}&config={spec['config']}&split={spec['split']}")
    # First page carries the total.
    first = json.loads(nx_curl(f"{base}&offset=0&length={PAGE}"))
    total = first.get("num_rows_total") or len(first["rows"])
    rows = list(first["rows"])
    offset = len(rows)
    pages = 1
    while offset < total:
        length = min(PAGE, total - offset)
        page = json.loads(nx_curl(f"{base}&offset={offset}&length={length}"))
        rows.extend(page["rows"])
        offset += len(page["rows"])
        pages += 1
        time.sleep(4)  # pacing: avoid the datasets-server rate limit
    return {"rows": rows, "num_rows_total": total, "pages": pages}


def main() -> int:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {"families": {}, "wall_seconds": None}
    for name, spec in FAMILIES.items():
        dest = OUT / f"{name}.json"
        if dest.exists():
            try:
                have = len(json.loads(dest.read_text())["rows"])
            except (json.JSONDecodeError, KeyError, ValueError):
                have = -1
            if have == spec["expect_total"]:
                print(f"{name}: already complete (n={have}), skipping", flush=True)
                manifest["families"][name] = {"skipped": True, "n_rows": have}
                continue
            print(f"{name}: incomplete (have={have}), refetching", flush=True)
        rev = hf_sha(spec["dataset"])
        payload = fetch_family(name, spec)
        (OUT / f"{name}.json").write_text(json.dumps(payload))
        n = len(payload["rows"])
        ok_count = "OK" if n == spec["expect_total"] else f"MISMATCH-want-{spec['expect_total']}"
        sha_note = "match" if rev.get("sha") == PINNED_SHA[name] else f"DIFFERS-pinned-{PINNED_SHA[name]}"
        manifest["families"][name] = {
            "dataset": spec["dataset"], "config": spec["config"],
            "split": spec["split"], "n_rows": n,
            "num_rows_total_server": payload["num_rows_total"],
            "pages": payload["pages"], "count_check": ok_count,
            "live_sha": rev.get("sha"), "sha_check": sha_note,
            "http": "200-via-nx",
        }
        print(f"{name}: n={n} pages={payload['pages']} count={ok_count} sha={sha_note}", flush=True)
    manifest["wall_seconds"] = time.time() - t0
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"done wall={manifest['wall_seconds']:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
