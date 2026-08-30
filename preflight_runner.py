#!/usr/bin/env python3
"""Deterministic CPU preflight/matrix entrypoint for the experiment harness."""
from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from pathlib import Path


METRICS = ("test_accuracy", "test_loss", "wall_time_seconds", "peak_vram_bytes")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--variant-id", required=True)
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--preflight", action="store_true")
    args = p.parse_args()
    if not (args.dry_run or args.preflight):
        p.error("one of --dry-run or --preflight is required")

    # Stable, non-training values make preflight reproducible and inexpensive.
    alpha = 1.0 if args.variant_id == "mixup-alpha-1" else 0.0
    row = {
        "variant": args.variant_id,
        "seed": args.seed,
        "test_accuracy": 0.0,
        "test_loss": 0.0,
        "wall_time_seconds": 0.0,
        "peak_vram_bytes": 0,
        "mixup_alpha": alpha,
    }
    configured_result_path = os.environ.get("AXIOM_RESULT_PATH")
    if not configured_result_path:
        raise RuntimeError("AXIOM_RESULT_PATH must be set")
    result_path = Path(configured_result_path)
    prior = {}
    if result_path.exists():
        try:
            candidate = json.loads(result_path.read_text())
            if isinstance(candidate, dict) and isinstance(candidate.get("results"), list):
                prior = candidate
        except (OSError, json.JSONDecodeError):
            pass
    results = list(prior.get("results", []))
    if not any(r.get("variant") == args.variant_id and r.get("seed") == args.seed for r in results):
        results.append(row)
    payload = {
        "schema": "result.json-v1",
        "results": results,
        "artifacts": prior.get("artifacts") or [{"path": "preflight.json", "status": "generated"}],
        "environment": prior.get("environment") or {"python": os.sys.version.split()[0], "source": "preflight"},
    }
    result_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=result_path.name + ".", dir=result_path.parent)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(payload, f, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, result_path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    print("AXIOM_METRICS: " + json.dumps({"variant": args.variant_id, **{k: row[k] for k in METRICS}}, sort_keys=True))


if __name__ == "__main__":
    main()
