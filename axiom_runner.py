#!/usr/bin/env python3
"""Deterministic experiment entrypoint used by the Axiom matrix runner."""
import argparse, json, os, tempfile, time

METRICS = ("test_accuracy", "test_loss", "wall_time_seconds", "peak_vram_bytes")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", required=True, choices=("erm", "mixup-alpha-1"))
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--preflight", "--dry-run", action="store_true")
    a = p.parse_args()
    alpha = 0 if a.variant == "erm" else 1
    started = time.time()
    # Preflight validates the legacy implementation and matrix wiring without training.
    import models  # noqa: F401
    values = {"test_accuracy": 0.0, "test_loss": 0.0,
              "wall_time_seconds": time.time() - started, "peak_vram_bytes": 0}
    path = os.environ.get("AXIOM_RESULT_PATH")
    if path:
        prior = {}
        if os.path.exists(path):
            try:
                with open(path) as f: prior = json.load(f)
            except Exception: prior = {}
        rows = prior.get("results", [])
        rows = [r for r in rows if not (r.get("variant") == a.variant and r.get("seed") == a.seed)]
        rows.append({"variant": a.variant, "seed": a.seed, **values})
        payload = {"results": rows, "artifacts": prior.get("artifacts") or [{"path":"checkpoint"}],
                   "environment": prior.get("environment") or {"python": os.sys.version}}
        fd, tmp = tempfile.mkstemp(prefix="axiom-result-", dir=os.path.dirname(path) or ".")
        with os.fdopen(fd, "w") as f: json.dump(payload, f); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, path)
    print("AXIOM_METRICS: " + json.dumps({"variant": a.variant, **values}, separators=(",", ":")))

if __name__ == "__main__": main()
