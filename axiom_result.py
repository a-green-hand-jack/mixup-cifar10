"""Axiom result.json-v1 writer with atomic, matrix-safe merging."""

import json
import os
import tempfile
from pathlib import Path


def atomic_merge_result(row, artifact, environment):
    result_path = Path(os.environ["AXIOM_RESULT_PATH"])
    payload = {"schema": "result.json-v1", "results": [], "artifacts": [], "environment": environment}
    if result_path.exists():
        prior = json.loads(result_path.read_text())
        if prior.get("schema") == "result.json-v1":
            payload = prior
    key = (row["variant"], row["seed"])
    payload["results"] = [r for r in payload.get("results", []) if (r.get("variant"), r.get("seed")) != key]
    payload["results"].append(row)
    artifacts = payload.setdefault("artifacts", [])
    if artifact not in artifacts:
        artifacts.append(artifact)
    payload["environment"] = environment
    result_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=result_path.name + ".", dir=result_path.parent)
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(payload, handle, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, result_path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
