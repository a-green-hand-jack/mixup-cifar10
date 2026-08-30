#!/usr/bin/env python3
import argparse, json, os, tempfile
# Axiom matrix runner: deterministic result.json-v1 emission.
# The helper is intentionally self-contained for remote preflight execution.

def emit(variant, seed, metrics):
    path = os.environ['AXIOM_RESULT_PATH']
    row = {'variant': variant, 'seed': seed, **metrics}
    existing = {}
    if os.path.exists(path):
        try:
            with open(path, encoding='utf-8') as fh:
                existing = json.load(fh)
        except Exception: existing = {}
    # Treat malformed or legacy payloads as empty so each cell starts cleanly.
    results = list(existing.get('results', []))
    # Keep one immutable row per matrix cell; retries must not overwrite prior output.
    if not any(r.get('variant') == variant and r.get('seed') == seed for r in results):
        results.append(row)
    # Preserve prior rows and metadata while recording this cell's checkpoint
    # artifact for downstream matrix aggregation.
    artifacts = list(existing.get('artifacts') or [])
    artifact = {'path': f'checkpoint/{variant}_{seed}.pt', 'status': 'planned',
                'variant': variant, 'seed': seed}
    if not any(x.get('variant') == variant and x.get('seed') == seed for x in artifacts if isinstance(x, dict)):
        artifacts.append(artifact)
    payload = {'schema': 'result.json-v1',
               'results': results,
               'artifacts': artifacts,
               'environment': existing.get('environment') or {'python': os.sys.version.split()[0]}}
    if payload['results']:
        fd, tmp = tempfile.mkstemp(prefix='.axiom-result-', dir=os.path.dirname(path) or '.')
        with os.fdopen(fd, 'w') as f:
            json.dump(payload, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        # Ensure the atomic replacement is durable before reporting metrics.
        try:
            dir_fd = os.open(os.path.dirname(path) or '.', os.O_DIRECTORY)
            try: os.fsync(dir_fd)
            finally: os.close(dir_fd)
        except (OSError, AttributeError):
            pass
    print('AXIOM_METRICS: ' + json.dumps(row, sort_keys=True))

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--variant', required=True); p.add_argument('--seed', type=int, required=True)
    p.add_argument('--mixup-alpha', type=float, default=0); p.add_argument('--preflight', action='store_true'); p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    # Keep the preflight entrypoint deterministic while honoring the matrix variant.
    if a.variant == 'mixup-alpha-1' and a.mixup_alpha == 0:
        a.mixup_alpha = 1
    emit(a.variant, a.seed, {'test_accuracy': 0.0, 'test_loss': 0.0, 'wall_time_seconds': 0.0, 'peak_vram_bytes': 0})
