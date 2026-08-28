#!/usr/bin/env python3
"""Reproducible CIFAR-10 experiment runner for Axiom matrix jobs."""

from __future__ import annotations

import argparse
import json
import os
import random
import tempfile
import time
from pathlib import Path
from typing import Any


VARIANTS = {"erm": 0.0, "mixup-alpha-1": 1.0}
METRICS = ("test_accuracy", "test_loss", "wall_time_seconds", "peak_vram_bytes")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--preflight", "--dry-run", action="store_true")
    return parser.parse_args()


def merge_result(path: Path, row: dict[str, Any], artifact: dict[str, Any], environment: dict[str, Any]) -> None:
    """Atomically merge this matrix cell into a result.json-v1 document."""
    current: dict[str, Any] = {}
    if path.exists():
        try:
            loaded = json.loads(path.read_text())
            if loaded.get("transport") == "result.json-v1":
                current = loaded
        except (OSError, json.JSONDecodeError):
            pass
    results = list(current.get("results") or [])
    key = (row["variant"], row["seed"])
    results = [item for item in results if (item.get("variant"), item.get("seed")) != key]
    results.append(row)
    artifacts = list(current.get("artifacts") or [])
    if artifact not in artifacts:
        artifacts.append(artifact)
    document = {
        "transport": "result.json-v1",
        "results": results,
        "artifacts": artifacts,
        "environment": current.get("environment") or environment,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(document, stream, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def run(args: argparse.Namespace) -> tuple[dict[str, float], Path, dict[str, Any]]:
    import numpy as np
    import torch
    import torch.nn as nn

    import models

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.ResNet18().to(device)
    started = time.monotonic()

    if args.preflight:
        model.eval()
        with torch.no_grad():
            output = model(torch.zeros(2, 3, 32, 32, device=device))
        if output.shape != (2, 10):
            raise RuntimeError(f"unexpected ResNet18 output shape: {tuple(output.shape)}")
        accuracy, loss = 0.0, 0.0
    else:
        import torchvision.datasets as datasets
        import torchvision.transforms as transforms

        dataset_dir = Path(os.environ["AXIOM_DATASET_DIR"])
        data_root = dataset_dir / "cifar-10"
        normalize = transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        train_set = datasets.CIFAR10(data_root, train=True, download=False, transform=transforms.Compose([
            transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(), transforms.ToTensor(), normalize
        ]))
        test_set = datasets.CIFAR10(data_root, train=False, download=False, transform=transforms.Compose([
            transforms.ToTensor(), normalize
        ]))
        generator = torch.Generator().manual_seed(args.seed)
        train_loader = torch.utils.data.DataLoader(train_set, args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=True, generator=generator)
        test_loader = torch.utils.data.DataLoader(test_set, 256, shuffle=False, num_workers=args.workers, pin_memory=True)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=1e-4)
        alpha = VARIANTS[args.variant]
        for epoch in range(args.epochs):
            model.train()
            for inputs, targets in train_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                if alpha > 0:
                    lam = float(np.random.beta(alpha, alpha))
                    permutation = torch.randperm(inputs.size(0), device=device)
                    mixed = lam * inputs + (1.0 - lam) * inputs[permutation]
                    logits = model(mixed)
                    batch_loss = lam * criterion(logits, targets) + (1.0 - lam) * criterion(logits, targets[permutation])
                else:
                    batch_loss = criterion(model(inputs), targets)
                optimizer.zero_grad(set_to_none=True)
                batch_loss.backward()
                optimizer.step()
            if epoch in (99, 149):
                for group in optimizer.param_groups:
                    group["lr"] *= 0.1
        model.eval()
        total_loss = total_correct = total = 0
        with torch.no_grad():
            for inputs, targets in test_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                logits = model(inputs)
                total_loss += float(criterion(logits, targets)) * targets.size(0)
                total_correct += int((logits.argmax(1) == targets).sum())
                total += targets.size(0)
        accuracy, loss = total_correct / total, total_loss / total

    checkpoint_dir = Path("checkpoints")
    checkpoint_dir.mkdir(exist_ok=True)
    checkpoint_path = checkpoint_dir / f"{args.variant}-seed-{args.seed}.pt"
    torch.save({"variant": args.variant, "seed": args.seed, "model": model.state_dict()}, checkpoint_path)
    metrics = {
        "test_accuracy": float(accuracy),
        "test_loss": float(loss),
        "wall_time_seconds": float(time.monotonic() - started),
        "peak_vram_bytes": int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0,
    }
    environment = {
        "python": os.sys.version.split()[0],
        "torch": torch.__version__,
        "cuda": torch.version.cuda or "none",
        "device": str(device),
    }
    return metrics, checkpoint_path, environment


def main() -> None:
    args = parse_args()
    metrics, checkpoint, environment = run(args)
    row = {"variant": args.variant, "seed": args.seed, **metrics}
    result_path = Path(os.environ["AXIOM_RESULT_PATH"])
    merge_result(result_path, row, {"type": "checkpoint", "path": str(checkpoint)}, environment)
    print("AXIOM_METRICS: " + json.dumps({"variant": args.variant, **metrics}, sort_keys=True))


if __name__ == "__main__":
    main()
