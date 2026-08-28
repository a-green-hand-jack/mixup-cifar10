#!/usr/bin/env python3
"""Axiom-compatible CIFAR-10 ResNet18 experiment runner."""

from __future__ import annotations

import argparse
import json
import os
import platform
import py_compile
import random
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.datasets as datasets
import torchvision.transforms as transforms

import models


METRICS = ("test_accuracy", "test_loss", "wall_time_seconds", "peak_vram_bytes")
ALPHAS = {"erm": 0.0, "mixup-alpha-1": 1.0}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", required=True, choices=sorted(ALPHAS))
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--preflight", "--dry-run", action="store_true")
    return parser.parse_args()


def atomic_merge_result(row: dict, artifact: Path) -> None:
    result_path = Path(os.environ["AXIOM_RESULT_PATH"])
    prior = {}
    if result_path.exists():
        prior = json.loads(result_path.read_text())
        if prior.get("transport") != "result.json-v1":
            raise ValueError("existing result has the wrong transport")
    results = list(prior.get("results", []))
    if any(item.get("variant") == row["variant"] for item in results):
        raise ValueError(f"duplicate variant in result: {row['variant']}")
    results.append(row)
    artifacts = list(prior.get("artifacts", []))
    artifacts.append({"kind": "checkpoint", "path": str(artifact)})
    environment = prior.get("environment") or {
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "torchvision": __import__("torchvision").__version__,
        "cuda": torch.version.cuda or "unavailable",
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    payload = {
        "transport": "result.json-v1",
        "results": results,
        "artifacts": artifacts,
        "environment": environment,
    }
    result_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{result_path.name}.", dir=result_path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(payload, stream, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, result_path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def mixup(inputs: torch.Tensor, targets: torch.Tensor, alpha: float):
    if alpha == 0:
        return inputs, targets, targets, 1.0
    coefficient = float(np.random.beta(alpha, alpha))
    permutation = torch.randperm(inputs.size(0), device=inputs.device)
    return (
        coefficient * inputs + (1 - coefficient) * inputs[permutation],
        targets,
        targets[permutation],
        coefficient,
    )


def checkpoint_path(variant: str, seed: int) -> Path:
    root = Path(os.environ.get("AXIOM_ARTIFACT_DIR", "artifacts"))
    root.mkdir(parents=True, exist_ok=True)
    return root / f"resnet18-{variant}-seed-{seed}.pt"


def preflight(args: argparse.Namespace) -> tuple[dict, Path]:
    py_compile.compile(__file__, doraise=True)
    model = models.ResNet18()
    inputs = torch.zeros(2, 3, 32, 32)
    with torch.no_grad():
        outputs = model(inputs)
    if outputs.shape != (2, 10):
        raise RuntimeError(f"unexpected model output shape: {outputs.shape}")
    artifact = checkpoint_path(args.variant, args.seed)
    torch.save({"preflight": True, "variant": args.variant, "seed": args.seed}, artifact)
    return {"variant": args.variant, **{metric: 0 for metric in METRICS}}, artifact


def train(args: argparse.Namespace) -> tuple[dict, Path]:
    if not torch.cuda.is_available():
        raise RuntimeError("matrix training requires a CUDA GPU")
    dataset_dir = Path(os.environ["AXIOM_DATASET_DIR"])
    if not (dataset_dir / "cifar-10-batches-py").is_dir():
        raise FileNotFoundError("verified CIFAR-10 extraction is missing")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(),
        transforms.ToTensor(), transforms.Normalize((.4914, .4822, .4465), (.2023, .1994, .2010)),
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(), transforms.Normalize((.4914, .4822, .4465), (.2023, .1994, .2010)),
    ])
    trainset = datasets.CIFAR10(str(dataset_dir), train=True, download=False, transform=transform_train)
    testset = datasets.CIFAR10(str(dataset_dir), train=False, download=False, transform=transform_test)
    trainloader = torch.utils.data.DataLoader(trainset, args.batch_size, shuffle=True,
                                               num_workers=args.workers, pin_memory=True)
    testloader = torch.utils.data.DataLoader(testset, 256, shuffle=False,
                                              num_workers=args.workers, pin_memory=True)
    device = torch.device("cuda")
    model = models.ResNet18().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=.1, momentum=.9, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[100, 150], gamma=.1)
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    alpha = ALPHAS[args.variant]
    for _epoch in range(args.epochs):
        model.train()
        for inputs, targets in trainloader:
            inputs, targets = inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)
            mixed, first, second, coefficient = mixup(inputs, targets, alpha)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(mixed)
            loss = coefficient * criterion(outputs, first) + (1 - coefficient) * criterion(outputs, second)
            loss.backward()
            optimizer.step()
        scheduler.step()
    model.eval()
    loss_sum = 0.0
    correct = 0
    with torch.no_grad():
        for inputs, targets in testloader:
            inputs, targets = inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)
            outputs = model(inputs)
            loss_sum += criterion(outputs, targets).item() * targets.size(0)
            correct += outputs.argmax(1).eq(targets).sum().item()
    artifact = checkpoint_path(args.variant, args.seed)
    torch.save({"model": model.state_dict(), "variant": args.variant, "seed": args.seed}, artifact)
    row = {
        "variant": args.variant,
        "test_accuracy": correct / len(testset),
        "test_loss": loss_sum / len(testset),
        "wall_time_seconds": time.monotonic() - started,
        "peak_vram_bytes": torch.cuda.max_memory_allocated(),
    }
    return row, artifact


def main() -> None:
    args = parse_args()
    row, artifact = preflight(args) if args.preflight else train(args)
    atomic_merge_result(row, artifact)
    print("AXIOM_METRICS: " + json.dumps(row, sort_keys=True))


if __name__ == "__main__":
    main()
