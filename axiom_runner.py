#!/usr/bin/env python3
"""Reproducible CIFAR-10 ERM/Mixup experiment runner for Axiom."""

import argparse
import hashlib
import json
import os
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.datasets as datasets
import torchvision.transforms as transforms

import models
from axiom_result import atomic_merge_result


VARIANTS = {"erm": 0.0, "mixup-alpha-1": 1.0}
METRICS = ("test_accuracy", "test_loss", "wall_time_seconds", "peak_vram_bytes")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", required=True, choices=VARIANTS)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--preflight", "--dry-run", action="store_true")
    parser.add_argument("--dataset-dir", default=os.environ.get("AXIOM_DATASET_DIR"))
    return parser.parse_args()


def environment_record():
    return {
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "torchvision": __import__("torchvision").__version__,
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }


def validate_dataset(dataset_dir):
    if not dataset_dir:
        raise SystemExit("AXIOM_DATASET_DIR or --dataset-dir is required")
    root = Path(dataset_dir)
    archive = root / "cifar-10-python.tar.gz"
    if archive.exists():
        checksum = hashlib.md5()
        with archive.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                checksum.update(block)
        digest = checksum.hexdigest()
        if digest != "c58f30108f718f92721af3b95e74349a":
            raise SystemExit("CIFAR-10 archive checksum mismatch")
    extracted = root / "cifar-10-batches-py"
    if not extracted.is_dir():
        raise SystemExit(f"missing extracted CIFAR-10 data: {extracted}")
    return root


def loaders(root, batch_size, workers, seed):
    normalize = transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(),
        transforms.ToTensor(), normalize,
    ])
    test_transform = transforms.Compose([transforms.ToTensor(), normalize])
    train = datasets.CIFAR10(root, train=True, download=False, transform=train_transform)
    test = datasets.CIFAR10(root, train=False, download=False, transform=test_transform)
    if len(train) != 50000 or len(test) != 10000:
        raise SystemExit("CIFAR-10 split row count mismatch")
    generator = torch.Generator().manual_seed(seed)
    return (
        torch.utils.data.DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=workers,
                                    pin_memory=True, generator=generator),
        torch.utils.data.DataLoader(test, batch_size=256, shuffle=False, num_workers=workers,
                                    pin_memory=True),
    )


def evaluate(model, loader, device):
    model.eval()
    loss_sum = 0.0
    correct = 0
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss_sum += nn.functional.cross_entropy(outputs, targets, reduction="sum").item()
            correct += outputs.argmax(1).eq(targets).sum().item()
    return 100.0 * correct / len(loader.dataset), loss_sum / len(loader.dataset)


def main():
    args = parse_args()
    root = validate_dataset(args.dataset_dir)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.ResNet18().to(device)
    environment = environment_record()
    if args.preflight:
        train, test = loaders(root, min(args.batch_size, 4), 0, args.seed)
        inputs, targets = next(iter(train))
        with torch.no_grad():
            output = model(inputs.to(device))
        if output.shape != (inputs.shape[0], 10) or len(test.dataset) != 10000:
            raise SystemExit("static runner preflight failed")
        metrics = {name: 0 for name in METRICS}
        artifact = {"kind": "preflight", "path": str(root / "cifar-10-batches-py")}
    else:
        if not torch.cuda.is_available():
            raise SystemExit("matrix training requires CUDA")
        train, test = loaders(root, args.batch_size, args.workers, args.seed)
        optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=1e-4)
        start = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        alpha = VARIANTS[args.variant]
        for epoch in range(args.epochs):
            lr = 0.1 / (10 if epoch >= 100 else 1) / (10 if epoch >= 150 else 1)
            for group in optimizer.param_groups:
                group["lr"] = lr
            model.train()
            for inputs, targets in train:
                inputs, targets = inputs.to(device), targets.to(device)
                if alpha:
                    lam = np.random.beta(alpha, alpha)
                    permutation = torch.randperm(inputs.size(0), device=device)
                    mixed = lam * inputs + (1 - lam) * inputs[permutation]
                    outputs = model(mixed)
                    loss = lam * nn.functional.cross_entropy(outputs, targets) + (1 - lam) * nn.functional.cross_entropy(outputs, targets[permutation])
                else:
                    loss = nn.functional.cross_entropy(model(inputs), targets)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        accuracy, test_loss = evaluate(model, test, device)
        elapsed = time.monotonic() - start
        checkpoint_dir = Path(os.environ.get("AXIOM_CHECKPOINT_DIR", "checkpoints"))
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = checkpoint_dir / f"{args.variant}-seed-{args.seed}.pt"
        torch.save({"model": model.state_dict(), "variant": args.variant, "seed": args.seed}, checkpoint)
        metrics = {"test_accuracy": accuracy, "test_loss": test_loss,
                   "wall_time_seconds": elapsed, "peak_vram_bytes": torch.cuda.max_memory_allocated()}
        artifact = {"kind": "checkpoint", "path": str(checkpoint)}
    row = {"variant": args.variant, "seed": args.seed, **metrics}
    atomic_merge_result(row, artifact, environment)
    print("AXIOM_METRICS: " + json.dumps({"variant": args.variant, **metrics}, sort_keys=True))


if __name__ == "__main__":
    main()
