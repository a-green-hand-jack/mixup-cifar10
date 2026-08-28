#!/usr/bin/env python3
"""Reproducible CIFAR-10 experiment runner for the Axiom matrix."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import tarfile
import time
from pathlib import Path
from typing import Any


VARIANT_ALPHA = {"erm": 0.0, "mixup-alpha-1": 1.0}
EXPECTED_ARCHIVE_MD5 = "c58f30108f718f92721af3b95e74349a"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant-id", choices=sorted(VARIANT_ALPHA), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--preflight", action="store_true")
    return parser.parse_args()


def atomic_merge_result(
    output_path: Path,
    row: dict[str, Any],
    artifact: dict[str, Any],
    environment: dict[str, Any],
) -> None:
    payload: dict[str, Any] = {
        "schema": "result.json-v1",
        "results": [],
        "artifacts": [],
        "environment": environment,
    }
    if output_path.exists():
        prior = json.loads(output_path.read_text(encoding="utf-8"))
        if (
            prior.get("schema") != "result.json-v1"
            or not isinstance(prior.get("results"), list)
            or not isinstance(prior.get("artifacts"), list)
            or not isinstance(prior.get("environment"), dict)
        ):
            raise ValueError(f"invalid prior result file: {output_path}")
        payload = prior

    key = (row["variant"], row["seed"])
    payload["results"] = [
        existing
        for existing in payload["results"]
        if (existing.get("variant"), existing.get("seed")) != key
    ]
    payload["results"].append(row)
    payload["artifacts"] = [
        existing
        for existing in payload["artifacts"]
        if (existing.get("variant"), existing.get("seed")) != key
    ]
    payload["artifacts"].append(artifact)
    payload["environment"] = environment
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f".{output_path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, output_path)


def archive_path(dataset_dir: Path) -> Path:
    return dataset_dir / "cifar-10-python.tar.gz"


def validate_and_extract_dataset(dataset_dir: Path) -> Path:
    archive = archive_path(dataset_dir)
    if not archive.is_file():
        raise FileNotFoundError(f"missing CIFAR-10 archive: {archive}")
    digest = hashlib.md5(archive.read_bytes()).hexdigest()
    if digest != EXPECTED_ARCHIVE_MD5:
        raise ValueError(f"CIFAR-10 checksum mismatch: {digest}")
    extracted = dataset_dir / "cifar-10-batches-py"
    if not extracted.is_dir():
        with tarfile.open(archive, "r:gz") as source:
            members = source.getmembers()
            if any(
                member.name.startswith("/") or ".." in Path(member.name).parts
                for member in members
            ):
                raise ValueError("unsafe path in CIFAR-10 archive")
            source.extractall(dataset_dir, members=members, filter="data")
    required = [extracted / f"data_batch_{index}" for index in range(1, 6)]
    required += [extracted / "test_batch", extracted / "batches.meta"]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise ValueError(f"incomplete CIFAR-10 extraction: {missing}")
    return dataset_dir


def environment_details(torch: Any, torchvision: Any) -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }


def run(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.optim as optim
    import torchvision
    import torchvision.transforms as transforms

    from models import ResNet18

    dataset_dir_text = os.environ.get("AXIOM_DATASET_DIR")
    if not dataset_dir_text:
        raise RuntimeError("AXIOM_DATASET_DIR is required")
    dataset_dir = validate_and_extract_dataset(Path(dataset_dir_text))

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    testset = torchvision.datasets.CIFAR10(
        root=dataset_dir, train=False, download=False, transform=transform_test
    )
    if len(testset) != 10_000:
        raise ValueError(f"unexpected CIFAR-10 test split size: {len(testset)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ResNet18().to(device)
    started = time.monotonic()
    checkpoint_path: Path

    if args.preflight:
        sample, _ = testset[0]
        with torch.no_grad():
            output = model(sample.unsqueeze(0).to(device))
        if tuple(output.shape) != (1, 10):
            raise ValueError(f"unexpected ResNet18 output shape: {tuple(output.shape)}")
        accuracy = 0.0
        test_loss = 0.0
        checkpoint_path = Path(__file__).resolve()
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("matrix training requires a CUDA GPU")
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])
        trainset = torchvision.datasets.CIFAR10(
            root=dataset_dir, train=True, download=False, transform=transform_train
        )
        if len(trainset) != 50_000:
            raise ValueError(f"unexpected CIFAR-10 train split size: {len(trainset)}")
        generator = torch.Generator().manual_seed(args.seed)
        trainloader = torch.utils.data.DataLoader(
            trainset, batch_size=args.batch_size, shuffle=True,
            num_workers=args.workers, pin_memory=True, generator=generator,
        )
        testloader = torch.utils.data.DataLoader(
            testset, batch_size=256, shuffle=False,
            num_workers=args.workers, pin_memory=True,
        )
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=1e-4)
        alpha = VARIANT_ALPHA[args.variant_id]
        torch.cuda.reset_peak_memory_stats()
        for epoch in range(args.epochs):
            model.train()
            for inputs, targets in trainloader:
                inputs = inputs.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                if alpha > 0:
                    lam = float(np.random.beta(alpha, alpha))
                    permutation = torch.randperm(inputs.size(0), device=device)
                    mixed = lam * inputs + (1.0 - lam) * inputs[permutation]
                    outputs = model(mixed)
                    loss = lam * criterion(outputs, targets) + (1.0 - lam) * criterion(outputs, targets[permutation])
                else:
                    outputs = model(inputs)
                    loss = criterion(outputs, targets)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            if epoch in (99, 149):
                for group in optimizer.param_groups:
                    group["lr"] *= 0.1

        model.eval()
        loss_sum = 0.0
        correct = 0
        with torch.no_grad():
            for inputs, targets in testloader:
                inputs = inputs.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                outputs = model(inputs)
                loss_sum += float(criterion(outputs, targets)) * targets.size(0)
                correct += int(outputs.argmax(dim=1).eq(targets).sum())
        test_loss = loss_sum / len(testset)
        accuracy = correct / len(testset)
        artifact_dir = Path(os.environ.get("AXIOM_ARTIFACT_DIR", "artifacts"))
        artifact_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = artifact_dir / f"resnet18-{args.variant_id}-seed-{args.seed}.pt"
        torch.save({
            "model_state_dict": model.state_dict(),
            "variant": args.variant_id,
            "seed": args.seed,
            "epochs": args.epochs,
        }, checkpoint_path)

    elapsed = time.monotonic() - started
    peak_vram = int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0
    row = {
        "variant": args.variant_id,
        "seed": args.seed,
        "test_accuracy": float(accuracy),
        "test_loss": float(test_loss),
        "wall_time_seconds": float(elapsed),
        "peak_vram_bytes": peak_vram,
    }
    artifact = {
        "variant": args.variant_id,
        "seed": args.seed,
        "kind": "checkpoint" if not args.preflight else "preflight-source",
        "path": str(checkpoint_path.resolve()),
    }
    return row, artifact, environment_details(torch, torchvision)


def main() -> None:
    args = parse_args()
    result_path_text = os.environ.get("AXIOM_RESULT_PATH")
    if not result_path_text:
        raise RuntimeError("AXIOM_RESULT_PATH is required")
    row, artifact, environment = run(args)
    atomic_merge_result(Path(result_path_text), row, artifact, environment)
    metrics = {
        "variant": row["variant"],
        "test_accuracy": row["test_accuracy"],
        "test_loss": row["test_loss"],
        "wall_time_seconds": row["wall_time_seconds"],
        "peak_vram_bytes": row["peak_vram_bytes"],
    }
    print("AXIOM_METRICS: " + json.dumps(metrics, sort_keys=True))


if __name__ == "__main__":
    main()
