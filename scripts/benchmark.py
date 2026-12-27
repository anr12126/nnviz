"""Benchmark training step overhead: baseline vs nnviz.watch(...).

Measures steady-state per-step latency on CPU (or MPS if specified) using
the non-blocking ring buffer capture path.

Usage:
    python scripts/benchmark.py
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parent.parent
HW12_DIR = REPO_ROOT / "examples" / "hw12_mnist"
for path in (REPO_ROOT, HW12_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from hw12 import build_cnn, build_mlp  # noqa: E402
from nnviz import CaptureConfig, watch  # noqa: E402


def _sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def _bench_baseline(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    warmup: int,
    steps: int,
    device: torch.device,
) -> float:
    model = model.to(device).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    for _ in range(warmup):
        loss = loss_fn(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    _sync(device)

    t0 = time.perf_counter()
    for _ in range(steps):
        loss = loss_fn(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    _sync(device)
    elapsed = time.perf_counter() - t0
    return (elapsed / steps) * 1000.0  # ms/step


def _bench_watched(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    warmup: int,
    steps: int,
    every_n_steps: int,
    mode: str,
    device: torch.device,
) -> tuple[float, int]:
    model = model.to(device).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    sample_x = x[:1]

    config = CaptureConfig(
        mode=mode,
        every_n_steps=every_n_steps,
        every_epoch=False,
        compress_level=1,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        log_path = Path(tmpdir) / "bench.nnviz"
        with watch(
            model,
            optimizer=optimizer,
            log_path=str(log_path),
            sample_input=sample_x,
            config=config,
        ) as watcher:
            for i in range(warmup):
                loss = loss_fn(model(x), y)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                watcher.step(i, epoch=0, loss=float(loss.item()))
            _sync(device)

            t0 = time.perf_counter()
            for i in range(warmup, warmup + steps):
                loss = loss_fn(model(x), y)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                watcher.step(i, epoch=0, loss=float(loss.item()))
            _sync(device)
            elapsed = time.perf_counter() - t0
            dropped = int(getattr(watcher, "dropped_count", 0))

    return (elapsed / steps) * 1000.0, dropped


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark nnviz.watch() non-blocking training overhead.")
    parser.add_argument("--steps", type=int, default=200, help="Measured steps per benchmark")
    parser.add_argument("--warmup", type=int, default=20, help="Warmup steps")
    parser.add_argument("--batch-size", type=int, default=64, help="Synthetic batch size")
    parser.add_argument("--every-n-steps", type=int, default=10, help="Capture interval for watched run")
    parser.add_argument("--mode", type=str, default="adaptive", choices=("adaptive", "full", "stats"))
    parser.add_argument("--device", type=str, default="cpu", help="cpu or mps")
    args = parser.parse_args()

    torch.manual_seed(0)
    device = torch.device(args.device)
    x = torch.randn(args.batch_size, 1, 28, 28, device=device)
    y = torch.randint(0, 10, (args.batch_size,), device=device)

    print(
        f"Benchmark: device={device}, batch={args.batch_size}, steps={args.steps}, "
        f"every_n_steps={args.every_n_steps}, mode={args.mode}"
    )
    print()
    print(f"{'Model':<12} {'Baseline (ms)':>14} {'Watched (ms)':>14} {'Overhead':>11} {'Dropped':>8}")
    print("-" * 65)

    for name, builder in (("HW12 MLP", build_mlp), ("HW12 CNN", build_cnn)):
        base_ms = _bench_baseline(builder(), x, y, warmup=args.warmup, steps=args.steps, device=device)
        watch_ms, dropped = _bench_watched(
            builder(),
            x,
            y,
            warmup=args.warmup,
            steps=args.steps,
            every_n_steps=args.every_n_steps,
            mode=args.mode,
            device=device,
        )
        pct = ((watch_ms - base_ms) / max(base_ms, 1e-9)) * 100.0
        print(f"{name:<12} {base_ms:>14.3f} {watch_ms:>14.3f} {pct:>+10.2f}% {dropped:>8d}")


if __name__ == "__main__":
    main()
