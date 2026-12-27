"""Generate compact .nnviz demo recordings in runs/.

Generates recordings for:
  - HW12 MLP          -> runs/hw12_mlp.nnviz
  - HW12 CNN          -> runs/hw12_cnn.nnviz
  - ResNet-mini       -> runs/resnet_mini.nnviz
  - Multi-branch CNN  -> runs/multi_branch.nnviz

Usage:
    python scripts/generate_demos.py
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
HW12_DIR = REPO_ROOT / "examples" / "hw12_mnist"
RESNET_DIR = REPO_ROOT / "examples" / "resnet_mini"
MULTIBRANCH_DIR = REPO_ROOT / "examples" / "multi_branch"

for path in (REPO_ROOT, HW12_DIR, RESNET_DIR, MULTIBRANCH_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from hw12 import build_cnn, build_mlp  # noqa: E402
from hw12_support import load_mnist  # noqa: E402
from record_hw12 import record_model  # noqa: E402
from train_multi_branch import train_and_record as record_multi_branch  # noqa: E402
from train_resnet_mini import train_and_record as record_resnet_mini  # noqa: E402


def _select_device(requested: str | None = None) -> torch.device:
    if requested:
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def generate_all(
    out_dir: Path,
    *,
    epochs: int = 2,
    batch_size: int = 128,
    every_n_steps: int = 10,
    device: torch.device | None = None,
) -> list[tuple[str, Path, float]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    device = device or _select_device()
    print(f"Generating demo recordings on device={device} into {out_dir}")

    torch.manual_seed(0)
    X_train, y_train, X_val, y_val, _, _ = load_mnist()

    results: list[tuple[str, Path, float]] = []

    jobs = [
        ("hw12_mlp", lambda p: record_model(
            "hw12_mlp", build_mlp(), X_train, y_train, X_val, y_val, p,
            epochs=epochs, batch_size=batch_size, every_n_steps=every_n_steps, device=device,
        )),
        ("hw12_cnn", lambda p: record_model(
            "hw12_cnn", build_cnn(), X_train, y_train, X_val, y_val, p,
            epochs=epochs, batch_size=batch_size, every_n_steps=every_n_steps, device=device,
        )),
        ("resnet_mini", lambda p: record_resnet_mini(
            p, epochs=epochs, batch_size=batch_size, every_n_steps=every_n_steps, device=device,
        )),
        ("multi_branch", lambda p: record_multi_branch(
            p, epochs=epochs, batch_size=batch_size, every_n_steps=every_n_steps, device=device,
        )),
    ]

    for name, fn in jobs:
        out_path = out_dir / f"{name}.nnviz"
        t0 = time.perf_counter()
        fn(out_path)
        elapsed = time.perf_counter() - t0
        results.append((name, out_path, elapsed))

    print("\nSummary:")
    print(f"{'Run':<16} {'Size':>10} {'Time':>8}  Path")
    print("-" * 64)
    for name, path, elapsed in results:
        size_mb = path.stat().st_size / (1024 * 1024)
        print(f"{name:<16} {size_mb:>8.2f} MB {elapsed:>6.1f}s  {path.name}")

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate compact .nnviz demo recordings in runs/.")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "runs")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--every-n-steps", type=int, default=10)
    parser.add_argument("--device", type=str, default=None, help="cpu or mps (auto-detected if omitted)")
    args = parser.parse_args()

    generate_all(
        args.out_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        every_n_steps=args.every_n_steps,
        device=_select_device(args.device),
    )


if __name__ == "__main__":
    main()
