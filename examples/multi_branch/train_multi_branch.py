"""Inception-style multi-branch split/concat network on MNIST.

Designed to exercise nnviz's parallel branch lane layout and concat merge nodes.

Usage (from repository root):
    python examples/multi_branch/train_multi_branch.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent.parent
HW12_DIR = REPO_ROOT / "examples" / "hw12_mnist"
for path in (REPO_ROOT, HW12_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from hw12_support import Standardize, accuracy, load_mnist  # noqa: E402
from nnviz import CaptureConfig, watch  # noqa: E402


class MultiBranchBlock(nn.Module):
    """Three parallel branches (1x1, 3x3, pooled+1x1) concatenated along channels."""

    def __init__(self, in_ch: int, out_per_branch: int = 8) -> None:
        super().__init__()
        # Branch 1: pointwise 1x1
        self.b1_conv = nn.Conv2d(in_ch, out_per_branch, kernel_size=1, bias=False)
        self.b1_bn = nn.BatchNorm2d(out_per_branch)
        self.b1_relu = nn.ReLU()

        # Branch 2: 3x3 spatial
        self.b2_conv = nn.Conv2d(in_ch, out_per_branch, kernel_size=3, padding=1, bias=False)
        self.b2_bn = nn.BatchNorm2d(out_per_branch)
        self.b2_relu = nn.ReLU()

        # Branch 3: avg pool -> 1x1 projection
        self.b3_pool = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)
        self.b3_conv = nn.Conv2d(in_ch, out_per_branch, kernel_size=1, bias=False)
        self.b3_bn = nn.BatchNorm2d(out_per_branch)
        self.b3_relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b1 = self.b1_relu(self.b1_bn(self.b1_conv(x)))
        b2 = self.b2_relu(self.b2_bn(self.b2_conv(x)))
        b3 = self.b3_relu(self.b3_bn(self.b3_conv(self.b3_pool(x))))
        return torch.cat([b1, b2, b3], dim=1)


class MultiBranchNet(nn.Module):
    """Compact multi-branch CNN for 28x28 grayscale digits."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.std = Standardize()
        self.stem_conv = nn.Conv2d(1, 12, kernel_size=3, padding=1, bias=False)
        self.stem_bn = nn.BatchNorm2d(12)
        self.stem_relu = nn.ReLU()

        self.inception1 = MultiBranchBlock(12, out_per_branch=8)  # 24 ch
        self.pool1 = nn.MaxPool2d(2)  # 24 x 14 x 14

        self.inception2 = MultiBranchBlock(24, out_per_branch=8)  # 24 ch
        self.pool2 = nn.AdaptiveAvgPool2d((2, 2))  # 24 x 2 x 2

        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(24 * 2 * 2, 48)
        self.fc_relu = nn.ReLU()
        self.head = nn.Linear(48, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.std(x)
        x = self.stem_relu(self.stem_bn(self.stem_conv(x)))
        x = self.inception1(x)
        x = self.pool1(x)
        x = self.inception2(x)
        x = self.pool2(x)
        x = self.flatten(x)
        x = self.fc_relu(self.fc1(x))
        return self.head(x)


def build_multi_branch() -> nn.Module:
    return MultiBranchNet()


def _select_device(requested: str | None = None) -> torch.device:
    if requested:
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train_and_record(
    output_path: Path,
    *,
    epochs: int = 2,
    batch_size: int = 128,
    every_n_steps: int = 10,
    lr: float = 2e-3,
    device: torch.device | None = None,
) -> Path:
    torch.manual_seed(2)
    device = device or _select_device()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    X_train, y_train, X_val, y_val, _, _ = load_mnist()
    loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)

    model = build_multi_branch().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    sample_input = X_val[:1].to(device)

    config = CaptureConfig(
        mode="adaptive",
        every_n_steps=every_n_steps,
        every_epoch=True,
        max_feature_maps=16,
        compress_level=1,
    )

    global_step = 0
    with watch(
        model,
        optimizer=optimizer,
        log_path=str(output_path),
        sample_input=sample_input,
        config=config,
    ) as watcher:
        for epoch in range(epochs):
            model.train()
            correct = 0
            total = 0
            last_loss = 0.0

            for images, labels in loader:
                images = images.to(device)
                labels = labels.to(device)

                logits = model(images)
                loss = loss_fn(logits, labels)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                last_loss = float(loss.item())
                correct += int((logits.argmax(dim=1) == labels).sum().item())
                total += int(labels.size(0))

                watcher.step(
                    global_step,
                    epoch=epoch,
                    loss=last_loss,
                    train_acc=correct / max(1, total),
                    lr=float(optimizer.param_groups[0]["lr"]),
                )
                global_step += 1

            val_acc = accuracy(model, X_val, y_val)
            model.to(device)
            watcher.step(
                global_step,
                epoch=epoch,
                loss=last_loss,
                train_acc=correct / max(1, total),
                val_acc=val_acc,
                lr=float(optimizer.param_groups[0]["lr"]),
            )
            print(f"[multi_branch] epoch {epoch + 1}/{epochs}  loss={last_loss:.4f}  val_acc={val_acc * 100:.2f}%")

    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and record Multi-branch CNN on MNIST with nnviz.")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "runs" / "multi_branch.nnviz")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--every-n-steps", type=int, default=10)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    device = _select_device(args.device)
    out = train_and_record(
        args.out,
        epochs=args.epochs,
        batch_size=args.batch_size,
        every_n_steps=args.every_n_steps,
        device=device,
    )
    print(f"Saved {out} ({out.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
