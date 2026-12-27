"""Compact ResNet-mini with explicit skip-add blocks on MNIST.

Designed to exercise nnviz's DAG tracer and arched skip-connection layout.

Usage (from repository root):
    python examples/resnet_mini/train_resnet_mini.py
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


class ResidualBlock(nn.Module):
    """Two 3x3 convolutions with an explicit residual skip addition."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.relu2 = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu1(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = out + identity
        out = self.relu2(out)
        return out


class ResNetMini(nn.Module):
    """Compact residual CNN for 28x28 grayscale digit classification."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.std = Standardize()
        self.stem_conv = nn.Conv2d(1, 16, kernel_size=3, padding=1, bias=False)
        self.stem_bn = nn.BatchNorm2d(16)
        self.stem_relu = nn.ReLU()

        self.block1 = ResidualBlock(16)
        self.pool1 = nn.MaxPool2d(2)  # 16 x 14 x 14

        self.proj = nn.Conv2d(16, 24, kernel_size=1, bias=False)
        self.proj_bn = nn.BatchNorm2d(24)
        self.proj_relu = nn.ReLU()
        self.block2 = ResidualBlock(24)
        self.pool2 = nn.AdaptiveAvgPool2d((1, 1))

        self.flatten = nn.Flatten()
        self.head = nn.Linear(24, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.std(x)
        x = self.stem_relu(self.stem_bn(self.stem_conv(x)))
        x = self.block1(x)
        x = self.pool1(x)
        x = self.proj_relu(self.proj_bn(self.proj(x)))
        x = self.block2(x)
        x = self.pool2(x)
        x = self.flatten(x)
        return self.head(x)


def build_resnet_mini() -> nn.Module:
    return ResNetMini()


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
    torch.manual_seed(1)
    device = device or _select_device()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    X_train, y_train, X_val, y_val, _, _ = load_mnist()
    loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)

    model = build_resnet_mini().to(device)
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
            print(f"[resnet_mini] epoch {epoch + 1}/{epochs}  loss={last_loss:.4f}  val_acc={val_acc * 100:.2f}%")

    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and record ResNet-mini on MNIST with nnviz.")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "runs" / "resnet_mini.nnviz")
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
