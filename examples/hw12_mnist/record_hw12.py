"""Record HW12 MLP and CNN training runs into compact .nnviz files.

Usage (from repository root):
    python examples/hw12_mnist/record_hw12.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.transforms import v2

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent.parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hw12 import build_cnn, build_mlp  # noqa: E402
from hw12_support import accuracy, load_mnist  # noqa: E402
from nnviz import CaptureConfig, watch  # noqa: E402


def _select_device(requested: str | None = None) -> torch.device:
    if requested:
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def record_model(
    name: str,
    model: nn.Module,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_val: torch.Tensor,
    y_val: torch.Tensor,
    output_path: Path,
    *,
    epochs: int = 10,
    batch_size: int = 64,
    every_n_steps: int = 75,
    lr: float = 1e-3,
    device: torch.device | None = None,
) -> Path:
    """Train `model` using the exact HW12 pipeline (Adam lr=1e-3, batch=64, RandomAffine) while recording."""
    device = device or torch.device("cpu")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
    augment = v2.Compose([
        v2.RandomAffine(degrees=10, translate=(0.05, 0.05), fill=0),
    ])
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
            running_correct = 0
            running_total = 0
            last_loss = 0.0

            for images, labels in loader:
                images = augment(images).to(device)
                labels = labels.to(device)

                logits = model(images)
                loss = loss_fn(logits, labels)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                last_loss = float(loss.item())
                running_correct += int((logits.argmax(dim=1) == labels).sum().item())
                running_total += int(labels.size(0))

                train_acc = running_correct / max(1, running_total)
                watcher.step(
                    global_step,
                    epoch=epoch,
                    loss=last_loss,
                    train_acc=train_acc,
                    lr=float(optimizer.param_groups[0]["lr"]),
                )
                global_step += 1

            # Evaluate once per epoch and record epoch summary
            val_acc = accuracy(model, X_val, y_val)
            model.to(device)
            watcher.step(
                global_step,
                epoch=epoch,
                loss=last_loss,
                train_acc=running_correct / max(1, running_total),
                val_acc=val_acc,
                lr=float(optimizer.param_groups[0]["lr"]),
            )
            print(f"[{name}] epoch {epoch + 1}/{epochs}  loss={last_loss:.4f}  val_acc={val_acc * 100:.2f}%")

    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Record HW12 MLP and CNN training runs with nnviz.")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "runs", help="Directory for .nnviz outputs")
    parser.add_argument("--epochs", type=int, default=10, help="Epochs per model (matches hw12.py)")
    parser.add_argument("--batch-size", type=int, default=64, help="Mini-batch size (matches hw12.py)")
    parser.add_argument("--every-n-steps", type=int, default=75, help="Capture interval")
    parser.add_argument("--device", type=str, default=None, help="cpu or mps (auto-detected if omitted)")
    args = parser.parse_args()

    torch.manual_seed(0)
    device = _select_device(args.device)
    X_train, y_train, X_val, y_val, _, _ = load_mnist()

    for name, builder in (("hw12_mlp", build_mlp), ("hw12_cnn", build_cnn)):
        out = args.out_dir / f"{name}.nnviz"
        record_model(
            name,
            builder(),
            X_train,
            y_train,
            X_val,
            y_val,
            out,
            epochs=args.epochs,
            batch_size=args.batch_size,
            every_n_steps=args.every_n_steps,
            device=device,
        )
        print(f"Saved {out} ({out.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
