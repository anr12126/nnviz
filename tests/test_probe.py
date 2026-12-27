"""Tests for weight restoration, Grad-CAM, and input-gradient saliency probing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from nnviz.capture import watch
from nnviz.config import CaptureConfig
from nnviz.storage import RunReader, probe_step


def _build_cnn() -> nn.Module:
    return nn.Sequential(
        nn.Conv2d(1, 4, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(4, 6, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d((1, 1)),
        nn.Flatten(),
        nn.Linear(6, 4),
    )


def _build_mlp() -> nn.Module:
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(16, 12),
        nn.ReLU(),
        nn.Linear(12, 3),
    )


def test_probe_cnn_grad_cam_and_weight_restore(tmp_path: Path) -> None:
    torch.manual_seed(42)
    path = tmp_path / "cnn.nnviz"
    model = _build_cnn()
    opt = torch.optim.Adam(model.parameters(), lr=5e-3)
    x = torch.randn(4, 1, 12, 12)
    y = torch.tensor([0, 1, 2, 3])
    cfg = CaptureConfig(mode="adaptive", every_n_steps=1, save_checkpoint_in_step=True)

    with watch(model, opt, log_path=path, sample_input=x[:1], config=cfg) as w:
        for step in range(3):
            opt.zero_grad()
            loss = nn.functional.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
            w.step(step=step, epoch=0, loss=float(loss.item()))

    with RunReader(path) as reader:
        probe_input = np.random.RandomState(0).rand(12, 12).astype(np.float32)
        result = probe_step(reader, _build_cnn, step_index=2, input_tensor=probe_input)

    assert result["step"] == 2
    assert result["saliency_method"] == "grad_cam"
    assert len(result["probs"]) == 4
    assert abs(sum(result["probs"]) - 1.0) < 1e-4
    assert 0 <= result["prediction"] < 4
    cam = np.asarray(result["grad_cam"])
    assert cam.shape == (12, 12)
    assert float(cam.min()) >= 0.0
    assert float(cam.max()) <= 1.0
    assert len(result["feature_maps"]) >= 1


def test_probe_mlp_input_grad_saliency(tmp_path: Path) -> None:
    torch.manual_seed(7)
    path = tmp_path / "mlp.nnviz"
    model = _build_mlp()
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    x = torch.randn(4, 1, 4, 4)
    y = torch.tensor([0, 1, 2, 1])
    cfg = CaptureConfig(mode="full", every_n_steps=1, save_checkpoint_in_step=True)

    with watch(model, opt, log_path=path, sample_input=x[:1], config=cfg) as w:
        for step in range(2):
            opt.zero_grad()
            loss = nn.functional.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
            w.step(step=step, epoch=0, loss=float(loss.item()))

    with RunReader(path) as reader:
        probe_input = torch.randn(1, 4, 4)
        res = probe_step(reader, _build_mlp, step_index=1, input_tensor=probe_input, target_class=2)

    assert res["saliency_method"] == "input_grad"
    assert res["target_class"] == 2
    assert len(res["probs"]) == 3
    assert abs(sum(res["probs"]) - 1.0) < 1e-4
    cam = np.asarray(res["grad_cam"])
    assert cam.shape == (4, 4)
    assert float(cam.min()) >= 0.0
    assert float(cam.max()) <= 1.0
