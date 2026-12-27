"""Lightweight forward and backward PyTorch hooks for nnviz capture."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn

from nnviz.config import CaptureConfig


class HookManager:
    """Manages forward & backward hooks with zero-cost gating on skipped steps.

    Hooks only detach and copy tensors when ``self.enabled`` is ``True``
    (set right before a captured training step and cleared immediately after).
    """

    def __init__(
        self,
        model: nn.Module,
        config: CaptureConfig,
        module_to_node_id: Optional[dict[str, str]] = None,
    ) -> None:
        self.model = model
        self.config = config
        self.module_to_node_id = module_to_node_id or {}
        self.enabled: bool = False

        self._handles: list[Any] = []
        self._activations: dict[str, torch.Tensor] = {}
        self._dead_relu: dict[str, float] = {}
        self._gradients: dict[str, torch.Tensor] = {}

    def node_id_for(self, module_name: str) -> str:
        return self.module_to_node_id.get(module_name, module_name)

    def install(self) -> None:
        """Register forward and backward hooks on leaf modules of the model."""
        if self._handles:
            return
        for name, module in self.model.named_modules():
            if not name:
                continue
            # Hook leaf modules only to avoid double-recording Sequential/ResBlock wrappers
            if any(True for _ in module.children()):
                continue

            self._handles.append(module.register_forward_hook(self._make_forward_hook(name, module)))
            if any(p.requires_grad for p in module.parameters(recurse=False)):
                self._handles.append(module.register_full_backward_hook(self._make_backward_hook(name)))

    def _make_forward_hook(self, module_name: str, module: nn.Module):
        is_relu = isinstance(module, (nn.ReLU, nn.ReLU6))

        def _forward_hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
            if not self.enabled:
                return
            if not isinstance(out, torch.Tensor):
                return
            with torch.no_grad():
                t = out.detach()
                # Store only first sample in batch for feature maps / activations
                if t.ndim >= 2:
                    sample = t[0]
                else:
                    sample = t
                # Bound spatial feature maps for conv activations
                if sample.ndim == 3 and self.config.max_feature_maps > 0:
                    if sample.shape[0] > self.config.max_feature_maps:
                        sample = sample[: self.config.max_feature_maps]
                # Keep CPU copy detached from training graph
                self._activations[module_name] = sample.to(dtype=torch.float32, device="cpu", non_blocking=True)
                if is_relu:
                    total = t.numel()
                    if total > 0:
                        dead = float((t <= 0).sum().item()) / float(total) * 100.0
                        self._dead_relu[module_name] = dead
                    else:
                        self._dead_relu[module_name] = 0.0

        return _forward_hook

    def _make_backward_hook(self, module_name: str):
        def _backward_hook(_mod: nn.Module, _grad_in: Any, grad_out: Any) -> None:
            if not self.enabled:
                return
            if not grad_out or not isinstance(grad_out[0], torch.Tensor):
                return
            with torch.no_grad():
                g = grad_out[0].detach()
                self._gradients[module_name] = g.to(dtype=torch.float32, device="cpu", non_blocking=True)

        return _backward_hook

    def clear_step_buffers(self) -> None:
        self._activations.clear()
        self._dead_relu.clear()
        self._gradients.clear()

    def harvest(self) -> dict[str, dict[str, Any]]:
        """Return captured CPU numpy arrays and dead-ReLU percentages, then clear."""
        out: dict[str, dict[str, Any]] = {}
        keys = set(self._activations.keys()) | set(self._gradients.keys()) | set(self._dead_relu.keys())
        for name in keys:
            entry: dict[str, Any] = {}
            if name in self._activations:
                entry["activation"] = self._activations[name].numpy()
            if name in self._gradients:
                entry["output_grad"] = self._gradients[name].numpy()
            if name in self._dead_relu:
                entry["dead_relu_pct"] = self._dead_relu[name]
            out[name] = entry
        self.clear_step_buffers()
        return out

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self.clear_step_buffers()
