"""High-level ``watch()`` context manager and ``Watcher`` controller."""

from __future__ import annotations

import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import torch
import torch.nn as nn

from nnviz.config import CaptureConfig
from nnviz.storage.format import FORMAT_VERSION

from .hooks import HookManager
from .optimizer_probe import probe_optimizer
from .writer import AsyncWriter, StepSnapshot

logger = logging.getLogger(__name__)


def _count_total_params(model: nn.Module) -> int:
    return sum(int(p.numel()) for p in model.parameters())


def _safe_trace_graph(model: nn.Module, sample_input: Optional[torch.Tensor]) -> dict[str, Any]:
    """Trace and lay out the model graph via ``nnviz.graph``."""
    if sample_input is None:
        return {
            "nodes": [],
            "edges": [],
            "bounds": {"width": 0, "height": 0},
            "tracer_mode": "none",
            "total_params": _count_total_params(model),
        }

    from nnviz.graph import compute_layout, trace_model

    graph = trace_model(model, sample_input)
    compute_layout(graph)
    return graph.to_dict()


def _build_module_node_map(graph_dict: dict[str, Any]) -> dict[str, str]:
    """Map PyTorch module names to graph node IDs when available."""
    mapping: dict[str, str] = {}
    for node in graph_dict.get("nodes", []):
        node_id = node.get("id")
        name = node.get("name")
        if node_id and name:
            mapping[name] = node_id
        attrs = node.get("attrs") or {}
        target = attrs.get("target")
        if node_id and target:
            mapping[str(target)] = node_id
    return mapping


class Watcher:
    """Observes a PyTorch model and writes `.nnviz` step snapshots asynchronously."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        log_path: Optional[str | os.PathLike[str]] = None,
        sample_input: Optional[torch.Tensor] = None,
        config: Optional[CaptureConfig] = None,
        live: bool = False,
        live_callback: Optional[Callable[[bytes], Any]] = None,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.config = config or CaptureConfig()
        self.log_path = Path(log_path) if log_path is not None else None
        self.sample_input = sample_input
        self.live = live
        self.total_params = _count_total_params(model)

        self._last_epoch: Optional[int] = None
        self._closed = False
        self._started = False

        # Trace & layout model graph
        self.graph_dict = _safe_trace_graph(model, sample_input)
        self._module_to_node = _build_module_node_map(self.graph_dict)

        self.manifest: dict[str, Any] = {
            "format_version": FORMAT_VERSION,
            "run_name": self.config.run_name or (self.log_path.stem if self.log_path else model.__class__.__name__),
            "model_name": self.config.model_name or model.__class__.__name__,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "total_params": self.total_params,
            "config": self.config.to_dict(),
            "graph": self.graph_dict,
            "classes": self.config.classes,
            "sample_images": self.config.sample_images,
        }
        if self.config.extra_meta:
            self.manifest.update(self.config.extra_meta)

        self._hooks = HookManager(model, self.config, module_to_node_id=self._module_to_node)
        self._writer = AsyncWriter(
            log_path=self.log_path,
            manifest=self.manifest,
            config=self.config,
            live_callback=live_callback or self.config.live_callback,
        )

    @property
    def dropped_count(self) -> int:
        return self._writer.dropped_count

    @property
    def written_count(self) -> int:
        return self._writer.written_count

    def start(self) -> "Watcher":
        if not self._started:
            self._hooks.install()
            self._hooks.enabled = True
            self._started = True
        return self

    def should_capture(self, step: int, epoch: int = 0) -> bool:
        """Return True if this ``(step, epoch)`` should be captured per config."""
        if step == 0:
            return True
        if self.config.every_epoch and self._last_epoch is not None and epoch != self._last_epoch:
            return True
        if self.config.every_n_steps > 0 and (step % self.config.every_n_steps == 0):
            return True
        return False

    def capture_next(self) -> None:
        """Explicitly enable hook capture for the upcoming forward/backward pass."""
        self._hooks.enabled = True

    def step(
        self,
        step: int,
        epoch: int = 0,
        loss: Optional[float] = None,
        train_acc: Optional[float] = None,
        val_acc: Optional[float] = None,
        lr: Optional[float] = None,
        extra: Optional[dict[str, Any]] = None,
        force: bool = False,
    ) -> bool:
        """Record a training step asynchronously if cadence matches (or ``force=True``).

        Returns ``True`` if a snapshot was enqueued, ``False`` if skipped.
        """
        if self._closed:
            return False

        do_capture = force or self.should_capture(step, epoch)
        self._last_epoch = epoch

        if not do_capture:
            # Ensure hooks stay cheap on upcoming step if next step won't be captured
            self._hooks.clear_step_buffers()
            self._hooks.enabled = self.should_capture(step + 1, epoch)
            return False

        # Harvest forward/backward hook tensors from this step
        hook_data = self._hooks.harvest()
        # Gate hooks for the next step
        self._hooks.enabled = self.should_capture(step + 1, epoch)

        resolved_lr, opt_telemetry = probe_optimizer(self.model, self.optimizer, explicit_lr=lr)

        # Collect module weights/grads on CPU (detached)
        modules_payload: dict[str, dict[str, Any]] = {}
        with torch.no_grad():
            for mod_name, module in self.model.named_modules():
                if not mod_name or any(True for _ in module.children()):
                    continue

                node_id = self._hooks.node_id_for(mod_name)
                entry: dict[str, Any] = {"module_name": mod_name}

                weight = getattr(module, "weight", None)
                if isinstance(weight, torch.Tensor):
                    entry["weight"] = weight.detach().to(dtype=torch.float32, device="cpu").numpy().copy()
                    if weight.grad is not None:
                        entry["grad"] = weight.grad.detach().to(dtype=torch.float32, device="cpu").numpy().copy()

                bias = getattr(module, "bias", None)
                if isinstance(bias, torch.Tensor):
                    entry["bias"] = bias.detach().to(dtype=torch.float32, device="cpu").numpy().copy()

                hd = hook_data.get(mod_name)
                if hd:
                    if "activation" in hd:
                        entry["activation"] = hd["activation"]
                    if "output_grad" in hd and "grad" not in entry:
                        entry["output_grad"] = hd["output_grad"]
                    if "dead_relu_pct" in hd:
                        entry["dead_relu_pct"] = hd["dead_relu_pct"]

                if mod_name in opt_telemetry:
                    entry["opt_stats"] = opt_telemetry[mod_name]

                modules_payload[node_id] = entry

            # Also include any hook-only modules that weren't visited above
            for mod_name, hd in hook_data.items():
                node_id = self._hooks.node_id_for(mod_name)
                if node_id not in modules_payload:
                    modules_payload[node_id] = {
                        "module_name": mod_name,
                        **hd,
                    }

            ckpt_state: Optional[dict[str, np.ndarray]] = None
            ckpt_path: Optional[str] = None
            if self.config.save_checkpoint_in_step:
                if self.total_params <= self.config.max_checkpoint_params:
                    ckpt_state = {
                        k: v.detach().to(dtype=torch.float16, device="cpu").numpy().copy()
                        for k, v in self.model.state_dict().items()
                        if v.is_floating_point()
                    }
                elif self.config.checkpoint_dir:
                    cdir = Path(self.config.checkpoint_dir)
                    cdir.mkdir(parents=True, exist_ok=True)
                    cfile = cdir / f"step_{step:06d}.pt"
                    cpu_sd = {k: v.detach().cpu() for k, v in self.model.state_dict().items()}
                    torch.save(cpu_sd, cfile)
                    ckpt_path = str(cfile)

        snapshot = StepSnapshot(
            step=int(step),
            epoch=int(epoch),
            loss=float(loss) if loss is not None else None,
            train_acc=float(train_acc) if train_acc is not None else None,
            val_acc=float(val_acc) if val_acc is not None else None,
            lr=float(resolved_lr) if resolved_lr is not None else None,
            timestamp_ms=int(time.time() * 1000),
            dropped_frames=self._writer.dropped_count,
            total_params=self.total_params,
            modules=modules_payload,
            checkpoint_state=ckpt_state,
            checkpoint_path=ckpt_path,
            extra=extra,
        )
        self._writer.submit(snapshot)
        return True

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._hooks.remove()
        self._writer.flush_and_close()

    def __enter__(self) -> "Watcher":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def watch(
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    log_path: Optional[str | os.PathLike[str]] = None,
    sample_input: Optional[torch.Tensor] = None,
    config: Optional[CaptureConfig] = None,
    live: bool = False,
    live_callback: Optional[Callable[[bytes], Any]] = None,
) -> Watcher:
    """Create a ``Watcher`` context manager for observing a PyTorch model."""
    return Watcher(
        model=model,
        optimizer=optimizer,
        log_path=log_path,
        sample_input=sample_input,
        config=config,
        live=live,
        live_callback=live_callback,
    )
