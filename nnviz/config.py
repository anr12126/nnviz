"""Configuration dataclasses for nnviz capture and streaming."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional


VALID_MODES = ("adaptive", "full", "stats")


@dataclass
class CaptureConfig:
    """Configuration controlling what and how often nnviz captures.

    Attributes:
        mode: Capture fidelity mode:
            - ``"adaptive"``: Exact float16 weights/grads for networks or layers
              with parameter count <= ``max_param_exact``, otherwise deterministic
              strided sample + 64-bin histogram + summary stats.
            - ``"full"``: Always store exact float16 weights, gradients, and
              activations regardless of size.
            - ``"stats"``: Only store summary stats and histograms (minimal size).
        every_n_steps: Capture every N training steps (<= 0 disables step cadence).
        every_epoch: Always capture when an epoch boundary is crossed.
        max_param_exact: Threshold for exact float16 capture in adaptive mode.
        ring_buffer_size: Bounded capacity of the async capture ring buffer.
        max_feature_maps: Maximum number of spatial feature map channels saved per layer.
        live_ws_port: Optional port for embedded live WebSocket server (not started if None).
        live_callback: Optional callable receiving raw uncompressed step payload bytes.
        compress_level: zlib compression level (0-9). Default 1 for low CPU overhead.
        max_sample_elements: Max elements in deterministic strided sample when not exact.
        histogram_bins: Number of bins for histograms (64 per .nnviz v1 spec).
        save_checkpoint_in_step: Save full model state_dict snapshot for probe restoration
            when total_params <= ``max_checkpoint_params``.
        max_checkpoint_params: Max total parameters for inline step weight checkpoints.
        checkpoint_dir: Optional directory for external `.pt` checkpoints when model is large.
        classes: Optional list of class names recorded in manifest.
        run_name: Optional human-readable run name.
        model_name: Optional model display name.
        sample_images: Optional list of sample image metadata / base64 PNG strings.
    """

    mode: str = "adaptive"
    every_n_steps: int = 10
    every_epoch: bool = True
    max_param_exact: int = 500_000
    ring_buffer_size: int = 32
    max_feature_maps: int = 16
    live_ws_port: Optional[int] = None
    live_callback: Optional[Callable[[bytes], Any]] = None
    compress_level: int = 1
    max_sample_elements: int = 4096
    histogram_bins: int = 64
    save_checkpoint_in_step: bool = True
    max_checkpoint_params: int = 1_500_000
    checkpoint_dir: Optional[str] = None
    classes: Optional[list[str]] = None
    run_name: Optional[str] = None
    model_name: Optional[str] = None
    sample_images: Optional[list[Any]] = None
    extra_meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.mode not in VALID_MODES:
            raise ValueError(f"Invalid mode {self.mode!r}; expected one of {VALID_MODES}")
        if self.ring_buffer_size < 1:
            raise ValueError("ring_buffer_size must be >= 1")
        if self.compress_level < 0 or self.compress_level > 9:
            raise ValueError("compress_level must be in [0, 9]")
        if self.max_feature_maps < 0:
            raise ValueError("max_feature_maps must be >= 0")

    def to_dict(self) -> dict[str, Any]:
        """Serialize JSON-safe configuration fields for the .nnviz manifest."""
        return {
            "mode": self.mode,
            "every_n_steps": self.every_n_steps,
            "every_epoch": self.every_epoch,
            "max_param_exact": self.max_param_exact,
            "ring_buffer_size": self.ring_buffer_size,
            "max_feature_maps": self.max_feature_maps,
            "compress_level": self.compress_level,
            "max_sample_elements": self.max_sample_elements,
            "histogram_bins": self.histogram_bins,
            "save_checkpoint_in_step": self.save_checkpoint_in_step,
            "max_checkpoint_params": self.max_checkpoint_params,
        }
