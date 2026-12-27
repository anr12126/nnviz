"""Non-blocking capture pipeline for nnviz."""

from .adaptive import (
    compute_histogram,
    compute_stats,
    encode_tensor_record,
    should_capture_exact,
    strided_sample,
)
from .hooks import HookManager
from .optimizer_probe import probe_optimizer
from .ring_buffer import RingBuffer
from .watcher import Watcher, watch
from .writer import AsyncWriter, StepSnapshot, encode_snapshot_payload

__all__ = [
    "AsyncWriter",
    "HookManager",
    "RingBuffer",
    "StepSnapshot",
    "Watcher",
    "compute_histogram",
    "compute_stats",
    "encode_snapshot_payload",
    "encode_tensor_record",
    "probe_optimizer",
    "should_capture_exact",
    "strided_sample",
    "watch",
]
