"""Background daemon writer thread encoding snapshots to .nnviz v1."""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from nnviz.config import CaptureConfig
from nnviz.storage.format import (
    BlobPacker,
    IndexEntry,
    encode_file_header,
    encode_index,
    encode_step_chunk,
    encode_step_payload,
)
from nnviz.storage.probe import CHECKPOINT_NODE_ID

from .adaptive import encode_tensor_record
from .ring_buffer import RingBuffer

logger = logging.getLogger(__name__)


@dataclass
class StepSnapshot:
    """Raw detached CPU snapshot pushed onto the ring buffer by the training thread."""

    step: int
    epoch: int
    loss: Optional[float]
    train_acc: Optional[float]
    val_acc: Optional[float]
    lr: Optional[float]
    timestamp_ms: int
    dropped_frames: int
    total_params: int
    modules: dict[str, dict[str, Any]] = field(default_factory=dict)
    checkpoint_state: Optional[dict[str, np.ndarray]] = None
    checkpoint_path: Optional[str] = None
    extra: Optional[dict[str, Any]] = None


def encode_snapshot_payload(snapshot: StepSnapshot, config: CaptureConfig) -> bytes:
    """Encode a ``StepSnapshot`` into an uncompressed ``.nnviz`` v1 step payload."""
    packer = BlobPacker()
    nodes_meta: dict[str, Any] = {}

    for node_id, data in snapshot.modules.items():
        node_entry: dict[str, Any] = {
            "module_name": data.get("module_name", node_id),
            "w_stats": None,
            "g_stats": None,
            "a_stats": None,
            "dead_relu_pct": data.get("dead_relu_pct"),
            "opt_stats": data.get("opt_stats"),
            "blobs": {},
        }
        blobs_desc = node_entry["blobs"]

        weight_arr = data.get("weight")
        if weight_arr is not None:
            w_stats, w_blob, w_hist = encode_tensor_record(weight_arr, snapshot.total_params, config)
            node_entry["w_stats"] = w_stats
            blobs_desc["w_hist"] = packer.add(w_hist, dtype="u32")
            if w_blob is not None:
                if w_stats.get("exact"):
                    # Keep original shape for exact matrix/kernel rendering
                    blobs_desc["weight"] = packer.add(w_blob.reshape(weight_arr.shape), dtype="f16")
                else:
                    blobs_desc["weight_sample"] = packer.add(w_blob, dtype="f16")

        bias_arr = data.get("bias")
        if bias_arr is not None and config.mode != "stats":
            if config.mode == "full" or snapshot.total_params <= config.max_param_exact:
                blobs_desc["bias"] = packer.add(np.asarray(bias_arr, dtype=np.float16), dtype="f16")

        grad_arr = data.get("grad")
        if grad_arr is None:
            grad_arr = data.get("output_grad")
        if grad_arr is not None:
            g_stats, g_blob, g_hist = encode_tensor_record(grad_arr, snapshot.total_params, config)
            node_entry["g_stats"] = g_stats
            blobs_desc["g_hist"] = packer.add(g_hist, dtype="u32")
            if g_blob is not None:
                if g_stats.get("exact"):
                    blobs_desc["grad"] = packer.add(g_blob.reshape(grad_arr.shape), dtype="f16")
                else:
                    blobs_desc["grad_sample"] = packer.add(g_blob, dtype="f16")

        act_arr = data.get("activation")
        if act_arr is not None:
            a_stats, a_blob, a_hist = encode_tensor_record(act_arr, snapshot.total_params, config)
            node_entry["a_stats"] = a_stats
            blobs_desc["a_hist"] = packer.add(a_hist, dtype="u32")
            if a_blob is not None:
                if act_arr.ndim == 3:
                    # Spatial feature map slice (C, H, W) capped in hooks
                    blobs_desc["act"] = packer.add(np.asarray(act_arr, dtype=np.float16), dtype="f16")
                elif a_stats.get("exact"):
                    blobs_desc["act"] = packer.add(a_blob.reshape(act_arr.shape), dtype="f16")
                else:
                    blobs_desc["act_sample"] = packer.add(a_blob, dtype="f16")

        nodes_meta[node_id] = node_entry

    # Inline weight checkpoint (for instant step restoration in probe.py)
    if snapshot.checkpoint_state or snapshot.checkpoint_path:
        ckpt_blobs: dict[str, Any] = {}
        key_map: dict[str, str] = {}
        if snapshot.checkpoint_state:
            for sd_key, arr in snapshot.checkpoint_state.items():
                ckpt_blobs[sd_key] = packer.add(arr, dtype="f16")
                key_map[sd_key] = sd_key
        ckpt_meta: dict[str, Any] = {
            "blobs": ckpt_blobs,
            "key_map": key_map,
        }
        if snapshot.checkpoint_path:
            ckpt_meta["checkpoint_path"] = snapshot.checkpoint_path
        nodes_meta[CHECKPOINT_NODE_ID] = ckpt_meta

    step_meta: dict[str, Any] = {
        "step": int(snapshot.step),
        "epoch": int(snapshot.epoch),
        "loss": snapshot.loss,
        "train_acc": snapshot.train_acc,
        "val_acc": snapshot.val_acc,
        "lr": snapshot.lr,
        "timestamp_ms": int(snapshot.timestamp_ms),
        "dropped_frames": int(snapshot.dropped_frames),
        "nodes": nodes_meta,
    }
    if snapshot.extra:
        step_meta["extra"] = snapshot.extra

    return encode_step_payload(step_meta, packer.to_bytes())


class AsyncWriter:
    """Background daemon writer draining a ``RingBuffer`` to ``.nnviz`` and/or WS callback."""

    def __init__(
        self,
        log_path: Optional[str | os.PathLike[str]],
        manifest: dict[str, Any],
        config: CaptureConfig,
        live_callback: Optional[Callable[[bytes], Any]] = None,
    ) -> None:
        self.log_path = Path(log_path) if log_path is not None else None
        self.manifest = manifest
        self.config = config
        self.live_callback = live_callback or config.live_callback
        self.buffer: RingBuffer[StepSnapshot] = RingBuffer(maxlen=config.ring_buffer_size)

        self._entries: list[IndexEntry] = []
        self._fp = None
        self._offset = 0
        self._closed = False
        self._written_count = 0
        self._error: Optional[BaseException] = None

        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._fp = self.log_path.open("wb")
            header, meta_bytes = encode_file_header(manifest)
            self._fp.write(header)
            self._fp.write(meta_bytes)
            self._fp.flush()
            self._offset = len(header) + len(meta_bytes)

        self._thread = threading.Thread(
            target=self._run_loop,
            name="nnviz-async-writer",
            daemon=True,
        )
        self._thread.start()

    @property
    def dropped_count(self) -> int:
        return self.buffer.dropped_count

    @property
    def written_count(self) -> int:
        return self._written_count

    @property
    def error(self) -> Optional[BaseException]:
        return self._error

    def submit(self, snapshot: StepSnapshot) -> bool:
        """Non-blocking submit to the background writer. Returns True if an old frame was dropped."""
        return self.buffer.put_nowait(snapshot)

    def _run_loop(self) -> None:
        try:
            while True:
                item = self.buffer.get(timeout=0.05)
                if item is None:
                    if self.buffer.closed and len(self.buffer) == 0:
                        break
                    continue
                self._process_one(item)
        except BaseException as exc:  # pragma: no cover - defensive logging
            self._error = exc
            logger.exception("nnviz AsyncWriter error: %s", exc)

    def _process_one(self, snapshot: StepSnapshot) -> None:
        payload = encode_snapshot_payload(snapshot, self.config)

        if self._fp is not None:
            chunk = encode_step_chunk(
                step_index=snapshot.step,
                epoch=snapshot.epoch,
                payload=payload,
                compress_level=self.config.compress_level,
            )
            chunk_offset = self._offset
            self._fp.write(chunk)
            self._fp.flush()
            self._offset += len(chunk)
            self._entries.append(
                IndexEntry(
                    step_index=int(snapshot.step),
                    epoch=int(snapshot.epoch),
                    offset=chunk_offset,
                    byte_len=len(chunk),
                )
            )

        if self.live_callback is not None:
            try:
                self.live_callback(payload)
            except Exception as exc:  # pragma: no cover - callback isolation
                logger.warning("nnviz live_callback raised: %s", exc)

        self._written_count += 1

    def flush_and_close(self, timeout: float = 10.0) -> None:
        """Drain queued snapshots, write trailing ``INDX ... END!``, and close file."""
        if self._closed:
            return
        self._closed = True
        self.buffer.close()
        self._thread.join(timeout=timeout)

        if self._fp is not None:
            try:
                index_bytes = encode_index(self._entries, self._offset)
                self._fp.write(index_bytes)
                self._fp.flush()
            finally:
                self._fp.close()
                self._fp = None
