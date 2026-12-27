"""Random-access reader for .nnviz v1 recordings."""

from __future__ import annotations

import json
import mmap
import os
import zlib
from pathlib import Path
from typing import Any, Optional

from .format import (
    HEADER_STRUCT,
    STEP_HEADER_STRUCT,
    STEP_MAGIC,
    IndexEntry,
    decode_file_header,
    decode_step_payload,
    read_index_from_file,
    scan_chunks,
)


class RunReader:
    """Random-access reader for a ``.nnviz`` v1 recording file.

    Uses the trailing ``INDX`` table for O(1) seek/mmap access to any step,
    falling back gracefully to a sequential chunk scan if a file is still being
    written (live recording not yet finalized).
    """

    def __init__(self, path: str | os.PathLike[str], use_mmap: bool = True) -> None:
        self.path = Path(path)
        self._fp = self.path.open("rb")
        self._use_mmap = use_mmap
        self._mmap: Optional[mmap.mmap] = None
        self._file_size = os.fstat(self._fp.fileno()).st_size

        # Parse file header + JSON manifest
        raw_hdr = self._fp.read(HEADER_STRUCT.size)
        self.version, self.flags, meta_len, _reserved = decode_file_header(raw_hdr)
        self._data_start = HEADER_STRUCT.size + meta_len
        meta_bytes = self._fp.read(meta_len)
        if len(meta_bytes) != meta_len:
            self.close()
            raise ValueError(f"Truncated .nnviz manifest: expected {meta_len}, got {len(meta_bytes)}")
        self._meta: dict[str, Any] = json.loads(meta_bytes.decode("utf-8"))

        # Load trailing index, or fall back to sequential scan for live files
        entries = read_index_from_file(self._fp, self._file_size)
        if entries is None:
            self._finalized = False
            entries = scan_chunks(self._fp, self._data_start, self._file_size)
        else:
            self._finalized = True

        self._index: list[IndexEntry] = entries
        self._by_step: dict[int, IndexEntry] = {e.step_index: e for e in entries}

        if self._use_mmap and self._file_size > 0:
            try:
                self._mmap = mmap.mmap(self._fp.fileno(), 0, access=mmap.ACCESS_READ)
            except (OSError, ValueError):
                self._mmap = None

        self._timeline_cache: Optional[list[dict[str, Any]]] = None

    @property
    def meta(self) -> dict[str, Any]:
        """Return the parsed JSON manifest dictionary."""
        return self._meta

    @property
    def index(self) -> list[IndexEntry]:
        """Return the list of ``IndexEntry`` records in file order."""
        return list(self._index)

    @property
    def finalized(self) -> bool:
        """True if the file had a valid trailing ``INDX ... END!`` table."""
        return self._finalized

    def step_indices(self) -> list[int]:
        """Return all recorded step indices in order."""
        return [e.step_index for e in self._index]

    def __len__(self) -> int:
        return len(self._index)

    def __contains__(self, step_index: int) -> bool:
        return step_index in self._by_step

    def refresh(self) -> None:
        """Re-read file size and index (useful when tailing a live recording)."""
        self._file_size = os.fstat(self._fp.fileno()).st_size
        if self._mmap is not None:
            self._mmap.close()
            self._mmap = None
        entries = read_index_from_file(self._fp, self._file_size)
        if entries is None:
            self._finalized = False
            entries = scan_chunks(self._fp, self._data_start, self._file_size)
        else:
            self._finalized = True
        self._index = entries
        self._by_step = {e.step_index: e for e in entries}
        self._timeline_cache = None
        if self._use_mmap and self._file_size > 0:
            try:
                self._mmap = mmap.mmap(self._fp.fileno(), 0, access=mmap.ACCESS_READ)
            except (OSError, ValueError):
                self._mmap = None

    def read_step_bytes(self, step_index: int) -> bytes:
        """Return the raw uncompressed step payload bytes for ``step_index``."""
        entry = self._by_step.get(step_index)
        if entry is None:
            raise KeyError(f"Step {step_index} not found in {self.path}")

        start = entry.offset
        end = start + entry.byte_len
        if self._mmap is not None and end <= len(self._mmap):
            chunk = self._mmap[start:end]
        else:
            self._fp.seek(start)
            chunk = self._fp.read(entry.byte_len)

        if len(chunk) < STEP_HEADER_STRUCT.size:
            raise ValueError(f"Step chunk {step_index} truncated")
        magic, _sidx, _epoch, comp_len, uncomp_len = STEP_HEADER_STRUCT.unpack_from(chunk, 0)
        if magic != STEP_MAGIC:
            raise ValueError(f"Invalid step chunk magic at offset {start}: {magic!r}")
        comp_data = chunk[STEP_HEADER_STRUCT.size : STEP_HEADER_STRUCT.size + comp_len]
        payload = zlib.decompress(comp_data)
        if len(payload) != uncomp_len:
            raise ValueError(
                f"Decompressed step {step_index} length mismatch: expected {uncomp_len}, got {len(payload)}"
            )
        return payload

    def read_step(self, step_index: int) -> dict[str, Any]:
        """Decode and return the full step dict including numpy blobs."""
        payload = self.read_step_bytes(step_index)
        return decode_step_payload(payload)

    def read_step_header(self, step_index: int) -> dict[str, Any]:
        """Decode only the JSON header of a step (without copying binary blobs)."""
        payload = self.read_step_bytes(step_index)
        if len(payload) < 4:
            raise ValueError(f"Step {step_index} payload too short")
        meta_len = int.from_bytes(payload[:4], "little")
        return json.loads(payload[4 : 4 + meta_len].decode("utf-8"))

    def timeline(self) -> list[dict[str, Any]]:
        """Return compact summary metrics for every recorded step."""
        if self._timeline_cache is not None:
            return list(self._timeline_cache)
        items: list[dict[str, Any]] = []
        for entry in self._index:
            hdr = self.read_step_header(entry.step_index)
            items.append(
                {
                    "step": hdr.get("step", entry.step_index),
                    "epoch": hdr.get("epoch", entry.epoch),
                    "loss": hdr.get("loss"),
                    "train_acc": hdr.get("train_acc"),
                    "val_acc": hdr.get("val_acc"),
                    "lr": hdr.get("lr"),
                    "timestamp_ms": hdr.get("timestamp_ms"),
                    "dropped_frames": hdr.get("dropped_frames", 0),
                }
            )
        self._timeline_cache = items
        return list(items)

    def close(self) -> None:
        if self._mmap is not None:
            try:
                self._mmap.close()
            except Exception:
                pass
            self._mmap = None
        if not self._fp.closed:
            self._fp.close()

    def __enter__(self) -> "RunReader":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
