"""Binary .nnviz v1 container format encoder and decoder.

Format layout (all multi-byte integers little-endian):

1. File header (16 bytes):
   - magic: ``b"NNVZ"`` (4B)
   - version: ``u16`` (1)
   - flags: ``u16`` (0)
   - meta_len: ``u32``
   - reserved: ``u32`` (0)

2. Meta manifest (``meta_len`` bytes):
   - UTF-8 JSON object containing ``format_version``, ``run_name``,
     ``model_name``, ``created_at``, ``total_params``, ``config``, ``graph``,
     ``classes``, ``sample_images``.

3. Step chunks (repeated):
   - magic: ``b"STEP"`` (4B)
   - step_index: ``u32``
   - epoch: ``u32``
   - compressed_len: ``u32``
   - uncompressed_len: ``u32``
   - payload: ``zlib.compress(step_payload, level)``

4. Uncompressed step payload:
   - meta_json_len: ``u32``
   - UTF-8 JSON header (space-padded to 4-byte boundary so blob region starts
     on a 4-byte aligned offset)
   - raw little-endian binary blobs (each aligned to 4-byte boundary)

5. Trailing index at EOF:
   - magic: ``b"INDX"`` (4B)
   - count: ``u32``
   - count entries of ``(step_index: u32, epoch: u32, offset: u64, byte_len: u32)``
   - index_offset: ``u64`` (byte offset of ``b"INDX"`` from file start)
   - magic: ``b"END!"`` (4B)
"""

from __future__ import annotations

import json
import struct
import zlib
from dataclasses import dataclass
from typing import Any, BinaryIO, Optional

import numpy as np

HEADER_MAGIC = b"NNVZ"
STEP_MAGIC = b"STEP"
INDEX_MAGIC = b"INDX"
END_MAGIC = b"END!"
FORMAT_VERSION = 1
HEADER_FLAGS = 0

HEADER_STRUCT = struct.Struct("<4sHHII")  # 16 bytes
STEP_HEADER_STRUCT = struct.Struct("<4sIIII")  # 20 bytes
INDEX_HEADER_STRUCT = struct.Struct("<4sI")  # 8 bytes
INDEX_ENTRY_STRUCT = struct.Struct("<IIQI")  # 20 bytes
FOOTER_STRUCT = struct.Struct("<Q4s")  # 12 bytes
PAYLOAD_META_LEN_STRUCT = struct.Struct("<I")  # 4 bytes

DTYPE_TO_NP: dict[str, np.dtype] = {
    "f16": np.dtype("<f2"),
    "f32": np.dtype("<f4"),
    "u32": np.dtype("<u4"),
}

NP_TO_DTYPE_NAME: dict[np.dtype, str] = {
    np.dtype("float16"): "f16",
    np.dtype("<f2"): "f16",
    np.dtype("float32"): "f32",
    np.dtype("<f4"): "f32",
    np.dtype("uint32"): "u32",
    np.dtype("<u4"): "u32",
}


@dataclass(frozen=True)
class IndexEntry:
    """One step chunk entry in the trailing .nnviz index."""

    step_index: int
    epoch: int
    offset: int
    byte_len: int

    def to_dict(self) -> dict[str, int]:
        return {
            "step_index": self.step_index,
            "epoch": self.epoch,
            "offset": self.offset,
            "byte_len": self.byte_len,
        }


def encode_file_header(meta: dict[str, Any]) -> tuple[bytes, bytes]:
    """Encode the 16-byte header and UTF-8 JSON manifest bytes."""
    manifest = dict(meta)
    manifest.setdefault("format_version", FORMAT_VERSION)
    meta_bytes = json.dumps(manifest, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    header = HEADER_STRUCT.pack(HEADER_MAGIC, FORMAT_VERSION, HEADER_FLAGS, len(meta_bytes), 0)
    return header, meta_bytes


def decode_file_header(header_bytes: bytes) -> tuple[int, int, int, int]:
    """Decode the 16-byte header into ``(version, flags, meta_len, reserved)``."""
    if len(header_bytes) != HEADER_STRUCT.size:
        raise ValueError(f"Expected {HEADER_STRUCT.size}-byte header, got {len(header_bytes)}")
    magic, version, flags, meta_len, reserved = HEADER_STRUCT.unpack(header_bytes)
    if magic != HEADER_MAGIC:
        raise ValueError(f"Invalid .nnviz header magic: {magic!r}")
    if version != FORMAT_VERSION:
        raise ValueError(f"Unsupported .nnviz version: {version}")
    return version, flags, meta_len, reserved


def normalize_blob_array(arr: np.ndarray, dtype_name: Optional[str] = None) -> tuple[np.ndarray, str]:
    """Convert an array to a contiguous little-endian numpy array with v1 dtype."""
    arr = np.asarray(arr)
    if dtype_name is None:
        if arr.dtype == np.float16:
            dtype_name = "f16"
        elif arr.dtype == np.uint32:
            dtype_name = "u32"
        elif np.issubdtype(arr.dtype, np.integer) and arr.dtype != np.bool_:
            dtype_name = "u32"
        else:
            dtype_name = "f32"
    if dtype_name not in DTYPE_TO_NP:
        raise ValueError(f"Unsupported blob dtype {dtype_name!r}; expected one of {tuple(DTYPE_TO_NP)}")
    np_dtype = DTYPE_TO_NP[dtype_name]
    out = np.ascontiguousarray(arr, dtype=np_dtype)
    return out, dtype_name


class BlobPacker:
    """Packs binary blobs with 4-byte alignment and tracks metadata descriptors."""

    def __init__(self) -> None:
        self._buf = bytearray()

    def add(self, array: np.ndarray, dtype: Optional[str] = None) -> dict[str, Any]:
        arr, dtype_name = normalize_blob_array(array, dtype)
        # Keep every blob 4-byte aligned for safe typed-array views in JS & Python
        pad = (-len(self._buf)) & 3
        if pad:
            self._buf.extend(b"\x00" * pad)
        offset = len(self._buf)
        raw = arr.tobytes()
        self._buf.extend(raw)
        return {
            "offset": offset,
            "len": len(raw),
            "dtype": dtype_name,
            "shape": [int(d) for d in arr.shape],
        }

    def to_bytes(self) -> bytes:
        return bytes(self._buf)


def encode_step_payload(step_meta: dict[str, Any], blobs_bytes: bytes = b"") -> bytes:
    """Encode an uncompressed step payload: ``u32 json_len + padded json + blobs``.

    ``meta_json_len`` includes any trailing ASCII space padding added to make
    the start of ``blobs_bytes`` 4-byte aligned relative to payload byte 0.
    """
    raw_json = json.dumps(step_meta, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    pad = (-len(raw_json)) & 3
    if pad:
        raw_json += b" " * pad
    meta_len_bytes = PAYLOAD_META_LEN_STRUCT.pack(len(raw_json))
    if not blobs_bytes:
        return meta_len_bytes + raw_json
    return meta_len_bytes + raw_json + blobs_bytes


def decode_step_payload(payload: bytes | memoryview) -> dict[str, Any]:
    """Decode an uncompressed step payload into metadata + numpy array blobs."""
    mv = memoryview(payload)
    if len(mv) < PAYLOAD_META_LEN_STRUCT.size:
        raise ValueError("Step payload too short for meta_json_len")
    (meta_len,) = PAYLOAD_META_LEN_STRUCT.unpack_from(mv, 0)
    blobs_start = PAYLOAD_META_LEN_STRUCT.size + meta_len
    if blobs_start > len(mv):
        raise ValueError(f"Step payload truncated: need {blobs_start} bytes, got {len(mv)}")

    meta_bytes = bytes(mv[PAYLOAD_META_LEN_STRUCT.size : blobs_start])
    header = json.loads(meta_bytes.decode("utf-8"))
    blobs_mv = mv[blobs_start:]

    nodes_out: dict[str, Any] = {}
    for node_id, node_entry in header.get("nodes", {}).items():
        node_copy = dict(node_entry)
        raw_blobs = node_entry.get("blobs") or {}
        decoded_blobs: dict[str, np.ndarray] = {}
        for name, desc in raw_blobs.items():
            offset = int(desc["offset"])
            length = int(desc["len"])
            dtype_name = desc["dtype"]
            shape = tuple(int(s) for s in desc.get("shape", ()))
            np_dtype = DTYPE_TO_NP[dtype_name]
            chunk = blobs_mv[offset : offset + length]
            if len(chunk) != length:
                raise ValueError(f"Blob {node_id}.{name} truncated: expected {length}, got {len(chunk)}")
            arr = np.frombuffer(chunk, dtype=np_dtype)
            if shape:
                arr = arr.reshape(shape)
            decoded_blobs[name] = arr.copy()
        node_copy["blobs"] = decoded_blobs
        node_copy["blob_meta"] = raw_blobs
        nodes_out[node_id] = node_copy

    header["nodes"] = nodes_out
    return header


def encode_step_chunk(
    step_index: int,
    epoch: int,
    payload: bytes,
    compress_level: int = 1,
) -> bytes:
    """Wrap an uncompressed step payload in a zlib-compressed ``STEP`` chunk."""
    compressed = zlib.compress(payload, level=compress_level)
    chunk_header = STEP_HEADER_STRUCT.pack(
        STEP_MAGIC,
        int(step_index) & 0xFFFFFFFF,
        int(epoch) & 0xFFFFFFFF,
        len(compressed),
        len(payload),
    )
    return chunk_header + compressed


def encode_index(entries: list[IndexEntry], index_offset: int) -> bytes:
    """Encode the trailing ``INDX ... END!`` block."""
    parts = [INDEX_HEADER_STRUCT.pack(INDEX_MAGIC, len(entries))]
    for entry in entries:
        parts.append(
            INDEX_ENTRY_STRUCT.pack(
                int(entry.step_index) & 0xFFFFFFFF,
                int(entry.epoch) & 0xFFFFFFFF,
                int(entry.offset),
                int(entry.byte_len) & 0xFFFFFFFF,
            )
        )
    parts.append(FOOTER_STRUCT.pack(int(index_offset), END_MAGIC))
    return b"".join(parts)


def read_index_from_file(fp: BinaryIO, file_size: int) -> Optional[list[IndexEntry]]:
    """Attempt to read the trailing index at EOF. Returns None if not finalized."""
    if file_size < FOOTER_STRUCT.size + HEADER_STRUCT.size:
        return None
    fp.seek(file_size - FOOTER_STRUCT.size)
    index_offset, end_magic = FOOTER_STRUCT.unpack(fp.read(FOOTER_STRUCT.size))
    if end_magic != END_MAGIC:
        return None
    if index_offset < HEADER_STRUCT.size or index_offset + INDEX_HEADER_STRUCT.size + FOOTER_STRUCT.size > file_size:
        return None

    fp.seek(index_offset)
    hdr = fp.read(INDEX_HEADER_STRUCT.size)
    if len(hdr) != INDEX_HEADER_STRUCT.size:
        return None
    magic, count = INDEX_HEADER_STRUCT.unpack(hdr)
    if magic != INDEX_MAGIC:
        return None
    expected_end = index_offset + INDEX_HEADER_STRUCT.size + count * INDEX_ENTRY_STRUCT.size + FOOTER_STRUCT.size
    if expected_end != file_size:
        return None

    raw_entries = fp.read(count * INDEX_ENTRY_STRUCT.size)
    if len(raw_entries) != count * INDEX_ENTRY_STRUCT.size:
        return None
    entries: list[IndexEntry] = []
    for i in range(count):
        step_idx, epoch, offset, byte_len = INDEX_ENTRY_STRUCT.unpack_from(
            raw_entries, i * INDEX_ENTRY_STRUCT.size
        )
        entries.append(IndexEntry(step_index=step_idx, epoch=epoch, offset=offset, byte_len=byte_len))
    return entries


def scan_chunks(fp: BinaryIO, start_offset: int, file_size: int) -> list[IndexEntry]:
    """Scan a live/unfinalized .nnviz file sequentially to build an index."""
    entries: list[IndexEntry] = []
    offset = start_offset
    while offset + STEP_HEADER_STRUCT.size <= file_size:
        fp.seek(offset)
        raw_hdr = fp.read(STEP_HEADER_STRUCT.size)
        if len(raw_hdr) < STEP_HEADER_STRUCT.size:
            break
        magic, step_idx, epoch, comp_len, _uncomp_len = STEP_HEADER_STRUCT.unpack(raw_hdr)
        if magic != STEP_MAGIC:
            break
        total_len = STEP_HEADER_STRUCT.size + comp_len
        if offset + total_len > file_size:
            # Partial chunk currently being written
            break
        entries.append(IndexEntry(step_index=step_idx, epoch=epoch, offset=offset, byte_len=total_len))
        offset += total_len
    return entries
