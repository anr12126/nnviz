# `.nnviz` v1 Binary Format Specification

All multi-byte integer fields are **little-endian (LE)**.

## File Layout

```text
┌───────────────────────────┐
│ File Header (16 bytes)    │
├───────────────────────────┤
│ Meta Manifest (UTF-8 JSON)│
├───────────────────────────┤
│ STEP Chunk 0 (zlib)       │
├───────────────────────────┤
│ STEP Chunk 1 (zlib)       │
├───────────────────────────┤
│ ...                       │
├───────────────────────────┤
│ Trailing Index (INDX)     │
└───────────────────────────┘
```

## 1. File Header (16 bytes)

| Offset | Size | Type | Value / Description |
|--------|------|------|---------------------|
| 0 | 4 | bytes | Magic: `b"NNVZ"` |
| 4 | 2 | `u16` | Format version: `1` |
| 6 | 2 | `u16` | Flags: `0` (reserved) |
| 8 | 4 | `u32` | `meta_len`: byte length of the UTF-8 JSON manifest |
| 12 | 4 | `u32` | Reserved: `0` |

## 2. Meta Manifest (`meta_len` bytes)

UTF-8 JSON object immediately following the 16-byte header:

```json
{
  "format_version": 1,
  "run_name": "hw12_cnn",
  "model_name": "Sequential",
  "created_at": "2026-12-27T14:00:00Z",
  "total_params": 21900,
  "config": { ... },
  "graph": { "nodes": [...], "edges": [...], "bounds": {...}, "tracer_mode": "fx" },
  "classes": ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"],
  "sample_images": [...]
}
```

## 3. Step Chunks (repeated)

Each recorded step is stored as an independently compressed chunk:

| Field | Size | Type | Description |
|-------|------|------|-------------|
| Magic | 4 | bytes | `b"STEP"` |
| `step_index` | 4 | `u32` | Monotonic training step index |
| `epoch` | 4 | `u32` | Epoch number |
| `compressed_len` | 4 | `u32` | Byte length of zlib-compressed payload |
| `uncompressed_len` | 4 | `u32` | Byte length of uncompressed payload |
| Payload | `compressed_len` | bytes | `zlib.compress(uncompressed_payload)` |

### Uncompressed Step Payload

Used identically on disk (after zlib decompression), in `GET /api/run/{id}/step/{step}`, and in live WebSocket frames (after the `b"LIVE"` prefix):

| Field | Size | Type | Description |
|-------|------|------|-------------|
| `meta_json_len` | 4 | `u32` | Byte length of the padded JSON header |
| JSON header | `meta_json_len` | UTF-8 | JSON metadata padded with ASCII spaces (`0x20`) to a **4-byte boundary** |
| Blob region | remaining | bytes | Contiguous raw little-endian typed arrays |

Step JSON header schema:

```json
{
  "step": 40,
  "epoch": 1,
  "loss": 0.2412,
  "train_acc": 0.931,
  "val_acc": 0.945,
  "lr": 0.001,
  "timestamp_ms": 1735308000000,
  "dropped_frames": 0,
  "nodes": {
    "<node_id>": {
      "w_stats": { "min": -0.3, "max": 0.3, "mean": 0.0, "std": 0.08, "l2": 2.4, "zero_frac": 0.0 },
      "g_stats": { ... },
      "a_stats": { ... },
      "dead_relu_pct": 4.2,
      "opt_stats": { "lr": 0.001, "m_norm": 0.12, "v_norm": 0.04, "update_ratio": 0.002 },
      "blobs": {
        "weights": { "offset": 0, "len": 1600, "dtype": "f16", "shape": [32, 1, 5, 5] },
        "w_hist": { "offset": 1600, "len": 256, "dtype": "u32", "shape": [64] }
      }
    }
  }
}
```

- Every blob `offset` is measured from the **start of the blob region** (i.e., `4 + meta_json_len`).
- Supported blob `dtype` values: `"f16"` (IEEE 754 binary16), `"f32"` (IEEE 754 binary32), `"u32"` (unsigned 32-bit integer, used for 64-bin histograms).

## 4. Trailing Index (`INDX`)

Written when the recording is finalized so readers can seek directly to any step in O(1):

| Field | Size | Type | Description |
|-------|------|------|-------------|
| Magic | 4 | bytes | `b"INDX"` |
| `count` | 4 | `u32` | Number of indexed step entries |
| Entries | `count × 20` | structs | Each entry: `(step_index:u32, epoch:u32, offset:u64, byte_len:u32)` |
| `index_offset` | 8 | `u64` | Absolute file byte offset where `b"INDX"` begins |
| Sentinel | 4 | bytes | `b"END!"` |

To locate the index, seek to `EOF - 12`, read `index_offset:u64` and verify the trailing 4 bytes equal `b"END!"`, then seek to `index_offset` and verify `b"INDX"`.

If a file is opened while still being written (missing `END!`), `RunReader` scans `STEP` chunk headers sequentially from `16 + meta_len`.

## 5. WebSocket Live Frame Framing

Binary WebSocket frames (`opcode = 0x2`) on `GET /ws/live` carry a 4-byte ASCII prefix:

| Prefix | Payload | When Sent |
|--------|---------|-----------|
| `b"META"` | UTF-8 JSON manifest | Immediately on client connect |
| `b"LIVE"` | Uncompressed step payload bytes | On every captured step during live training |
