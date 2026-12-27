# Architecture

`nnviz` is designed as a zero-build, local-first visualizer with strict separation between the hot PyTorch training thread, binary storage, HTTP/WebSocket transport, and browser rendering engine.

```text
PyTorch Training Loop
        │
        ▼ (forward/backward hooks, non-blocking put_nowait)
  Bounded Ring Buffer (drop-oldest backpressure)
        │
        ▼ (background daemon thread)
  Adaptive Encoder (f16 exact or strided + 64-bin histograms + stats)
        │
        ├──► .nnviz v1 File Writer (zlib STEP chunks + trailing INDX)
        └──► Optional Live Callback ──► WSHub (RFC 6455 binary frames)
                                                │
Random-Access RunReader (seek/mmap) ◄───────────┘
        │
        ▼ (pure-stdlib asyncio HTTP/1.1 + WS server)
  Browser Frontend (ES modules, zero build step)
        ├── WebGL2 accelerated weight/feature heatmaps
        └── DPR-scaled Canvas2D DAG, histograms, tooltips, & panels
```

## 1. Graph Tracing & Layout (`nnviz/graph/`)

- **`ir.py`**: Defines `TensorShape`, `NodeIR`, `EdgeIR`, and `GraphIR` dataclasses with `.to_dict()` JSON serialization. Nodes carry semantic tags (`op_kind`, `is_activation`, `is_head`, `is_conv`, `is_linear`, `is_norm`, `is_pool`, `is_merge`), parameter counts, and tensor shapes. Edges are classified as `flow`, `branch`, `concat`, or `skip`.
- **`tracer.py`**: Uses `torch.fx.symbolic_trace` as the primary tracer so arbitrary DAGs—sequential networks, residual skip-adds (`x + f(x)`), and parallel split/concat blocks (`torch.cat([...], dim=1)`)—are captured faithfully. When FX fails due to dynamic Python control flow, it automatically falls back to an eager hook-based lineage tracer that tracks tensor identity across module forward calls. Tensor shapes are propagated with a real `torch.no_grad()` forward pass using `sample_input`.
- **`layout.py`**: Implements a deterministic Sugiyama-inspired left-to-right layered DAG layout. Nodes receive drafting-table proportions sized by op kind, parallel branches are assigned non-overlapping horizontal lanes, and edges receive waypoint arrays (`points`) that route skip-add arcs cleanly above or below intermediate layers.

## 2. Non-Blocking Capture Pipeline (`nnviz/capture/`)

- **`ring_buffer.py`**: A bounded, thread-safe ring buffer. The training thread calls `put_nowait()`. If the background writer falls behind, the oldest queued frame is dropped and an atomic `dropped_count` counter is incremented. Training steps never wait on disk I/O or zlib compression.
- **`adaptive.py`**: Balances fidelity against file size:
  - In `adaptive` mode, models or layers within `max_param_exact` (default `500,000`) record exact `float16` blobs.
  - Larger layers store a deterministic strided sample, a 64-bin `u32` histogram, and summary statistics (`min`, `max`, `mean`, `std`, `l2`, `zero_frac`).
  - `full` forces exact `float16` snapshots; `stats` omits raw weight/activation arrays.
- **`hooks.py` & `optimizer_probe.py`**: Forward hooks collect activation statistics, dead-ReLU percentage, and spatial feature maps (capped by `max_feature_maps`). Backward hooks collect gradient statistics and histograms. The optimizer probe reads learning rate, Adam first/second moment norms (`m`, `v`), and update-to-weight ratios.
- **`writer.py` & `watcher.py`**: A background daemon thread drains the ring buffer, encodes each step payload, writes compressed `STEP` chunks to disk, and optionally invokes `live_callback(payload_bytes)` for real-time WebSocket streaming. On context exit, the writer flushes queued frames and appends the trailing `INDX` table.

## 3. Random-Access Storage & Probe (`nnviz/storage/`)

- **`format.py`**: Shared constants and binary packing/unpacking helpers for `.nnviz` v1.
- **`reader.py`**: `RunReader` opens `.nnviz` files using the trailing `INDX` table for O(1) seek/mmap access to any recorded step without reading the full file. If a live file has not been finalized yet, it gracefully falls back to scanning `STEP` chunk headers sequentially.
- **`probe.py`**: Restores weights from a recorded step snapshot into a model, runs a forward pass on a supplied input tensor (e.g., a 28×28 drawn digit), and computes Grad-CAM saliency on the last `Conv2d` layer (or input-gradient saliency if no convolution exists).

## 4. Zero-Dependency Server (`nnviz/server/`)

Built entirely on Python's stdlib `asyncio`:

- **`ws.py`**: Implements the RFC 6455 handshake (SHA-1 + base64 `Sec-WebSocket-Accept`), masked client frames, ping/pong, close handling, and binary broadcast (`0x2` opcode) via `WSHub`.
- **`http_server.py` & `app.py`**: Serves static assets from `nnviz/web/` with strict path-traversal protection and CORS headers, alongside the REST API:
  - `GET /api/runs`
  - `GET /api/run/{id}/meta`
  - `GET /api/run/{id}/step/{step}`
  - `POST /api/run/{id}/step/{step}/probe`
  - `GET /api/health`
  - `GET /ws/live`

## 5. Zero-Build Frontend (`nnviz/web/`)

Pure modern ES modules with no bundler or transpiler:

- **`protocol.js`**: Decodes 4-byte-aligned step payloads and converts `float16` blobs into `Float32Array` buffers in the browser.
- **`transport.js`**: Abstracts REST random-access fetches and live WebSocket frame streaming.
- **`camera.js`**: Spring-damped pan/zoom camera with cursor-centered wheel zoom, fit-all (`R`), and fit-node (`F`).
- **`canvas/`**: Hybrid WebGL2 (for crisp, fast weight matrices and feature heatmaps) with a DPR-scaled Canvas2D overlay (falling back cleanly to Canvas2D if WebGL2 is unavailable).
- **`panels/`**: Modular drafting-table UI panels for `Timeline`, `Inspector`, `Feature Film`, `Optimizer`, and `Probe`.
