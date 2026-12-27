# nnviz

A local, zero-build PyTorch training visualizer styled after a warm drafting-paper technical manual.

`nnviz` attaches to any PyTorch model with a single context manager, captures weights, gradients, activations, and optimizer state through a non-blocking ring buffer, writes a compact random-access `.nnviz` binary recording, and streams live frames over a pure-stdlib WebSocket server to an interactive WebGL2/Canvas2D browser UI.

## Features

- **DAG tracing & layout**: Primary `torch.fx` symbolic tracing with an automatic eager hook-based fallback for dynamic control flow. Supports sequential MLPs/CNNs, residual skip-add blocks, and parallel split/concat branches with a deterministic Sugiyama-inspired left-to-right layout.
- **Non-blocking capture**: Bounded thread-safe ring buffer with drop-oldest backpressure so recording never stalls the training loop. Adaptive capture stores exact `float16` tensors for small models/layers and deterministic strided samples + 64-bin histograms + summary stats for larger ones.
- **Compact `.nnviz` v1 format**: Header (`NNVZ`), JSON manifest, zlib-compressed `STEP` chunks with 4-byte-aligned binary blobs, and a trailing `INDX` random-access table.
- **Zero external server/frontend dependencies**: Pure Python stdlib `asyncio` HTTP/1.1 + RFC 6455 WebSocket server and pure ES module frontend (no Node, no bundler, no FastAPI/uvicorn).
- **Warm drafting-paper aesthetic & semantic zoom**:
  - **Macro (< 0.65×)**: Clean drafting boxes, branch lanes, arched skip connections, gradient-flow edge thickness.
  - **Meso (0.65×–1.6×)**: Inline mini histograms, dead-ReLU badges, kernel previews, tensor shape callouts.
  - **Micro (> 1.6×)**: Detailed weight matrix heatmap tiles, conv filter grids, exact numerical annotations.
- **Multi-view inspection**: `Graph` DAG canvas, `Features` pipeline strip, `Optimizer` telemetry curves & tables, and interactive `Probe` canvas with Grad-CAM / saliency overlays.

## Quickstart

Requires Python 3.10+ with `torch` and `numpy` (`torchvision` and `matplotlib` are only needed for the MNIST examples).

```bash
# Install in editable mode (optional; can also run from repo root)
pip install -e ".[dev,examples]"

# Generate sample recordings (HW12 MLP, HW12 CNN, ResNet-mini, Multi-branch)
python scripts/generate_demos.py

# Launch the viewer on runs/
python -m nnviz serve runs/
```

Or run both in one step:

```bash
python -m nnviz demo
```

Inspect a recording from the terminal:

```bash
python -m nnviz inspect runs/hw12_cnn.nnviz
```

## One-line Integration

```python
import torch
from nnviz import watch, CaptureConfig

model = MyModel()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
sample_x = torch.zeros(1, 1, 28, 28)

with watch(
    model,
    optimizer=optimizer,
    log_path="runs/my_run.nnviz",
    sample_input=sample_x,
    config=CaptureConfig(every_n_steps=10),
) as w:
    for epoch in range(5):
        for step, (x, y) in enumerate(loader):
            loss = loss_fn(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            w.step(global_step, epoch=epoch, loss=loss.item())
```

See [docs/INTEGRATION.md](docs/INTEGRATION.md) for live WebSocket streaming, capture modes (`adaptive`, `full`, `stats`), and custom configurations.

## Repository Layout

```text
nnviz/
  config.py            CaptureConfig dataclass
  graph/               GraphIR, torch.fx + hook tracer, Sugiyama layout
  capture/             Ring buffer, adaptive sampler, hooks, optimizer probe, writer, watcher
  storage/             .nnviz v1 format, random-access RunReader, Grad-CAM/saliency probe
  server/              Pure-stdlib asyncio HTTP/1.1 + RFC 6455 WebSocket hub
  web/                 Zero-build ES module frontend (WebGL2 + Canvas2D)
examples/
  hw12_mnist/          Original HW12 MLP & CNN assignment files + record_hw12.py
  resnet_mini/         Compact residual CNN with explicit skip-add blocks on MNIST
  multi_branch/        Inception-style split/concat network on MNIST
scripts/
  generate_demos.py    Generates compact .nnviz demo recordings in runs/
  benchmark.py         Measures training step overhead (baseline vs nnviz.watch)
tests/                 Pytest suite for graph tracer, format, overhead, probe, and server/WS
docs/                  Architecture, binary format, integration, and design system docs
```

## Documentation

- [ARCHITECTURE.md](docs/ARCHITECTURE.md) — System architecture, threading model, DAG tracing, and rendering pipeline.
- [FORMAT.md](docs/FORMAT.md) — Byte-level `.nnviz` v1 binary specification and WebSocket framing.
- [INTEGRATION.md](docs/INTEGRATION.md) — Integrating `nnviz.watch(...)`, CLI usage, and probe endpoints.
- [DESIGN_SYSTEM.md](docs/DESIGN_SYSTEM.md) — Warm drafting-paper palette, typography, rules, and semantic zoom LODs.

## Examples & Verification

```bash
# Run the test suite
python -m pytest tests/ -v

# Verify original HW12 submission still passes
cd examples/hw12_mnist && python evaluate.py --skip-check

# Benchmark non-blocking watch() overhead
python scripts/benchmark.py
```

## License

MIT — see [LICENSE](LICENSE).
