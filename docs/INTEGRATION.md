# Integration Guide

## Basic Recording

Wrap your PyTorch training loop with `nnviz.watch(...)` and call `w.step(...)` after each optimizer step (or periodically):

```python
import torch
from torch import nn
from nnviz import watch, CaptureConfig

model = MyNetwork()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()
sample_input = torch.zeros(1, 1, 28, 28)

config = CaptureConfig(
    mode="adaptive",        # "adaptive" | "full" | "stats"
    every_n_steps=10,       # record every N calls to w.step(...)
    every_epoch=True,       # always record epoch boundaries when signaled
    max_param_exact=500_000,
    ring_buffer_size=32,
    max_feature_maps=16,
    compress_level=1,
)

with watch(
    model,
    optimizer=optimizer,
    log_path="runs/experiment.nnviz",
    sample_input=sample_input,
    config=config,
) as w:
    global_step = 0
    for epoch in range(num_epochs):
        for images, labels in train_loader:
            logits = model(images)
            loss = loss_fn(logits, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            w.step(global_step, epoch=epoch, loss=float(loss.item()))
            global_step += 1
```

Exiting the `with` block flushes the ring buffer, writes the trailing `INDX` table, and removes all forward/backward hooks.

## Capture Modes

| Mode | Behavior | Recommended Use |
|------|----------|-----------------|
| `adaptive` (default) | Exact `float16` blobs for models/layers ≤ `max_param_exact`; strided sample + 64-bin histograms + summary stats otherwise. | General training runs and interactive probing. |
| `full` | Forces exact `float16` blobs for all captured tensors. | Small networks where exact weight inspection is needed at every step. |
| `stats` | Summary stats and histograms only (omits raw weight/activation arrays). | Large networks or long runs where minimal disk footprint matters. |

## CLI Commands

```bash
# Serve all .nnviz files in a directory (default port 8765)
python -m nnviz serve runs/ --host 127.0.0.1 --port 8765

# Serve without auto-opening a browser tab
python -m nnviz serve runs/ --no-browser

# Print a terminal summary of a single recording
python -m nnviz inspect runs/hw12_cnn.nnviz

# Generate demo recordings (if missing) and open the viewer
python -m nnviz demo
```

## Live Streaming

Pass `live=True` to `watch(...)` (or configure `live_ws_port` / `live_callback` in `CaptureConfig`) to broadcast `META` and `LIVE` binary frames to connected browser clients over `GET /ws/live`.

The viewer's timeline provides a **live-follow lock** toggle so you can either track incoming steps automatically or pause to scrub earlier history without interrupting training.

## Interactive Probing

In the browser's `Probe` tab, draw a digit (or upload an image) to send:

```http
POST /api/run/{id}/step/{step}/probe
Content-Type: application/json

{ "pixels": [[...28x28 floats in 0..1...]], "target_class": null }
```

The server returns class probabilities, predicted label, confidence, Grad-CAM / saliency heatmap, and intermediate feature maps for the selected recorded step. If no model builder is registered for that run, the endpoint returns a structured HTTP 501 response.

## Tips for Minimal Overhead

- Use `every_n_steps` proportional to your epoch length (e.g., 10–50 steps for MNIST-scale runs).
- Keep `compress_level=1` (fast zlib compression).
- Avoid blocking operations inside the training loop; `w.step()` enqueues into a bounded ring buffer and returns immediately.
- Run `python scripts/benchmark.py` to measure baseline vs `nnviz.watch(...)` step time on your machine.
