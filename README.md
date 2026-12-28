# nnviz

A fast, zero-build neural network visualizer designed so **anyone—even a complete beginner—can actually see how a neural network transforms an image into a prediction and learns over time**.

No Node.js, npm, Rust, or heavy web frameworks required. Run one Python command and explore real MLPs, CNNs, residual networks, and multi-branch networks in a clean, warm drafting-paper interface.

---

## Table of Contents

1. [What You'll Learn by Using `nnviz`](#what-youll-learn-by-using-nnviz)
2. [Requirements](#requirements)
3. [Quickstart (Step-by-Step)](#quickstart-step-by-step)
4. [All Run Commands & Flags Explained](#all-run-commands--flags-explained)
5. [How to Read the Screen (Beginner Guide)](#how-to-read-the-screen-beginner-guide)
6. [Understanding the Colors & Numbers](#understanding-the-colors--numbers)
7. [Keyboard Shortcuts](#keyboard-shortcuts)
8. [Using `nnviz` With Your Own PyTorch Network](#using-nnviz-with-your-own-pytorch-network)
9. [Project Folder Map](#project-folder-map)
10. [Troubleshooting](#troubleshooting)
11. [License](#license)

---

## What You'll Learn by Using `nnviz`

- **Follow one real image from start to finish**: watch a real `28×28` handwritten digit flow left-to-right through every layer (`Input → Conv → BatchNorm → GELU/ReLU → Pool → Flatten → Linear → Logits → Softmax`).
- **See real numbers at any zoom**: zoom out to see the whole network at once, or zoom deep inside any matrix/neuron to read the exact live values.
- **Watch 3D convolutions in action**: single-channel convolutions show 2D filters (`F1 → M1`, `F2 → M2`, …); multi-channel convolutions show **isometric 3D kernel bodies** punching straight through all stacked input maps (`1. Stack Maps → 2. Sweep Filter → 3. Emit Output`).
- **Inspect the math behind any number**: hover over any cell, neuron, or weight line to see the **color-coded formula** (with a legend right below it showing which number is `input`, `weight`, `bias`, and `output`) plus dashed trace lines back to the previous layer.
- **Watch learning happen across time**: scrub the bottom timeline from Step 0 to the final epoch and watch the **pinned example's real loss drop** and its predicted digit sharpen.
- **Draw your own digits in `Probe`**: drawn inputs are automatically centered and scaled to MNIST standard (matching `examples/hw12_mnist/draw_digit.py`) and run live through whichever training step is selected on the timeline.

---

## Requirements

- **Python 3.10+**
- **PyTorch** and **NumPy**
- Optional (for the included MNIST examples & image upload): `torchvision`, `Pillow`, `matplotlib`
- Any modern web browser (Chrome, Edge, Brave, Safari, or Firefox)

---

## Quickstart (Step-by-Step)

### 1. Open a terminal inside the project folder

```bash
cd /Users/alexrobinson/Projects/MLP
```

### 2. Activate your Python environment (or use its full path)

```bash
conda activate cv
```

### 3. (First time only) Generate the demo recordings

```bash
# Generates 4 demo runs in runs/: hw12_mlp, hw12_cnn, resnet_mini, multi_branch
python scripts/generate_demos.py

# Or record the full 10-epoch HW12 MLP & CNN runs (matches examples/hw12_mnist/hw12.py)
python examples/hw12_mnist/record_hw12.py
```

### 4. Launch the visualizer

```bash
python -m nnviz serve runs/ --port 8765 --app --reload
```

Or using the full conda Python path directly without activating first:

```bash
/Users/alexrobinson/miniforge3/envs/cv/bin/python -m nnviz serve runs/ --port 8765 --app --reload
```

Your visualizer opens automatically in a clean standalone window.

---

## All Run Commands & Flags Explained

### `serve` — Open the interactive visualizer

```bash
python -m nnviz serve runs/ --port 8765 --app --reload
```

| Part | What it does |
|---|---|
| `python` | Runs Python from your active environment (must have `torch` and `numpy` installed). |
| `-m nnviz` | Runs the `nnviz` package directly using its built-in CLI (`nnviz/__main__.py`). |
| `serve` | Starts the local HTTP + WebSocket server that powers the UI and live probing. |
| `runs/` | Folder containing recorded `.nnviz` files. You can also pass a single file, e.g. `runs/hw12_cnn.nnviz`. |
| `--port 8765` | Local port number (`http://127.0.0.1:8765/`). Change this if port `8765` is busy. |
| `--app` | Opens a clean, frameless standalone browser app window (Chrome/Chromium/Edge/Brave). Falls back to your default browser tab if none is found. |
| `--reload` | Automatically refreshes your open window when HTML/CSS/JS files change, and restarts the server automatically when `.py` files change. |
| `--no-browser` | Starts the server silently without opening a window automatically. |
| `--host 127.0.0.1` | Address to bind to (default `127.0.0.1`, local to your machine). |

### `demo` — Generate demos (if missing) and open the viewer in one command

```bash
python -m nnviz demo
```

### `inspect` — Print a quick summary table of a recording in your terminal

```bash
python -m nnviz inspect runs/hw12_cnn.nnviz
```

---

## How to Read the Screen (Beginner Guide)

### Top Bar Controls
- **Run dropdown**: switch between recorded models (`hw12_mlp`, `hw12_cnn`, `resnet_mini`, `multi_branch`, or your own `.nnviz` files).
- **Pinned Example (`‹` · `Shuffle` · `›` · `All / 0–9`)**: pick a real handwritten digit from the test set. That **exact same digit** stays pinned as you scrub the timeline so you can watch the model's prediction improve over time.
- **`Graph` | `Probe` tabs**:
  - **`Graph`**: the single infinite-zoom canvas showing every layer left-to-right.
  - **`Probe`**: draw your own digit (or upload an image), see the MNIST-normalized `28×28` preview, and test it live against **the currently selected timeline step**.
- **Layer Stepper (`‹` · dropdown · `›`)**: smoothly flies and centers the camera onto any layer from start to finish.
- **`Low` | `Med` | `High` | `Full`**: controls how many channels, kernels, and neurons are displayed (**defaults to `Full`** so you see all kernels, all normalizations, all GELU/ReLU maps, and all depth slices).
- **`Per-Layer` / `Global`**: switches between scaling each layer's colors to its own contrast (**Per-Layer**, default) or one shared scale across the entire network (**Global**).
- **`Anim` + speed (`1×`–`100×`)**: plays/pauses dynamic animations (sliding convolution filters, 3D stacking loop, pooling windows, and horizontal flow traces).
- **Zoom (`−` · `%` · `+` · `Fit`)**: zoom buttons plus cursor-centered scroll-wheel zooming and click-and-drag panning.
- **`Inspector` toggle**: opens/closes the right drawer containing **`Inspector`** (histograms, stats, asleep neurons), **`Features`** (pipeline strip), and **`Optimizer`** (loss, LR, gradient norms).

### Infinite Zoom on the Main `Graph`
- **Zoomed out**: clean silhouette of the entire network flowing left-to-right in **perfect horizontal channel lanes** with animated pulse traces.
- **Medium zoom**: clear colored feature maps, stacked 3D slabs, **cached offscreen weight heatmaps** (`W (out×in)`) for lag-free large MLPs, and full step labels (`STEP 1 · Input Image`, `STEP 2 · Convolution`, …).
- **Zoomed close in**: real monospace numbers appear inside every matrix cell, kernel tile, activation value, pre-softmax logit circle, and neuron. Very small non-zero numbers use compact scientific notation (e.g. `1.2e-3`) instead of rounding to `0.00`.
- **Click any cell or neuron** to lock its upstream trace lines in place while you pan and zoom around. Press **`Esc`** or click empty paper to unlock.

### Bottom Timeline Ruler
- Shows the **pinned example's real loss** (vermilion curve) alongside the **dataset validation accuracy** (sage curve).
- Drag the scrubber, click prev/next, or press **`Space`** to play through training steps from random guesses at Step 0 to trained predictions at the final epoch.

---

## Understanding the Colors & Numbers

| Color | Swatch | Meaning |
|---|---|---|
| **Slate Blue** | `#2F5D8A` | Positive values & positive weights (`+w`) that boost a signal |
| **Vermilion** | `#C94A2E` | Negative values, negative weights (`−w`), gradients, and loss |
| **Ochre** | `#B8860B` | Bias values (`b`), active sliding kernel windows, and selection |
| **Sage Green** | `#3D6B52` | Final output values, top predicted digit, and correct guesses |
| **Charcoal Ink** | `#1C1B18` | Input values (`x`), primary labels, and hairline outlines |

Hovering over **any** UI button, chart, step header, neuron, weight line, or matrix cell opens a plain-English tooltip explaining what it is and why it matters.

---

## Keyboard Shortcuts

| Key | Action |
|---|---|
| `Drag` | Pan the canvas |
| `Scroll wheel` | Zoom in/out centered on your cursor |
| `Double-click` or `R` | Fit the whole network to the screen |
| `+` / `−` | Zoom in / zoom out |
| `Space` | Play / pause the training timeline |
| `←` / `→` | Step backward / forward along the timeline |
| `1` / `2` | Switch between `Graph` and `Probe` |
| `I` | Toggle the right Inspector drawer |
| `Esc` | Unlock the currently selected/locked cell |

---

## Using `nnviz` With Your Own PyTorch Network

Wrap your existing training loop with `watch(...)`. Recording runs through a **non-blocking bounded ring buffer** and background writer thread, so disk/network I/O never stalls your training loop:

```python
import torch
from nnviz import watch, CaptureConfig

model = MyModel()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = torch.nn.CrossEntropyLoss()
sample_x = torch.zeros(1, 1, 28, 28)

config = CaptureConfig(
    mode="adaptive",      # "adaptive" | "full" | "stats"
    every_n_steps=25,     # record a snapshot every 25 training steps
    every_epoch=True,     # also record at the end of every epoch
)

with watch(
    model,
    optimizer=optimizer,
    log_path="runs/my_run.nnviz",
    sample_input=sample_x,
    config=config,
) as watcher:
    global_step = 0
    for epoch in range(5):
        for images, labels in loader:
            logits = model(images)
            loss = loss_fn(logits, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            watcher.step(global_step, epoch=epoch, loss=loss.item())
            global_step += 1
```

Then open your recording:

```bash
python -m nnviz serve runs/my_run.nnviz --port 8765 --app --reload
```

See [docs/INTEGRATION.md](docs/INTEGRATION.md) for live WebSocket streaming and custom options.

---

## Project Folder Map

```text
nnviz/
  config.py              CaptureConfig dataclass
  graph/                 DAG IR, torch.fx + hook fallback tracer, layout
  capture/               Non-blocking ring buffer, adaptive sampler, hooks, optimizer probe, writer
  storage/               .nnviz v1 binary format, RunReader, per-layer Probe & Grad-CAM
  server/                Pure-stdlib asyncio HTTP/1.1 + RFC 6455 WebSocket server (with --reload)
  web/                   Zero-build ES module UI (pure Canvas2D infinite-zoom WorldScene + panels)
examples/
  hw12_mnist/            Original HW12 MLP & CNN files, draw_digit.py, evaluate.py, record_hw12.py
  resnet_mini/           Compact residual CNN with explicit skip-add blocks on MNIST
  multi_branch/          Inception-style split/concat network on MNIST
scripts/
  generate_demos.py      Generates sample .nnviz recordings in runs/
  benchmark.py           Measures baseline vs nnviz.watch() step overhead
tests/                   Unit & integration tests (graph, format, overhead, probe, HTTP/WS)
docs/                    ARCHITECTURE.md, FORMAT.md, INTEGRATION.md, DESIGN_SYSTEM.md
```

---

## Troubleshooting

- **`ModuleNotFoundError: No module named 'torch'`**  
  You used system Python instead of your conda environment. Run `conda activate cv` first, or invoke `/Users/alexrobinson/miniforge3/envs/cv/bin/python -m nnviz ...`.
- **Browser didn't pick up changes automatically**  
  Make sure you started the server with `--reload`. The server sends `Cache-Control: no-store` on all static files; if an older tab was open before `--reload` was enabled, press `Cmd+Shift+R` once.
- **Port `8765` is already in use**  
  Stop the old terminal (`Ctrl+C`) or pass another port such as `--port 8766`.
- **`Probe` says unavailable on a custom recording**  
  Built-in demo runs (`hw12_mlp`, `hw12_cnn`, `resnet_mini`, `multi_branch`) auto-register their model builders automatically. For custom models, register your zero-arg builder on `NNVizApp.register_model_builder(key, builder)`.
- **Large networks feel heavy in `Full` mode**  
  Click **`Med`** or **`Low`** in the top bar for fewer displayed channels/neurons, or keep panning/zooming at overview/mid zoom where MLP layers automatically use cached offscreen weight heatmaps.

---

## Verification

```bash
# Run all Python tests
python -m unittest tests.test_server_ws -v
python tests/test_graph_tracer.py
python tests/test_format_roundtrip.py
python tests/test_overhead.py
python tests/test_probe.py

# Verify the original HW12 example still passes
cd examples/hw12_mnist && python evaluate.py --skip-check
```

---

## License

MIT — see [LICENSE](LICENSE).
