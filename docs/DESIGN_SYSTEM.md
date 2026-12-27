# Design System

`nnviz` uses a warm drafting-paper aesthetic inspired by engineering manuals and Edward Tufte's quantitative graphics. The interface prioritizes crisp typography, hairline structural rules, and high information density without dark-mode glow, gradients, glassmorphism, or drop shadows.

## Color Palette

Defined in `nnviz/web/css/tokens.css`:

| Token | Hex | Role |
|-------|-----|------|
| `--paper` | `#F5F2EB` | Primary drafting canvas background |
| `--paper-elevated` | `#EFECE4` | Header bar, inspector sidebar, bottom timeline ruler |
| `--paper-cell` | `#FAF8F3` | Plot wells, histogram frames, canvas cells |
| `--rule` | `#D4CFC3` | 1px hairline structural borders and grid ticks |
| `--ink` | `#1C1B18` | Primary text, axes, structural strokes |
| `--ink-muted` | `#5A564D` | Secondary labels, inactive tabs, axis ticks |
| `--ink-faint` | `#8A8579` | Annotations, subtle callouts, disabled state |
| `--slate` | `#2F5D8A` | Positive weights, forward flow edges |
| `--vermilion` | `#C94A2E` | Gradients, negative weights, errors, loss curves |
| `--ochre` | `#B8860B` | Activations, selection highlight, active indicators |
| `--sage` | `#3D6B52` | Healthy gradient flow, accuracy curves, top prediction |

## Typography & Rules

- **UI / Labels**: `"Inter", "Helvetica Neue", system-ui, sans-serif`
- **Numeric / Shapes / Readouts**: `"SF Mono", "JetBrains Mono", ui-monospace, monospace` with `font-variant-numeric: tabular-nums` so scrubbing steps never causes layout jitter.
- **Borders**: Crisp `1px solid var(--rule)` hairlines.
- **Corner Radii**: `0px` to `2px` only.
- **Forbidden Effects**: No neon glows, no CSS gradients, no backdrop blur, no box shadows.

## Semantic Zoom Levels of Detail (LOD)

The interactive DAG canvas adapts its visual density smoothly as the user zooms:

| Level | Zoom Scale | Visual Content |
|-------|------------|----------------|
| **Macro** | `< 0.65×` | Drafting boxes, parallel branch lanes, arched skip-add connections, gradient-flow edge thickness, concise op labels. |
| **Meso** | `0.65× – 1.6×` | Inline mini histograms (weights / grads / activations), dead-ReLU badges, kernel grid previews, tensor shape callouts. |
| **Micro** | `> 1.6×` | Detailed weight matrix heatmap tiles, conv filter grids, activation distribution readouts, exact numerical annotations. |

## Keyboard Shortcuts

| Key | Action |
|-----|--------|
| `Space` | Play / pause timeline |
| `←` / `→` | Step backward / forward |
| `R` | Reset / fit entire graph in view |
| `F` | Fit selected node in view |
| `1` – `4` | Switch view (`Graph`, `Features`, `Optimizer`, `Probe`) |
| `I` | Toggle Inspector sidebar |
