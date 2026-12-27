# nnviz Workspace Guidelines — Beginner-First Visual Learning

All visual, UI, and documentation changes in this repository must optimize for a beginner learning how neural networks work—not just an expert reading telemetry.

1. **Plain-English Tooltips Everywhere**: Every interactive control, legend item, chart, table header, canvas node, neuron, weight connection, and animation element must provide a tooltip (via `explainer.js` / `data-tip`) written in simple, jargon-free language with:
   - What it is (friendly name)
   - What it does (1 short sentence)
   - Why it matters / live reading (formulas hidden behind the optional "Show Math" toggle)
2. **Show the Actual Math Visually**: When zoomed into a layer or running Guided Pass mode, render large, legible visual mechanics (connected neuron circles & weight lines, sliding conv kernels, `2×2` pooling collapse, activation clipping, backward gradient pulses, and weight update nudges) instead of abstract boxes or tiny numbers alone.
3. **Keep Imagery Large & Calm**: Maintain the warm drafting-paper palette (`#F5F2EB`, `#1C1B18`, hairline rules, slate/vermilion/ochre/sage accents) with generous spacing, zero neon/glow/glassmorphism, and readable labels at every zoom level.
4. **Preserve Zero-Build Portability**: Keep the frontend pure ES modules served by Python stdlib so `python -m nnviz serve` runs on any machine without Node/npm/Rust builds.
5. **Always Clarify & Use Relevant Skills First**: On every new user request, use `/grill-me` (`ask_question` in concise frontier rounds) to align on key design choices before coding, and proactively load/use relevant skills, plugins, or subagents (such as `swarm`, `github`, or `browser` when available).
