/**
 * Fullscreen, Real-Data Layer-by-Layer Stage for nnviz v0.3.
 * Renders ONLY real forward-pass activations, weights, biases, kernels, and
 * probabilities on warm drafting paper (zero fake/placeholder data, zero neon/glow).
 */

const C = {
  paper: "#F5F2EB",
  paperCell: "#FAF8F3",
  paperElevated: "#EFECE4",
  paperSunken: "#E8E4DA",
  rule: "#D4CFC3",
  ruleStrong: "#BDB6A6",
  ruleFaint: "#E4E0D6",
  ink: "#1C1B18",
  inkMuted: "#5A564D",
  inkFaint: "#8A8579",
  slate: "#2F5D8A",
  slateSoft: "rgba(47, 93, 138, 0.14)",
  vermilion: "#C94A2E",
  vermilionSoft: "rgba(201, 74, 46, 0.14)",
  ochre: "#B8860B",
  ochreSoft: "rgba(184, 134, 11, 0.16)",
  sage: "#3D6B52",
  sageSoft: "rgba(61, 107, 82, 0.16)",
};

const FONT_MONO = '"SF Mono", "JetBrains Mono", ui-monospace, Menlo, monospace';
const FONT_SANS = '"Inter", "Helvetica Neue", Helvetica, Arial, system-ui, sans-serif';

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function fmtShape(shape) {
  if (!Array.isArray(shape) || shape.length === 0) return "—";
  return `[${shape.join("×")}]`;
}

function fmtNum(v, digits = 2) {
  if (!Number.isFinite(v)) return "—";
  const sign = v < 0 ? "−" : "";
  const abs = Math.abs(v);
  if (abs === 0) return "0";
  if (abs >= 100) return `${sign}${abs.toFixed(0)}`;
  if (abs >= 10) return `${sign}${abs.toFixed(1)}`;
  return `${sign}${abs.toFixed(digits)}`;
}

function fmtSigned(v, digits = 2) {
  if (!Number.isFinite(v)) return "—";
  if (Math.abs(v) < 1e-6) return "0.00";
  return `${v > 0 ? "+" : "−"}${Math.abs(v).toFixed(digits)}`;
}

function is2D(arr) {
  return Array.isArray(arr) && arr.length > 0 && Array.isArray(arr[0]) && !Array.isArray(arr[0][0]);
}

function is3D(arr) {
  return Array.isArray(arr) && arr.length > 0 && Array.isArray(arr[0]) && Array.isArray(arr[0][0]);
}

function is1D(arr) {
  return Array.isArray(arr) && arr.length > 0 && !Array.isArray(arr[0]);
}

function as2D(preview, fallbackIdx = 0) {
  if (is2D(preview)) return preview;
  if (is3D(preview)) return preview[Math.min(fallbackIdx, preview.length - 1)] || null;
  return null;
}

function as3D(preview) {
  if (is3D(preview)) return preview;
  if (is2D(preview)) return [preview];
  return null;
}

function flattenNumbers(data) {
  const out = [];
  const walk = (x) => {
    if (Array.isArray(x)) {
      for (let i = 0; i < x.length; i++) walk(x[i]);
    } else if (typeof x === "number" && Number.isFinite(x)) {
      out.push(x);
    }
  };
  walk(data);
  return out;
}

function gridRange(grid) {
  let mn = Infinity;
  let mx = -Infinity;
  for (let r = 0; r < grid.length; r++) {
    const row = grid[r];
    if (!Array.isArray(row)) continue;
    for (let c = 0; c < row.length; c++) {
      const v = Number(row[c]);
      if (!Number.isFinite(v)) continue;
      if (v < mn) mn = v;
      if (v > mx) mx = v;
    }
  }
  if (!Number.isFinite(mn)) return { min: 0, max: 1, maxAbs: 1 };
  return { min: mn, max: mx, maxAbs: Math.max(Math.abs(mn), Math.abs(mx), 1e-5) };
}

function divergingColor(val, maxAbs = 1) {
  const n = clamp(val / Math.max(1e-5, maxAbs), -1, 1);
  if (n >= 0) {
    return `rgba(47, 93, 138, ${(0.07 + n * 0.85).toFixed(3)})`;
  }
  return `rgba(201, 74, 46, ${(0.07 + Math.abs(n) * 0.85).toFixed(3)})`;
}

function monoSlateColor(val, min = 0, max = 1) {
  const span = Math.max(1e-5, max - min);
  const t = clamp((val - min) / span, 0, 1);
  return `rgba(47, 93, 138, ${(0.04 + t * 0.90).toFixed(3)})`;
}

function drawArrow(ctx, x1, y1, x2, y2, color = C.inkMuted, lw = 1.6, head = 7) {
  const angle = Math.atan2(y2 - y1, x2 - x1);
  ctx.save();
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = lw;
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x2, y2);
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(x2, y2);
  ctx.lineTo(x2 - head * Math.cos(angle - Math.PI / 6), y2 - head * Math.sin(angle - Math.PI / 6));
  ctx.lineTo(x2 - head * Math.cos(angle + Math.PI / 6), y2 - head * Math.sin(angle + Math.PI / 6));
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

function distToSegment(px, py, x1, y1, x2, y2) {
  const dx = x2 - x1;
  const dy = y2 - y1;
  const lenSq = dx * dx + dy * dy;
  if (lenSq < 1e-6) return Math.hypot(px - x1, py - y1);
  const t = clamp(((px - x1) * dx + (py - y1) * dy) / lenSq, 0, 1);
  return Math.hypot(px - (x1 + t * dx), py - (y1 + t * dy));
}

function describeLayer(layer, example, probeResult) {
  if (!layer) return "Waiting for real layer data…";
  const op = String(layer.op_kind || "other").toLowerCase();
  const inS = fmtShape(layer.input_shape);
  const outS = fmtShape(layer.output_shape);
  const zp = Number.isFinite(layer.act_zero_pct) ? layer.act_zero_pct : null;
  switch (op) {
    case "input": {
      const lbl = example?.label !== undefined && example?.label !== null ? ` (true label: ${example.label})` : "";
      return `The raw pixel grid${lbl} entering the network as numbers from dark (0) to bright (1).`;
    }
    case "standardize":
      return `Centers and scales each input value so every pixel lives on a calm, comparable range (${inS} → ${outS}).`;
    case "conv":
      return `Slides ${layer.total_out ?? "multiple"} small learned filters across the input to produce pattern maps (${inS} → ${outS}).`;
    case "pool":
      return `Shrinks each map by summarizing 2×2 neighborhoods so stronger patterns stay prominent (${inS} → ${outS}).`;
    case "activation": {
      const offText = zp !== null ? ` — ${zp.toFixed(1)}% of values turned off (≤ 0)` : "";
      return `Applies ${layer.module_type || "nonlinearity"} element-by-element${offText} (${inS} → ${outS}).`;
    }
    case "norm":
      return `Re-centers and balances values around zero so training stays steady (${inS} → ${outS}).`;
    case "dropout":
      return `During training, randomly switches off neurons to prevent memorizing; at test time passes values straight through (${inS} → ${outS}).`;
    case "flatten":
      return `Unrolls the 2D feature maps into one single list of numbers for the dense layers (${inS} → ${outS}).`;
    case "linear":
      return `Every output neuron computes a weighted sum of incoming values (+ slate amplifies, − vermilion suppresses) plus a bias (${inS} → ${outS}).`;
    case "head": {
      const pred = probeResult?.prediction;
      const conf = Number.isFinite(probeResult?.confidence) ? Math.round(probeResult.confidence * 100) : null;
      const guessTxt = pred !== undefined && pred !== null ? `Network guesses ${pred}${conf !== null ? ` (${conf}% sure)` : ""}.` : "Final scores for each class (0–9).";
      return `${guessTxt} Highest sage-filled circle wins.`;
    }
    default:
      return `Transforms the incoming numbers from ${inS} to ${outS}.`;
  }
}

function getDetailText(layer, detailScale) {
  if (!layer) return "";
  const op = String(layer.op_kind || "other").toLowerCase();
  const s = clamp(Math.round(Number(detailScale) || 10), 4, 32);
  if (op === "linear" || op === "head") {
    const tin = Number(layer.total_in) || 0;
    const tout = Number(layer.total_out) || 0;
    const inArr = is1D(layer.in_preview) ? layer.in_preview : [];
    const outArr = is1D(layer.out_preview) ? layer.out_preview : [];
    const showIn = Math.min(s, inArr.length || tin || s);
    const showOut = op === "head" ? Math.min(10, outArr.length || tout || 10) : Math.min(s, outArr.length || tout || s);
    const hidIn = Math.max(0, tin - showIn);
    const hidOut = Math.max(0, tout - showOut);
    if (op === "head") {
      return `In: ${showIn}/${tin || showIn}${hidIn ? ` (+${hidIn} hidden)` : ""} · Out: ${showOut} digits`;
    }
    return `Showing ${showIn} of ${tin || showIn} in${hidIn ? ` (+${hidIn} hidden)` : ""} · ${showOut} of ${tout || showOut} out${hidOut ? ` (+${hidOut} hidden)` : ""}`;
  }
  if (op === "conv") {
    const tout = Number(layer.total_out) || 0;
    const mats = as3D(layer.out_preview) || [];
    const shown = Math.min(s, mats.length || tout);
    const hid = Math.max(0, tout - shown);
    return `Showing ${shown} of ${tout || shown} maps${hid ? ` (+${hid} hidden)` : ""}`;
  }
  const total = Number(layer.total_out) || 0;
  if (total > 0) {
    const shown = Math.min(s, total);
    const hid = Math.max(0, total - shown);
    return `Detail ${s} · ${shown} of ${total}${hid ? ` (+${hid} hidden)` : ""}`;
  }
  return `Detail ${s}`;
}

export function createLayerStage(container, { onPrev, onNext, onSelectLayer, onDetailChange, onClose } = {}) {
  const root = document.createElement("div");
  root.className = "layer-stage";
  root.style.cssText = [
    "display:none",
    "flex-direction:column",
    "width:100%",
    "height:100%",
    `background:${C.paper}`,
    `color:${C.ink}`,
    `font-family:${FONT_SANS}`,
    "overflow:hidden",
  ].join(";");

  root.innerHTML = `
    <header style="display:flex;align-items:center;justify-content:space-between;gap:12px;padding:8px 14px;background:${C.paperElevated};border-bottom:1px solid ${C.rule};flex-shrink:0;flex-wrap:wrap;">
      <div style="display:flex;align-items:center;gap:8px;min-width:0;flex:1 1 auto;">
        <button data-ls="prev" type="button" style="border:1px solid ${C.ruleStrong};background:${C.paperCell};color:${C.ink};font-size:12px;font-weight:600;padding:4px 10px;cursor:pointer;border-radius:1px;white-space:nowrap;">← Prev</button>
        <select data-ls="select" aria-label="Select layer step" style="border:1px solid ${C.ruleStrong};background:${C.paperCell};color:${C.ink};font-family:${FONT_MONO};font-size:12px;padding:4px 8px;border-radius:1px;min-width:210px;max-width:360px;"></select>
        <button data-ls="next" type="button" style="border:1px solid ${C.ruleStrong};background:${C.paperCell};color:${C.ink};font-size:12px;font-weight:600;padding:4px 10px;cursor:pointer;border-radius:1px;white-space:nowrap;">Next →</button>
        <span data-ls="meta" style="font-family:${FONT_MONO};font-size:11px;color:${C.inkMuted};white-space:nowrap;"></span>
      </div>
      <div style="display:flex;align-items:center;gap:10px;flex-shrink:0;">
        <label style="display:flex;align-items:center;gap:6px;font-size:11.5px;color:${C.inkMuted};white-space:nowrap;">
          <span>Detail Scale</span>
          <input data-ls="slider" type="range" min="4" max="32" step="1" value="10" style="width:92px;accent-color:${C.slate};cursor:pointer;" />
          <strong data-ls="detail-val" style="font-family:${FONT_MONO};color:${C.ink};min-width:18px;text-align:right;">10</strong>
        </label>
        <span data-ls="detail-badge" style="font-family:${FONT_MONO};font-size:10.5px;padding:2px 7px;border:1px solid ${C.rule};background:${C.paperCell};color:${C.inkMuted};white-space:nowrap;"></span>
        <button data-ls="close" type="button" style="border:1px solid ${C.ink};background:${C.ink};color:${C.paperCell};font-size:11.5px;font-weight:600;padding:4px 10px;cursor:pointer;border-radius:1px;white-space:nowrap;">Esc · Full Network</button>
      </div>
    </header>
    <div data-ls="canvas-wrap" style="position:relative;flex:1 1 auto;min-height:0;width:100%;background:${C.paper};overflow:hidden;">
      <canvas data-ls="canvas" style="display:block;width:100%;height:100%;"></canvas>
    </div>
    <footer style="display:flex;align-items:center;justify-content:space-between;gap:16px;padding:8px 16px;background:${C.paperElevated};border-top:1px solid ${C.rule};flex-shrink:0;flex-wrap:wrap;">
      <div data-ls="summary" style="font-size:12.5px;color:${C.ink};line-height:1.35;min-width:0;flex:1 1 320px;"></div>
      <div data-ls="stats" style="font-family:${FONT_MONO};font-size:11px;color:${C.inkMuted};white-space:nowrap;font-variant-numeric:tabular-nums;"></div>
    </footer>
  `;

  if (container) container.appendChild(root);

  const btnPrev = root.querySelector('[data-ls="prev"]');
  const btnNext = root.querySelector('[data-ls="next"]');
  const btnClose = root.querySelector('[data-ls="close"]');
  const selLayer = root.querySelector('[data-ls="select"]');
  const slider = root.querySelector('[data-ls="slider"]');
  const elDetailVal = root.querySelector('[data-ls="detail-val"]');
  const elDetailBadge = root.querySelector('[data-ls="detail-badge"]');
  const elMeta = root.querySelector('[data-ls="meta"]');
  const elSummary = root.querySelector('[data-ls="summary"]');
  const elStats = root.querySelector('[data-ls="stats"]');
  const canvasWrap = root.querySelector('[data-ls="canvas-wrap"]');
  const canvas = root.querySelector('[data-ls="canvas"]');
  const ctx = canvas.getContext("2d");

  let visible = false;
  let state = {
    layers: [],
    activeIndex: 0,
    example: null,
    probeResult: null,
    detailScale: 10,
    stepIdx: null,
    epoch: null,
    modelName: "",
  };

  let width = 800;
  let height = 500;
  let dpr = 1;
  let hoverPt = null;
  let hitTargets = []; // populated on every render for crisp local hover pills

  function resizeCanvas() {
    const rect = canvasWrap.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    width = rect.width;
    height = rect.height;
    canvas.width = Math.max(1, Math.round(width * dpr));
    canvas.height = Math.max(1, Math.round(height * dpr));
    render();
  }

  const ro = typeof ResizeObserver !== "undefined" ? new ResizeObserver(() => {
    if (visible) resizeCanvas();
  }) : null;
  if (ro) ro.observe(canvasWrap);

  function syncControls() {
    const layers = Array.isArray(state.layers) ? state.layers : [];
    const idx = layers.length > 0 ? clamp(state.activeIndex, 0, layers.length - 1) : 0;
    const layer = layers[idx] || null;

    // Populate select only if length or ids changed
    const sig = layers.map((l) => l.id || l.name).join("|");
    if (selLayer.dataset.sig !== sig) {
      selLayer.dataset.sig = sig;
      selLayer.innerHTML = layers.length === 0
        ? `<option value="0">Loading layers…</option>`
        : layers.map((l, i) => {
            const shape = fmtShape(l.output_shape);
            return `<option value="${i}">${i + 1}/${layers.length} · ${l.name || l.op_kind} ${shape}</option>`;
          }).join("");
    }
    selLayer.value = String(idx);
    btnPrev.disabled = layers.length === 0 || idx <= 0;
    btnNext.disabled = layers.length === 0 || idx >= layers.length - 1;

    const ds = clamp(Math.round(Number(state.detailScale) || 10), 4, 32);
    slider.value = String(ds);
    elDetailVal.textContent = String(ds);
    elDetailBadge.textContent = getDetailText(layer, ds);

    const metaParts = [];
    if (state.modelName) metaParts.push(state.modelName);
    if (state.stepIdx !== null && state.stepIdx !== undefined) metaParts.push(`step ${state.stepIdx}`);
    if (state.epoch !== null && state.epoch !== undefined) metaParts.push(`ep ${state.epoch}`);
    elMeta.textContent = metaParts.join(" · ");

    elSummary.textContent = describeLayer(layer, state.example, state.probeResult);

    if (layer) {
      const statsParts = [
        `${fmtShape(layer.input_shape)} → ${fmtShape(layer.output_shape)}`,
        `min ${fmtNum(layer.act_min)}`,
        `max ${fmtNum(layer.act_max)}`,
        `mean ${fmtNum(layer.act_mean)}`,
      ];
      if (Number.isFinite(layer.act_zero_pct)) {
        statsParts.push(`${layer.act_zero_pct.toFixed(1)}% zero`);
      }
      if (Number.isFinite(layer.params) && layer.params > 0) {
        statsParts.push(`${layer.params.toLocaleString()} params`);
      }
      elStats.textContent = statsParts.join("  ·  ");
    } else {
      elStats.textContent = "";
    }
  }

  // --- Shared canvas drawing helpers ---

  function drawSectionTitle(text, x, y, sub = "") {
    ctx.save();
    ctx.fillStyle = C.ink;
    ctx.font = `700 12px ${FONT_SANS}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "bottom";
    ctx.fillText(text, x, y);
    if (sub) {
      ctx.fillStyle = C.inkMuted;
      ctx.font = `500 10.5px ${FONT_MONO}`;
      ctx.fillText(sub, x, y + 14);
    }
    ctx.restore();
  }

  function drawGrid(grid, x, y, size, { diverging = false, showNums = false, maxAbs = null, min = null, max = null, borderColor = C.ruleStrong, hitLabel = "" } = {}) {
    if (!is2D(grid)) return null;
    const rows = grid.length;
    const cols = grid[0].length;
    const cellW = size / cols;
    const cellH = size / rows;
    const cell = Math.min(cellW, cellH);
    const drawW = cell * cols;
    const drawH = cell * rows;
    const gx = x + (size - drawW) * 0.5;
    const gy = y + (size - drawH) * 0.5;

    const r = gridRange(grid);
    const useMaxAbs = maxAbs !== null ? maxAbs : r.maxAbs;
    const useMin = min !== null ? min : r.min;
    const useMax = max !== null ? max : r.max;

    ctx.save();
    ctx.fillStyle = C.paperCell;
    ctx.fillRect(gx, gy, drawW, drawH);

    for (let rr = 0; rr < rows; rr++) {
      for (let cc = 0; cc < cols; cc++) {
        const v = Number(grid[rr][cc]);
        ctx.fillStyle = diverging
          ? divergingColor(v, useMaxAbs)
          : monoSlateColor(v, useMin, useMax);
        ctx.fillRect(gx + cc * cell, gy + rr * cell, cell, cell);
        if (cell >= 9) {
          ctx.strokeStyle = C.ruleFaint;
          ctx.lineWidth = 0.6;
          ctx.strokeRect(gx + cc * cell + 0.5, gy + rr * cell + 0.5, cell - 1, cell - 1);
        }
        if (showNums && cell >= 22) {
          const norm = diverging ? Math.abs(v) / Math.max(1e-5, useMaxAbs) : (v - useMin) / Math.max(1e-5, useMax - useMin);
          ctx.fillStyle = norm > 0.58 ? C.paperCell : C.ink;
          ctx.font = `600 ${clamp(cell * 0.30, 8, 12)}px ${FONT_MONO}`;
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(fmtNum(v, 1), gx + (cc + 0.5) * cell, gy + (rr + 0.5) * cell);
        }
      }
    }

    ctx.strokeStyle = borderColor;
    ctx.lineWidth = 1.2;
    ctx.strokeRect(gx + 0.5, gy + 0.5, drawW - 1, drawH - 1);
    ctx.restore();

    if (hitLabel) {
      hitTargets.push({ kind: "grid", x: gx, y: gy, w: drawW, h: drawH, grid, rows, cols, cell, label: hitLabel });
    }
    return { x: gx, y: gy, w: drawW, h: drawH, cell };
  }

  function drawHoverPill(text, px, py) {
    if (!text) return;
    ctx.save();
    ctx.font = `600 11.5px ${FONT_MONO}`;
    const tw = ctx.measureText(text).width;
    const pw = tw + 18;
    const ph = 26;
    const hx = clamp(px + 14, 12, width - pw - 12);
    const hy = clamp(py - ph - 10, 12, height - ph - 12);
    ctx.fillStyle = C.paperCell;
    ctx.strokeStyle = C.ink;
    ctx.lineWidth = 1.2;
    ctx.fillRect(hx, hy, pw, ph);
    ctx.strokeRect(hx + 0.5, hy + 0.5, pw - 1, ph - 1);
    ctx.fillStyle = C.ink;
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(text, hx + 9, hy + ph * 0.5 + 0.5);
    ctx.restore();
  }

  // --- Per-op stage renderers ---

  function renderInputStage(layer) {
    const grid = as2D(layer.out_preview) || as2D(layer.in_preview);
    if (!grid) {
      renderEmpty("No input image pixels available for this example.");
      return;
    }
    const maxSide = clamp(Math.min(width * 0.62, height * 0.72), 180, 560);
    const gx = (width - maxSide) * 0.5;
    const gy = (height - maxSide) * 0.5 + 10;

    const lbl = state.example?.label;
    drawSectionTitle(
      lbl !== undefined && lbl !== null ? `INPUT IMAGE · TRUE LABEL: ${lbl}` : "INPUT IMAGE",
      width * 0.5,
      gy - 28,
      `${grid.length}×${grid[0].length} pixels · hover to inspect exact brightness`
    );
    drawGrid(grid, gx, gy, maxSide, {
      diverging: false,
      showNums: false,
      borderColor: C.ink,
      hitLabel: "Pixel",
    });

    // Color scale legend below grid
    const ly = gy + maxSide + 18;
    ctx.save();
    ctx.font = `500 10.5px ${FONT_MONO}`;
    ctx.fillStyle = C.inkMuted;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(`min ${fmtNum(layer.act_min)} (paper)   ⟶   max ${fmtNum(layer.act_max)} (slate)`, width * 0.5, ly);
    ctx.restore();
  }

  function renderConvStage(layer) {
    const inGrid = as2D(layer.in_preview, 0);
    const kernels = is3D(layer.kernel_tiles) ? layer.kernel_tiles : [];
    const outMaps = as3D(layer.out_preview) || [];
    const cap = clamp(Math.round(Number(state.detailScale) || 10), 4, 32);

    const shownK = Math.min(cap, kernels.length);
    const shownOut = Math.min(cap, outMaps.length);
    const totalOut = Number(layer.total_out) || outMaps.length;
    const hiddenOut = Math.max(0, totalOut - shownOut);

    const padX = clamp(width * 0.04, 18, 46);
    const usableW = width - padX * 2;
    const colGap = clamp(usableW * 0.04, 20, 44);
    const colW = (usableW - colGap * 2) / 3;
    const topY = 64;
    const availH = Math.max(160, height - topY - 34);

    // Column 1: Input map
    const inX = padX;
    const inSize = clamp(Math.min(colW, availH * 0.88), 110, 340);
    drawSectionTitle("1. INPUT MAP", inX + colW * 0.5, 30, fmtShape(layer.input_shape));
    if (inGrid) {
      drawGrid(inGrid, inX + (colW - inSize) * 0.5, topY + (availH - inSize) * 0.5, inSize, {
        diverging: gridRange(inGrid).min < -1e-4,
        borderColor: C.ink,
        hitLabel: "Input pixel",
      });
    } else {
      ctx.fillStyle = C.inkFaint;
      ctx.font = `500 11px ${FONT_SANS}`;
      ctx.textAlign = "center";
      ctx.fillText("No input map", inX + colW * 0.5, topY + availH * 0.5);
    }

    // Arrow 1 -> 2
    drawArrow(ctx, inX + colW + 4, topY + availH * 0.5, inX + colW + colGap - 4, topY + availH * 0.5, C.inkMuted, 1.8, 8);

    // Column 2: Learned kernels grid
    const kX = inX + colW + colGap;
    drawSectionTitle(
      "2. LEARNED KERNELS",
      kX + colW * 0.5,
      30,
      shownK > 0 ? `${shownK} shown${kernels.length > shownK ? ` (+${kernels.length - shownK} hidden)` : ""}` : "filter weights"
    );
    drawTileMatrix(kernels.slice(0, shownK), kX, topY, colW, availH, {
      diverging: true,
      showNums: true,
      labelPrefix: "Kernel",
      footer: totalOut > shownK ? `+${totalOut - shownK} more kernels hidden` : "",
    });

    // Arrow 2 -> 3
    drawArrow(ctx, kX + colW + 4, topY + availH * 0.5, kX + colW + colGap - 4, topY + availH * 0.5, C.slate, 1.8, 8);

    // Column 3: Output feature maps grid
    const oX = kX + colW + colGap;
    drawSectionTitle(
      "3. OUTPUT FEATURE MAPS",
      oX + colW * 0.5,
      30,
      `${shownOut} of ${totalOut}${hiddenOut > 0 ? ` (+${hiddenOut} hidden)` : ""}`
    );
    drawTileMatrix(outMaps.slice(0, shownOut), oX, topY, colW, availH, {
      diverging: false,
      showNums: false,
      labelPrefix: "Map",
      footer: hiddenOut > 0 ? `+${hiddenOut} more maps hidden` : "",
    });
  }

  function drawTileMatrix(tiles, x, y, w, h, { diverging = false, showNums = false, labelPrefix = "Tile", footer = "" } = {}) {
    if (!tiles || tiles.length === 0) {
      ctx.save();
      ctx.fillStyle = C.inkFaint;
      ctx.font = `500 11px ${FONT_SANS}`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText("No tiles available", x + w * 0.5, y + h * 0.5);
      ctx.restore();
      return;
    }

    const n = tiles.length;
    const cols = Math.ceil(Math.sqrt(n * (w / Math.max(1, h))));
    const rows = Math.ceil(n / cols);
    const gap = 8;
    const footH = footer ? 22 : 0;
    const maxTileW = (w - gap * (cols - 1)) / cols;
    const maxTileH = (h - footH - gap * (rows - 1)) / rows;
    const tileSize = clamp(Math.min(maxTileW, maxTileH), 20, 120);
    const totalW = cols * tileSize + (cols - 1) * gap;
    const totalH = rows * tileSize + (rows - 1) * gap;
    const startX = x + (w - totalW) * 0.5;
    const startY = y + (h - footH - totalH) * 0.5;

    for (let i = 0; i < n; i++) {
      const r = Math.floor(i / cols);
      const c = i % cols;
      const tx = startX + c * (tileSize + gap);
      const ty = startY + r * (tileSize + gap);
      const tile = tiles[i];
      drawGrid(tile, tx, ty, tileSize, {
        diverging,
        showNums: showNums && tileSize >= 66,
        borderColor: C.ruleStrong,
        hitLabel: `${labelPrefix} #${i}`,
      });
    }

    if (footer) {
      ctx.save();
      ctx.fillStyle = C.inkFaint;
      ctx.font = `600 10.5px ${FONT_MONO}`;
      ctx.textAlign = "center";
      ctx.textBaseline = "bottom";
      ctx.fillText(footer, x + w * 0.5, y + h);
      ctx.restore();
    }
  }

  function renderPoolStage(layer) {
    const inGrid = as2D(layer.in_preview, 0);
    const outGrid = as2D(layer.out_preview, 0);
    if (!inGrid && !outGrid) {
      renderEmpty("No pooling grids available for this layer.");
      return;
    }

    const gap = clamp(width * 0.08, 44, 110);
    const maxSide = clamp(Math.min((width - gap - 80) * 0.48, height - 120), 140, 420);
    const totalW = maxSide * 2 + gap;
    const startX = (width - totalW) * 0.5;
    const topY = (height - maxSide) * 0.5 + 14;

    if (inGrid) {
      drawSectionTitle("BEFORE POOLING", startX + maxSide * 0.5, topY - 26, `${inGrid.length}×${inGrid[0].length}`);
      const box = drawGrid(inGrid, startX, topY, maxSide, {
        diverging: gridRange(inGrid).min < -1e-4,
        showNums: inGrid.length <= 8,
        borderColor: C.ink,
        hitLabel: "Before",
      });
      // Highlight top-left 2×2 pooling window clearly
      if (box && inGrid.length >= 2 && inGrid[0].length >= 2) {
        ctx.save();
        ctx.strokeStyle = C.ochre;
        ctx.lineWidth = 2.6;
        ctx.strokeRect(box.x, box.y, box.cell * 2, box.cell * 2);
        ctx.restore();
      }
    }

    drawArrow(ctx, startX + maxSide + 10, topY + maxSide * 0.5, startX + maxSide + gap - 10, topY + maxSide * 0.5, C.sage, 2.2, 9);

    if (outGrid) {
      const ox = startX + maxSide + gap;
      drawSectionTitle("AFTER POOLING", ox + maxSide * 0.5, topY - 26, `${outGrid.length}×${outGrid[0].length}`);
      drawGrid(outGrid, ox, topY, maxSide, {
        diverging: gridRange(outGrid).min < -1e-4,
        showNums: outGrid.length <= 8,
        borderColor: C.sage,
        hitLabel: "After",
      });
    }
  }

  function renderActivationStage(layer) {
    const inVals = flattenNumbers(layer.in_preview).slice(0, 24);
    const outVals = flattenNumbers(layer.out_preview).slice(0, 24);
    if (inVals.length === 0 && outVals.length === 0) {
      renderEmpty("No activation values recorded for this layer.");
      return;
    }

    const padX = clamp(width * 0.05, 24, 56);
    const colGap = clamp(width * 0.04, 22, 42);
    const colW = (width - padX * 2 - colGap * 2) / 3;
    const panelH = clamp(height * 0.62, 180, 380);
    const panelY = (height - panelH) * 0.5 + 10;

    drawBarStrip(inVals, padX, panelY, colW, panelH, "BEFORE ACTIVATION", "raw values", C.slate);

    // Center: crisp activation curve
    const cx = padX + colW + colGap;
    drawActivationCurve(layer.module_type || "ReLU", cx, panelY, colW, panelH);

    // Right: After activation
    const rx = cx + colW + colGap;
    const zp = Number.isFinite(layer.act_zero_pct) ? `${layer.act_zero_pct.toFixed(1)}% turned off` : "after";
    drawBarStrip(outVals, rx, panelY, colW, panelH, "AFTER ACTIVATION", zp, C.sage);
  }

  function drawBarStrip(vals, x, y, w, h, title, sub, color) {
    drawSectionTitle(title, x + w * 0.5, y - 24, sub);
    ctx.save();
    ctx.fillStyle = C.paperCell;
    ctx.fillRect(x, y, w, h);
    ctx.strokeStyle = C.rule;
    ctx.lineWidth = 1;
    ctx.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1);

    if (vals.length === 0) {
      ctx.restore();
      return;
    }

    let maxAbs = 0.05;
    for (const v of vals) maxAbs = Math.max(maxAbs, Math.abs(v));
    const pad = 16;
    const midY = y + h * 0.54;
    const maxBarH = h * 0.40;
    const slotW = (w - pad * 2) / vals.length;
    const barW = Math.max(3, slotW * 0.72);

    ctx.strokeStyle = C.ruleStrong;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x + pad - 4, midY);
    ctx.lineTo(x + w - pad + 4, midY);
    ctx.stroke();

    for (let i = 0; i < vals.length; i++) {
      const v = vals[i];
      const bh = (v / maxAbs) * maxBarH;
      const bx = x + pad + i * slotW + (slotW - barW) * 0.5;
      ctx.fillStyle = v < 0 ? C.vermilion : Math.abs(v) < 1e-6 ? C.ruleStrong : color;
      if (Math.abs(bh) >= 1.5) {
        ctx.fillRect(bx, bh >= 0 ? midY - bh : midY, barW, Math.abs(bh));
      } else {
        ctx.fillRect(bx, midY - 1, barW, 2);
      }
      hitTargets.push({
        kind: "bar",
        x: bx,
        y: y + pad,
        w: barW,
        h: h - pad * 2,
        text: `${title} [${i}] = ${fmtNum(v, 3)}`,
      });
    }
    ctx.restore();
  }

  function drawActivationCurve(modType, x, y, w, h) {
    const kind = String(modType || "relu").toLowerCase();
    const fn = (t) => {
      if (kind.includes("leaky")) return t >= 0 ? t : 0.15 * t;
      if (kind.includes("gelu")) return 0.5 * t * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (t + 0.044715 * t * t * t)));
      if (kind.includes("sigmoid")) return 1 / (1 + Math.exp(-t * 2));
      if (kind.includes("tanh")) return Math.tanh(t);
      return Math.max(0, t);
    };

    drawSectionTitle(`${modType} CURVE`, x + w * 0.5, y - 24, "squashes negative values");
    ctx.save();
    ctx.fillStyle = C.paperCell;
    ctx.fillRect(x, y, w, h);
    ctx.strokeStyle = C.rule;
    ctx.lineWidth = 1;
    ctx.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1);

    const cx = x + w * 0.5;
    const cy = y + h * 0.54;
    ctx.strokeStyle = C.ruleStrong;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x + 14, cy);
    ctx.lineTo(x + w - 14, cy);
    ctx.moveTo(cx, y + 16);
    ctx.lineTo(cx, y + h - 16);
    ctx.stroke();

    ctx.strokeStyle = C.ochre;
    ctx.lineWidth = 2.6;
    ctx.beginPath();
    const steps = 60;
    for (let i = 0; i <= steps; i++) {
      const t = -2.2 + (i / steps) * 4.4;
      const out = fn(t);
      const px = cx + (t / 2.4) * (w * 0.42);
      const py = cy - (out / 2.4) * (h * 0.42);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.restore();
  }

  function renderBeforeAfterStage(layer) {
    const inGrid = as2D(layer.in_preview, 0);
    const outGrid = as2D(layer.out_preview, 0);
    if (inGrid && outGrid) {
      renderPoolStage(layer);
      return;
    }
    const inVals = flattenNumbers(layer.in_preview).slice(0, 32);
    const outVals = flattenNumbers(layer.out_preview).slice(0, 32);
    const padX = clamp(width * 0.06, 28, 64);
    const gap = 46;
    const colW = (width - padX * 2 - gap) * 0.5;
    const panelH = clamp(height * 0.62, 180, 380);
    const panelY = (height - panelH) * 0.5 + 10;

    if (inVals.length > 0 && outVals.length > 0) {
      drawBarStrip(inVals, padX, panelY, colW, panelH, "BEFORE", fmtShape(layer.input_shape), C.slate);
      drawArrow(ctx, padX + colW + 8, panelY + panelH * 0.5, padX + colW + gap - 8, panelY + panelH * 0.5, C.inkMuted, 2, 8);
      drawBarStrip(outVals, padX + colW + gap, panelY, colW, panelH, "AFTER", fmtShape(layer.output_shape), C.sage);
    } else if (outVals.length > 0) {
      drawBarStrip(outVals, padX + colW * 0.25, panelY, width - padX * 2 - colW * 0.5, panelH, `${layer.module_type || layer.name}`.toUpperCase(), fmtShape(layer.output_shape), C.slate);
    } else if (outGrid) {
      const sz = clamp(Math.min(width * 0.6, height * 0.72), 180, 480);
      drawSectionTitle(layer.name || "LAYER OUTPUT", width * 0.5, (height - sz) * 0.5 - 18, fmtShape(layer.output_shape));
      drawGrid(outGrid, (width - sz) * 0.5, (height - sz) * 0.5 + 12, sz, {
        diverging: gridRange(outGrid).min < -1e-4,
        borderColor: C.ink,
        hitLabel: "Value",
      });
    } else {
      renderEmpty(`Layer ${layer.name || layer.op_kind}: ${fmtShape(layer.input_shape)} → ${fmtShape(layer.output_shape)}`);
    }
  }

  function renderLinearOrHeadStage(layer, isHead) {
    const inRaw = is1D(layer.in_preview) ? layer.in_preview : flattenNumbers(layer.in_preview);
    const outRaw = is1D(layer.out_preview) ? layer.out_preview : flattenNumbers(layer.out_preview);
    const wSlice = is2D(layer.weight_slice) ? layer.weight_slice : [];
    const bSlice = is1D(layer.bias_slice) ? layer.bias_slice : [];
    const probs = isHead && is1D(state.probeResult?.probs) ? state.probeResult.probs : null;

    const cap = clamp(Math.round(Number(state.detailScale) || 10), 4, 32);
    const showIn = Math.max(1, Math.min(cap, inRaw.length || 1, wSlice[0]?.length || inRaw.length || 1));
    const showOut = isHead
      ? Math.min(10, probs?.length || outRaw.length || 10)
      : Math.max(1, Math.min(cap, outRaw.length || 1, wSlice.length || outRaw.length || 1));

    const totalIn = Number(layer.total_in) || inRaw.length || showIn;
    const totalOut = Number(layer.total_out) || outRaw.length || showOut;
    const hidIn = Math.max(0, totalIn - showIn);
    const hidOut = Math.max(0, totalOut - showOut);

    const padX = clamp(width * 0.14, 72, 180);
    const topY = isHead ? 92 : 64;
    const botY = height - 42;
    const usableH = Math.max(120, botY - topY);

    const leftX = padX;
    const rightX = width - padX;
    const inStep = showIn > 1 ? usableH / (showIn - 1) : 0;
    const outStep = showOut > 1 ? usableH / (showOut - 1) : 0;
    const inR = clamp(Math.min(showIn > 1 ? inStep * 0.36 : 20, 20), 6, 20);
    const outR = clamp(Math.min(showOut > 1 ? outStep * 0.38 : 22, isHead ? 24 : 20), 7, isHead ? 24 : 20);

    const inputs = [];
    for (let i = 0; i < showIn; i++) {
      inputs.push({
        x: leftX,
        y: showIn > 1 ? topY + i * inStep : topY + usableH * 0.5,
        r: inR,
        val: Number(inRaw[i] ?? 0),
        idx: i,
        label: `x${i}`,
      });
    }

    const outputs = [];
    for (let j = 0; j < showOut; j++) {
      outputs.push({
        x: rightX,
        y: showOut > 1 ? topY + j * outStep : topY + usableH * 0.5,
        r: outR,
        val: Number(outRaw[j] ?? 0),
        bias: Number(bSlice[j] ?? 0),
        prob: probs ? Number(probs[j] ?? 0) : null,
        idx: j,
        label: isHead ? `${j}` : `h${j}`,
      });
    }

    // Build real weight edges
    const edges = [];
    let maxAbsW = 0.01;
    for (let j = 0; j < showOut; j++) {
      const row = wSlice[j] || [];
      for (let i = 0; i < showIn; i++) {
        const w = Number(row[i] ?? 0);
        if (Math.abs(w) > maxAbsW) maxAbsW = Math.abs(w);
        edges.push({
          x1: inputs[i].x,
          y1: inputs[i].y,
          x2: outputs[j].x,
          y2: outputs[j].y,
          w,
          srcIdx: i,
          dstIdx: j,
          src: inputs[i],
          dst: outputs[j],
        });
      }
    }

    // Determine hover item BEFORE drawing so we can isolate connections
    let hovered = null;
    if (hoverPt) {
      for (const n of outputs) {
        if (Math.hypot(hoverPt.x - n.x, hoverPt.y - n.y) <= n.r + 5) {
          hovered = { kind: "output", node: n };
          break;
        }
      }
      if (!hovered) {
        for (const n of inputs) {
          if (Math.hypot(hoverPt.x - n.x, hoverPt.y - n.y) <= n.r + 5) {
            hovered = { kind: "input", node: n };
            break;
          }
        }
      }
      if (!hovered) {
        let bestD = 7;
        for (const e of edges) {
          const d = distToSegment(hoverPt.x, hoverPt.y, e.x1, e.y1, e.x2, e.y2);
          if (d < bestD) {
            bestD = d;
            hovered = { kind: "edge", edge: e };
          }
        }
      }
    }

    // Head verdict banner at top
    if (isHead && state.probeResult) {
      const pred = state.probeResult.prediction;
      const conf = Number.isFinite(state.probeResult.confidence) ? Math.round(state.probeResult.confidence * 100) : null;
      const trueLbl = state.example?.label;
      const hasTruth = trueLbl !== undefined && trueLbl !== null;
      const isRight = hasTruth && Number(pred) === Number(trueLbl);
      const verdict = hasTruth ? (isRight ? "RIGHT" : "WRONG") : "";
      const txt = `GUESS: ${pred}${conf !== null ? ` (${conf}%)` : ""}${verdict ? `  ·  ${verdict}` : ""}${hasTruth && !isRight ? ` (true: ${trueLbl})` : ""}`;
      ctx.save();
      ctx.font = `700 13.5px ${FONT_MONO}`;
      const bw = ctx.measureText(txt).width + 28;
      const bx = (width - bw) * 0.5;
      const by = 18;
      ctx.fillStyle = hasTruth ? (isRight ? C.sageSoft : C.vermilionSoft) : C.slateSoft;
      ctx.strokeStyle = hasTruth ? (isRight ? C.sage : C.vermilion) : C.slate;
      ctx.lineWidth = 1.6;
      ctx.fillRect(bx, by, bw, 32);
      ctx.strokeRect(bx + 0.5, by + 0.5, bw - 1, 31);
      ctx.fillStyle = hasTruth ? (isRight ? C.sage : C.vermilion) : C.slate;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(txt, width * 0.5, by + 16.5);
      ctx.restore();
    } else {
      drawSectionTitle(
        (layer.name || "LINEAR LAYER").toUpperCase(),
        width * 0.5,
        28,
        `slate = positive weight (+)  ·  vermilion = negative weight (−)`
      );
    }

    // Column labels
    ctx.save();
    ctx.fillStyle = C.inkMuted;
    ctx.font = `700 10.5px ${FONT_SANS}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "bottom";
    ctx.fillText(`INPUTS (${showIn}/${totalIn})`, leftX, topY - inR - 8);
    ctx.fillText(isHead ? "DIGIT SCORES (0–9)" : `OUTPUTS (${showOut}/${totalOut})`, rightX, topY - outR - 8);
    ctx.restore();

    // Draw edges
    ctx.save();
    for (const e of edges) {
      const match =
        !hovered ||
        (hovered.kind === "input" && e.srcIdx === hovered.node.idx) ||
        (hovered.kind === "output" && e.dstIdx === hovered.node.idx) ||
        (hovered.kind === "edge" && e.srcIdx === hovered.edge.srcIdx && e.dstIdx === hovered.edge.dstIdx);

      const mag = clamp(Math.abs(e.w) / maxAbsW, 0.05, 1);
      ctx.strokeStyle = e.w >= 0 ? C.slate : C.vermilion;
      ctx.globalAlpha = hovered ? (match ? 0.94 : 0.06) : (0.14 + mag * 0.54);
      ctx.lineWidth = hovered && match ? clamp(1.3 + mag * 3.2, 1.5, 4.4) : clamp(0.6 + mag * 2.2, 0.6, 2.8);
      ctx.beginPath();
      ctx.moveTo(e.x1, e.y1);
      ctx.lineTo(e.x2, e.y2);
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
    ctx.restore();

    // Input neuron circles
    const maxInAbs = Math.max(0.1, ...inputs.map((n) => Math.abs(n.val)));
    for (const n of inputs) {
      const isSel = hovered?.kind === "input" && hovered.node.idx === n.idx;
      const isDim = hovered?.kind === "input" && !isSel;
      ctx.save();
      ctx.globalAlpha = isDim ? 0.3 : 1;
      ctx.fillStyle = isSel ? C.ochreSoft : divergingColor(n.val, maxInAbs);
      ctx.strokeStyle = isSel ? C.ochre : C.ink;
      ctx.lineWidth = isSel ? 2.4 : 1.3;
      ctx.beginPath();
      ctx.arc(n.x, n.y, n.r, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = C.inkMuted;
      ctx.font = `600 10.5px ${FONT_MONO}`;
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText(`${n.label} = ${fmtNum(n.val, 2)}`, n.x - n.r - 8, n.y);
      ctx.restore();
    }

    // Output neuron circles
    const maxOutAbs = Math.max(0.1, ...outputs.map((n) => Math.abs(n.val)));
    const winnerIdx = isHead && probs ? probs.indexOf(Math.max(...probs)) : -1;
    for (const n of outputs) {
      const isSel = hovered?.kind === "output" && hovered.node.idx === n.idx;
      const isWinner = isHead && n.idx === winnerIdx;
      const isDim = hovered?.kind === "output" && !isSel;
      ctx.save();
      ctx.globalAlpha = isDim ? 0.3 : 1;
      if (isHead && n.prob !== null) {
        ctx.fillStyle = `rgba(61, 107, 82, ${(0.06 + n.prob * 0.86).toFixed(3)})`;
      } else {
        ctx.fillStyle = isSel ? C.ochreSoft : divergingColor(n.val, maxOutAbs);
      }
      ctx.strokeStyle = isSel ? C.ochre : isWinner ? C.sage : C.ink;
      ctx.lineWidth = isSel || isWinner ? 2.5 : 1.3;
      ctx.beginPath();
      ctx.arc(n.x, n.y, n.r, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      if (isHead && n.r >= 13) {
        ctx.fillStyle = n.prob !== null && n.prob > 0.55 ? C.paperCell : C.ink;
        ctx.font = `700 ${clamp(n.r * 0.72, 11, 16)}px ${FONT_MONO}`;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(n.label, n.x, n.y + 0.5);
      }

      ctx.fillStyle = isWinner ? C.sage : C.ink;
      ctx.font = `${isWinner ? "700" : "600"} 10.5px ${FONT_MONO}`;
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      const labelTxt = isHead && n.prob !== null
        ? `${(n.prob * 100).toFixed(1)}%  (logit ${fmtNum(n.val, 2)})`
        : `${n.label} = ${fmtNum(n.val, 2)} (b ${fmtSigned(n.bias, 2)})`;
      ctx.fillText(labelTxt, n.x + n.r + 8, n.y);
      ctx.restore();
    }

    // Hidden neuron counts
    ctx.save();
    ctx.fillStyle = C.inkFaint;
    ctx.font = `600 10.5px ${FONT_MONO}`;
    ctx.textBaseline = "bottom";
    if (hidIn > 0) {
      ctx.textAlign = "left";
      ctx.fillText(`+${hidIn} inputs hidden`, leftX - 40, height - 12);
    }
    if (hidOut > 0) {
      ctx.textAlign = "right";
      ctx.fillText(`+${hidOut} outputs hidden`, rightX + 40, height - 12);
    }
    ctx.restore();

    // Hover pill readout
    if (hovered && hoverPt) {
      if (hovered.kind === "edge") {
        const e = hovered.edge;
        const txt = `x = ${fmtNum(e.src.val, 2)}  ×  w = ${fmtSigned(e.w, 2)}  +  b = ${fmtSigned(e.dst.bias, 2)}  →  out = ${fmtNum(e.dst.val, 2)}`;
        drawHoverPill(txt, hoverPt.x, hoverPt.y);
      } else if (hovered.kind === "input") {
        drawHoverPill(`${hovered.node.label} = ${fmtNum(hovered.node.val, 3)}  (feeds ${showOut} shown outputs)`, hoverPt.x, hoverPt.y);
      } else if (hovered.kind === "output") {
        const n = hovered.node;
        const txt = isHead && n.prob !== null
          ? `Digit ${n.label}: ${(n.prob * 100).toFixed(1)}%  ·  logit ${fmtNum(n.val, 2)}  ·  bias ${fmtSigned(n.bias, 2)}`
          : `${n.label} = ${fmtNum(n.val, 3)}  ·  bias ${fmtSigned(n.bias, 3)}`;
        drawHoverPill(txt, hoverPt.x, hoverPt.y);
      }
    }
  }

  function renderEmpty(msg) {
    ctx.save();
    ctx.fillStyle = C.inkMuted;
    ctx.font = `500 14px ${FONT_SANS}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(msg, width * 0.5, height * 0.5);
    ctx.restore();
  }

  function render() {
    if (!ctx || width <= 0 || height <= 0) return;
    ctx.save();
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = C.paper;
    ctx.fillRect(0, 0, width, height);

    hitTargets = [];
    const layers = Array.isArray(state.layers) ? state.layers : [];
    if (layers.length === 0) {
      renderEmpty("Running real data through this example…");
      ctx.restore();
      return;
    }

    const idx = clamp(state.activeIndex, 0, layers.length - 1);
    const layer = layers[idx];
    const op = String(layer?.op_kind || "other").toLowerCase();

    if (op === "input") {
      renderInputStage(layer);
    } else if (op === "conv") {
      renderConvStage(layer);
    } else if (op === "pool") {
      renderPoolStage(layer);
    } else if (op === "activation") {
      renderActivationStage(layer);
    } else if (op === "linear") {
      renderLinearOrHeadStage(layer, false);
    } else if (op === "head") {
      renderLinearOrHeadStage(layer, true);
    } else {
      renderBeforeAfterStage(layer);
    }

    // Hover pill for grid / bar targets
    if (hoverPt && op !== "linear" && op !== "head") {
      for (let i = hitTargets.length - 1; i >= 0; i--) {
        const t = hitTargets[i];
        if (hoverPt.x >= t.x && hoverPt.x <= t.x + t.w && hoverPt.y >= t.y && hoverPt.y <= t.y + t.h) {
          if (t.kind === "grid") {
            const c = clamp(Math.floor((hoverPt.x - t.x) / t.cell), 0, t.cols - 1);
            const r = clamp(Math.floor((hoverPt.y - t.y) / t.cell), 0, t.rows - 1);
            const v = Number(t.grid[r][c]);
            drawHoverPill(`${t.label} [${r},${c}] = ${fmtNum(v, 3)}`, hoverPt.x, hoverPt.y);
          } else if (t.kind === "bar") {
            drawHoverPill(t.text, hoverPt.x, hoverPt.y);
          }
          break;
        }
      }
    }

    ctx.restore();
  }

  // --- Events ---
  btnPrev.addEventListener("click", () => onPrev?.());
  btnNext.addEventListener("click", () => onNext?.());
  btnClose.addEventListener("click", () => onClose?.());
  selLayer.addEventListener("change", () => onSelectLayer?.(Number(selLayer.value)));
  slider.addEventListener("input", () => {
    const val = clamp(Number(slider.value) || 10, 4, 32);
    state.detailScale = val;
    syncControls();
    render();
    onDetailChange?.(val);
  });

  canvas.addEventListener("pointermove", (e) => {
    const rect = canvas.getBoundingClientRect();
    hoverPt = { x: e.clientX - rect.left, y: e.clientY - rect.top };
    render();
  });
  canvas.addEventListener("pointerleave", () => {
    hoverPt = null;
    render();
  });

  return {
    setVisible(bool) {
      visible = Boolean(bool);
      root.style.display = visible ? "flex" : "none";
      if (visible) {
        hoverPt = null;
        requestAnimationFrame(() => {
          resizeCanvas();
          syncControls();
          render();
        });
      }
    },

    update(next = {}) {
      state = { ...state, ...next };
      syncControls();
      if (visible) {
        resizeCanvas();
      }
    },
  };
}
