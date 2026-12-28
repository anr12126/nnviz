/**
 * Pure DPR-scaled vector Canvas2D infinite-zoom neural network scene (v0.5).
 * Warm drafting-paper aesthetic: zero boxes, zero blur/glow/neon, real data only.
 */

const C = {
  paper: "#F5F2EB",
  paperCell: "#FAF8F3",
  paperElevated: "#EFECE4",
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
  ochreSoft: "rgba(184, 134, 11, 0.18)",
  sage: "#3D6B52",
  sageSoft: "rgba(61, 107, 82, 0.16)",
};

const FONT_MONO = '"SF Mono", "JetBrains Mono", ui-monospace, Menlo, monospace';
const FONT_SANS = '"Inter", "Helvetica Neue", Helvetica, Arial, system-ui, sans-serif';

const FORMULA_LEGEND_FULL = [
  { label: "input", color: C.ink },
  { label: "weight (+/−)", color: C.slate },
  { label: "bias", color: C.ochre },
  { label: "output", color: C.sage },
];

// --- Pure numeric helpers ---

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function fmtShape(shape) {
  return Array.isArray(shape) && shape.length ? `[${shape.join("×")}]` : "—";
}

function fmtNum(v, digits = 2) {
  if (!Number.isFinite(v)) return "0";
  const abs = Math.abs(v);
  if (abs < 1e-9) return "0";
  const sign = v < 0 ? "−" : "";
  if (abs < 0.01) {
    const exp = Math.floor(Math.log10(abs));
    const mant = abs / Math.pow(10, exp);
    return `${sign}${mant.toFixed(1)}e${exp}`;
  }
  if (abs >= 100) return `${sign}${abs.toFixed(0)}`;
  if (abs >= 10) return `${sign}${abs.toFixed(1)}`;
  return `${sign}${abs.toFixed(digits)}`;
}

function fmtSignedInline(v, digits = 2) {
  if (!Number.isFinite(v)) return "0.00";
  const abs = Math.abs(v);
  return v < 0 ? `(−${abs.toFixed(digits)})` : abs.toFixed(digits);
}

function is1D(a) {
  return Array.isArray(a) && a.length > 0 && !Array.isArray(a[0]);
}

function is2D(a) {
  return Array.isArray(a) && a.length > 0 && Array.isArray(a[0]) && !Array.isArray(a[0][0]);
}

function is3D(a) {
  return Array.isArray(a) && a.length > 0 && Array.isArray(a[0]) && Array.isArray(a[0][0]);
}

function to3D(preview) {
  if (is3D(preview)) return preview;
  if (is2D(preview)) return [preview];
  return [];
}

function to1D(preview) {
  if (is1D(preview)) return preview;
  const out = [];
  const walk = (x) => {
    if (Array.isArray(x)) for (let i = 0; i < x.length; i++) walk(x[i]);
    else if (typeof x === "number" && Number.isFinite(x)) out.push(x);
  };
  walk(preview);
  return out;
}

function layerMaxAbs(layer, item = null) {
  let mx = 0;
  if (item) {
    if (Array.isArray(item.maps) && item.maps.length > 0) {
      for (const m of item.maps) {
        if (!is2D(m?.grid)) continue;
        for (let r = 0; r < m.grid.length; r++) {
          for (let c = 0; c < m.grid[r].length; c++) {
            const v = Math.abs(Number(m.grid[r][c]) || 0);
            if (v > mx) mx = v;
          }
        }
      }
    }
    if (Array.isArray(item.bars) && item.bars.length > 0) {
      for (const b of item.bars) {
        const v = Math.abs(Number(b?.val) || 0);
        if (v > mx) mx = v;
      }
    }
    if (Array.isArray(item.neurons) && item.neurons.length > 0) {
      for (const n of item.neurons) {
        const v = Math.abs(Number(n?.val) || 0);
        if (v > mx) mx = v;
      }
    }
  }
  if (mx > 1e-4) return mx;
  const mn = Number.isFinite(layer?.act_min) ? Math.abs(layer.act_min) : 0;
  const ma = Number.isFinite(layer?.act_max) ? Math.abs(layer.act_max) : 0;
  return Math.max(mn, ma, 0.05);
}

function divFill(val, maxAbs) {
  const n = clamp(val / Math.max(1e-5, maxAbs), -1, 1);
  if (Math.abs(n) < 0.02) return { bg: C.paperCell, fg: C.ink, dark: false };
  if (n > 0) {
    const a = 0.08 + n * 0.84;
    return { bg: `rgba(47, 93, 138, ${a.toFixed(3)})`, fg: n > 0.56 ? C.paperCell : C.ink, dark: n > 0.56 };
  }
  const a = 0.08 + Math.abs(n) * 0.84;
  return { bg: `rgba(201, 74, 46, ${a.toFixed(3)})`, fg: Math.abs(n) > 0.56 ? C.paperCell : C.ink, dark: Math.abs(n) > 0.56 };
}

function distToSeg(px, py, x1, y1, x2, y2) {
  const dx = x2 - x1;
  const dy = y2 - y1;
  const lenSq = dx * dx + dy * dy;
  if (lenSq < 1e-6) return Math.hypot(px - x1, py - y1);
  const t = clamp(((px - x1) * dx + (py - y1) * dy) / lenSq, 0, 1);
  return Math.hypot(px - (x1 + t * dx), py - (y1 + t * dy));
}

function drawArrow(ctx, x1, y1, x2, y2, color, lw, head) {
  const ang = Math.atan2(y2 - y1, x2 - x1);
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
  ctx.lineTo(x2 - head * Math.cos(ang - 0.52), y2 - head * Math.sin(ang - 0.52));
  ctx.lineTo(x2 - head * Math.cos(ang + 0.52), y2 - head * Math.sin(ang + 0.52));
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

function detailCaps(detail) {
  switch (String(detail || "medium").toLowerCase()) {
    case "low": return { maps: 6, vec: 8, kDepth: 3 };
    case "high": return { maps: 24, vec: 24, kDepth: 8 };
    case "full": return { maps: 64, vec: 64, kDepth: 16 };
    default: return { maps: 12, vec: 14, kDepth: 4 };
  }
}

// ===========================================================================
// Layout Builder: deterministic left-to-right world coordinates (no boxes)
// ===========================================================================

export function buildLayout(layers, { detail = "medium" } = {}) {
  const list = Array.isArray(layers) ? layers : [];
  const caps = detailCaps(detail);
  const items = [];
  const connections = [];

  let cursorX = 0;
  let minY = -80;
  let maxY = 80;
  const layerGap = 150;

  for (let idx = 0; idx < list.length; idx++) {
    const layer = list[idx];
    const op = String(layer?.op_kind || "other").toLowerCase();
    const outMaps = to3D(layer?.out_preview);
    const inMaps = to3D(layer?.in_preview);
    const outVec = to1D(layer?.out_preview);
    const inVec = to1D(layer?.in_preview);

    const item = {
      index: idx,
      layer,
      op,
      x: cursorX,
      y: 0,
      w: 0,
      h: 0,
      topY: 0,
      botY: 0,
      centerY: 0,
      // geometry populated per op
      maps: [],      // [{ ch, grid, x, y, rows, cols, cell }]
      kernels: [],   // [{ ch, grid, x, y, rows, cols, cell }]
      slabIn: null,  // 3D input volume geometry for C_in > 1 conv
      slabK: null,   // 3D kernel volume geometry for C_in > 1 conv
      neurons: [],   // [{ i, x, y, r, val, bias, label }]
      bars: [],      // [{ i, x, y, w, h, val, inVal }]
      edges: [],     // [{ x1, y1, x2, y2, w, srcIdx, dstIdx }]
      hiddenMaps: 0,
      hiddenNeurons: 0,
      hiddenDepth: 0,
    };

    if (op === "input" || op === "standardize") {
      const grid = outMaps[0] || inMaps[0];
      const rows = grid?.length || 28;
      const cols = grid?.[0]?.length || 28;
      const cell = clamp(320 / Math.max(rows, cols, 1), 6, 18);
      const gw = cols * cell;
      const gh = rows * cell;
      item.w = gw;
      item.h = gh;
      item.maps.push({ ch: 0, grid: grid || [], x: cursorX, y: -gh * 0.5, rows, cols, cell });
    } else if (op === "conv") {
      const inCh = Number(layer?.in_channels) || (inMaps.length > 0 ? inMaps.length : 1);
      const totalOut = Number(layer?.total_out) || outMaps.length || 1;
      const kVol = is3D(layer?.kernel_volume) ? layer.kernel_volume : [];
      const kTiles = is3D(layer?.kernel_tiles) ? layer.kernel_tiles : [];
      const kRows = kVol[0]?.length || kTiles[0]?.length || 3;
      const kCols = kVol[0]?.[0]?.length || kTiles[0]?.[0]?.length || 3;
      const is3DConv = inCh > 1 && (kVol.length > 1 || inMaps.length > 1);

      let subX = cursorX;
      if (is3DConv) {
        // Isometric 3D drafting slabs: Input Volume -> Kernel Volume -> Output Maps
        const depthSlicesIn = Math.min(inMaps.length || 1, caps.kDepth);
        const depthSlicesK = Math.min(kVol.length || 1, caps.kDepth);
        const depthStep = 13;
        const inRows = inMaps[0]?.length || 14;
        const inCols = inMaps[0]?.[0]?.length || 14;
        const inCell = clamp(128 / Math.max(inRows, inCols, 1), 4.5, 11);
        const inW = inCols * inCell;
        const inH = inRows * inCell;
        const inOff = (depthSlicesIn - 1) * depthStep;
        item.slabIn = {
          x: subX,
          y: -inH * 0.5 + inOff * 0.35,
          rows: inRows,
          cols: inCols,
          cell: inCell,
          w: inW,
          h: inH,
          slices: inMaps.slice(0, depthSlicesIn),
          depthStep,
          totalDepth: inCh,
        };
        subX += inW + inOff + 46;

        const kCell = clamp(92 / Math.max(kRows, kCols, 1), 16, 30);
        const kW = kCols * kCell;
        const kH = kRows * kCell;
        const kOff = (depthSlicesK - 1) * depthStep;
        item.slabK = {
          x: subX,
          y: -kH * 0.5 + kOff * 0.35,
          rows: kRows,
          cols: kCols,
          cell: kCell,
          w: kW,
          h: kH,
          slices: (kVol.length ? kVol : kTiles).slice(0, depthSlicesK),
          depthStep,
          totalDepth: inCh,
        };
        item.hiddenDepth = Math.max(0, inCh - depthSlicesK);
        subX += kW + kOff + 54;
      } else {
        // Simple 2D kernel matrix column for C_in === 1
        const showK = Math.min(kTiles.length || 1, Math.min(caps.maps, 8));
        const kCell = clamp(82 / Math.max(kRows, kCols, 1), 14, 24);
        const kW = kCols * kCell;
        const kH = kRows * kCell;
        const kGap = 14;
        const totKH = showK * kH + Math.max(0, showK - 1) * kGap;
        let ky = -totKH * 0.5;
        for (let i = 0; i < showK; i++) {
          if (kTiles[i]) {
            item.kernels.push({ ch: i, grid: kTiles[i], x: subX, y: ky, rows: kRows, cols: kCols, cell: kCell });
          }
          ky += kH + kGap;
        }
        subX += kW + 46;
      }

      // Output feature maps stacked vertically
      const showM = Math.min(outMaps.length, caps.maps);
      item.hiddenMaps = Math.max(0, totalOut - showM);
      const mRows = outMaps[0]?.length || 14;
      const mCols = outMaps[0]?.[0]?.length || 14;
      const mCell = clamp(128 / Math.max(mRows, mCols, 1), 4.2, 10.5);
      const mW = mCols * mCell;
      const mH = mRows * mCell;
      const mGap = 14;
      const colsCount = showM > 8 ? 2 : 1;
      const rowsPerCol = Math.ceil(showM / colsCount);
      const totMH = rowsPerCol * mH + Math.max(0, rowsPerCol - 1) * mGap;
      for (let i = 0; i < showM; i++) {
        const col = Math.floor(i / rowsPerCol);
        const row = i % rowsPerCol;
        item.maps.push({
          ch: i,
          grid: outMaps[i],
          x: subX + col * (mW + 14),
          y: -totMH * 0.5 + row * (mH + mGap),
          rows: mRows,
          cols: mCols,
          cell: mCell,
        });
      }
      const outSpanW = colsCount * mW + (colsCount - 1) * 14;
      item.w = (subX - cursorX) + outSpanW;
      const slabH = Math.max(
        item.slabIn ? item.slabIn.h + (item.slabIn.slices.length - 1) * item.slabIn.depthStep + 40 : 0,
        item.slabK ? item.slabK.h + (item.slabK.slices.length - 1) * item.slabK.depthStep + 40 : 0
      );
      item.h = Math.max(totMH, slabH, 160);
    } else if (op === "pool") {
      const totalOut = Number(layer?.total_out) || outMaps.length || 1;
      const showM = Math.min(outMaps.length, caps.maps);
      item.hiddenMaps = Math.max(0, totalOut - showM);
      const mRows = outMaps[0]?.length || 7;
      const mCols = outMaps[0]?.[0]?.length || 7;
      const mCell = clamp(92 / Math.max(mRows, mCols, 1), 5.5, 13);
      const mW = mCols * mCell;
      const mH = mRows * mCell;
      const mGap = 12;
      const colsCount = showM > 8 ? 2 : 1;
      const rowsPerCol = Math.ceil(showM / colsCount);
      const totMH = rowsPerCol * mH + Math.max(0, rowsPerCol - 1) * mGap;
      for (let i = 0; i < showM; i++) {
        const col = Math.floor(i / rowsPerCol);
        const row = i % rowsPerCol;
        item.maps.push({
          ch: i,
          grid: outMaps[i],
          x: cursorX + col * (mW + 12),
          y: -totMH * 0.5 + row * (mH + mGap),
          rows: mRows,
          cols: mCols,
          cell: mCell,
        });
      }
      item.w = colsCount * mW + (colsCount - 1) * 12;
      item.h = Math.max(totMH, 140);
    } else if (op === "linear" || op === "head" || op === "softmax") {
      const totalOut = Number(layer?.total_out) || outVec.length || 1;
      const showN = op === "head" || op === "softmax"
        ? Math.min(outVec.length || 10, 10)
        : Math.min(outVec.length || 1, caps.vec);
      item.hiddenNeurons = Math.max(0, totalOut - showN);
      const bSlice = is1D(layer?.bias_slice) ? layer.bias_slice : [];
      const r = op === "softmax" ? 18 : op === "head" ? 17 : clamp(220 / Math.max(showN, 6), 11, 18);
      const gapY = r * 2.7;
      const totH = Math.max(0, showN - 1) * gapY;
      const cx = cursorX + (op === "softmax" ? 56 : r + 4);
      for (let j = 0; j < showN; j++) {
        item.neurons.push({
          i: j,
          x: cx,
          y: -totH * 0.5 + j * gapY,
          r,
          val: Number(outVec[j] ?? 0),
          bias: Number(bSlice[j] ?? 0),
          label: op === "head" || op === "softmax" ? `${j}` : `h${j}`,
        });
      }
      item.w = op === "softmax" ? 150 : r * 2 + 12;
      item.h = Math.max(totH + r * 2, 160);
    } else if (outMaps.length > 0 && is2D(outMaps[0]) && op !== "flatten") {
      // activation / norm / dropout on spatial feature maps
      const totalOut = Number(layer?.total_out) || outMaps.length || 1;
      const showM = Math.min(outMaps.length, Math.min(caps.maps, 8));
      item.hiddenMaps = Math.max(0, totalOut - showM);
      const mRows = outMaps[0].length;
      const mCols = outMaps[0][0].length;
      const mCell = clamp(112 / Math.max(mRows, mCols, 1), 4.5, 11);
      const mW = mCols * mCell;
      const mH = mRows * mCell;
      const mGap = 12;
      const totMH = showM * mH + Math.max(0, showM - 1) * mGap;
      for (let i = 0; i < showM; i++) {
        item.maps.push({ ch: i, grid: outMaps[i], x: cursorX, y: -totMH * 0.5 + i * (mH + mGap), rows: mRows, cols: mCols, cell: mCell });
      }
      item.w = mW;
      item.h = Math.max(totMH, 140);
    } else {
      // 1D activation / norm / flatten / dropout / other vector strip
      const showB = Math.min(outVec.length || 1, caps.vec);
      item.hiddenNeurons = Math.max(0, (Number(layer?.total_out) || outVec.length) - showB);
      const bw = 28;
      const bh = clamp(240 / Math.max(showB, 6), 12, 22);
      const gap = 4;
      const totH = showB * bh + Math.max(0, showB - 1) * gap;
      for (let i = 0; i < showB; i++) {
        item.bars.push({
          i,
          x: cursorX,
          y: -totH * 0.5 + i * (bh + gap),
          w: bw,
          h: bh,
          val: Number(outVec[i] ?? 0),
          inVal: Number(inVec[i] ?? outVec[i] ?? 0),
        });
      }
      item.w = bw;
      item.h = Math.max(totH, 140);
    }

    item.topY = -item.h * 0.5;
    item.botY = item.h * 0.5;
    item.centerY = 0;
    minY = Math.min(minY, item.topY - 70);
    maxY = Math.max(maxY, item.botY + 70);

    // Connect real weight lines for linear/head from previous item's neurons/bars
    if ((op === "linear" || op === "head") && items.length > 0) {
      const prev = items[items.length - 1];
      const wSlice = is2D(layer?.weight_slice) ? layer.weight_slice : [];
      const srcs = prev.neurons.length > 0
        ? prev.neurons.map((n) => ({ x: n.x + n.r, y: n.y, val: n.val, label: n.label, i: n.i }))
        : prev.bars.map((b) => ({ x: b.x + b.w, y: b.y + b.h * 0.5, val: b.val, label: `v${b.i}`, i: b.i }));

      for (let j = 0; j < item.neurons.length; j++) {
        const dst = item.neurons[j];
        const row = wSlice[j] || [];
        for (let i = 0; i < srcs.length; i++) {
          const w = Number(row[i] ?? 0);
          if (!Number.isFinite(w)) continue;
          item.edges.push({
            x1: srcs[i].x,
            y1: srcs[i].y,
            x2: dst.x - dst.r,
            y2: dst.y,
            w,
            srcIdx: i,
            dstIdx: j,
            srcVal: srcs[i].val,
            srcLabel: srcs[i].label,
            dstVal: dst.val,
            dstBias: dst.bias,
            dstLabel: dst.label,
          });
        }
      }
    }

    // Main hairline connector arrow between consecutive layers
    if (items.length > 0) {
      const prev = items[items.length - 1];
      connections.push({ x1: prev.x + prev.w + 14, y1: 0, x2: item.x - 14, y2: 0, op });
    }

    items.push(item);
    cursorX += item.w + layerGap;
  }

  const totalW = Math.max(200, cursorX - layerGap);
  return {
    items,
    connections,
    bounds: { minX: -90, minY, maxX: totalW + 90, maxY },
  };
}

// ===========================================================================
// Renderer: pure DPR-scaled vector Canvas2D (no boxes, progressive numbers)
// ===========================================================================

export function render({
  ctx,
  dpr = 1,
  width = 800,
  height = 500,
  camera = { x: 0, y: 0, zoom: 1 },
  scene = null,
  probeResult = null,
  example = null,
  colorMode = "global",
  animPlaying = true,
  timeSec = 0,
  hoveredCell = null,
  lockedCell = null,
} = {}) {
  if (!ctx || width <= 0 || height <= 0) return;

  ctx.save();
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = C.paper;
  ctx.fillRect(0, 0, width, height);

  if (!scene || !scene.items || scene.items.length === 0) {
    ctx.fillStyle = C.inkMuted;
    ctx.font = `500 13px ${FONT_SANS}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("Loading real layer data for this example…", width * 0.5, height * 0.5);
    ctx.restore();
    return;
  }

  const zoom = Number(camera?.zoom) || 1;
  // Must match Camera.worldToScreen: screen = (world - camera) * zoom + viewport * 0.5
  const cx = width * 0.5 - (Number(camera?.x) || 0) * zoom;
  const cy = height * 0.5 - (Number(camera?.y) || 0) * zoom;
  ctx.translate(cx, cy);
  ctx.scale(zoom, zoom);

  const globalMax = Math.max(Number(probeResult?.global_max_abs) || 0, 0.5);
  const activeCell = lockedCell || hoveredCell;
  const showTraceLinks = activeCell?.traceLinks || [];

  // Compute visible world frustum so off-screen layers/matrices don't slow down scrolling
  const viewPad = 140 / Math.max(0.05, zoom);
  const viewMinX = (Number(camera?.x) || 0) - (width * 0.5) / zoom - viewPad;
  const viewMaxX = (Number(camera?.x) || 0) + (width * 0.5) / zoom + viewPad;
  const viewMinY = (Number(camera?.y) || 0) - (height * 0.5) / zoom - viewPad;
  const viewMaxY = (Number(camera?.y) || 0) + (height * 0.5) / zoom + viewPad;

  // 1. Hairline connectors between layers (frustum-culled)
  for (const conn of scene.connections) {
    if (conn.op === "linear" || conn.op === "head") continue;
    if (conn.x2 < viewMinX || conn.x1 > viewMaxX) continue;
    drawArrow(ctx, conn.x1, conn.y1, conn.x2, conn.y2, C.ruleStrong, 1.3 / Math.max(0.5, Math.min(2, zoom * 0.5)), 8);
  }

  // 2. Render each visible layer directly on warm drafting paper (NO box around layer!)
  for (const item of scene.items) {
    if (item.x + item.w < viewMinX || item.x > viewMaxX) continue;
    const scaleMax = colorMode === "global" ? globalMax : layerMaxAbs(item.layer, item);
    drawLayerHeader(ctx, item, example, probeResult);

    // Real weight lines behind neurons — batched by sign for silky 60fps even at Full scale
    if (item.edges.length > 0) {
      const isFocused = activeCell && activeCell.nodeIndex === item.index;
      if (!isFocused && zoom < 0.24 && item.edges.length > 48) {
        const x1 = item.edges[0].x1;
        const x2 = item.edges[0].x2;
        ctx.strokeStyle = C.slate;
        ctx.globalAlpha = 0.16;
        ctx.lineWidth = 2.0 / Math.max(0.08, zoom);
        ctx.beginPath();
        ctx.moveTo(x1, item.centerY);
        ctx.lineTo(x2, item.centerY);
        ctx.stroke();
        ctx.globalAlpha = 1;
      } else if (!isFocused && item.edges.length > 220) {
        // Fast 2-path batching (positive slate / negative vermilion) eliminates per-edge stroke stalls
        ctx.lineWidth = 0.75;
        ctx.globalAlpha = 0.22;
        ctx.strokeStyle = C.slate;
        ctx.beginPath();
        for (const e of item.edges) {
          if (e.w < 0) continue;
          if ((e.y1 < viewMinY && e.y2 < viewMinY) || (e.y1 > viewMaxY && e.y2 > viewMaxY)) continue;
          ctx.moveTo(e.x1, e.y1);
          ctx.lineTo(e.x2, e.y2);
        }
        ctx.stroke();

        ctx.strokeStyle = C.vermilion;
        ctx.beginPath();
        for (const e of item.edges) {
          if (e.w >= 0) continue;
          if ((e.y1 < viewMinY && e.y2 < viewMinY) || (e.y1 > viewMaxY && e.y2 > viewMaxY)) continue;
          ctx.moveTo(e.x1, e.y1);
          ctx.lineTo(e.x2, e.y2);
        }
        ctx.stroke();
        ctx.globalAlpha = 1;
      } else {
        let maxW = 0.01;
        for (const e of item.edges) maxW = Math.max(maxW, Math.abs(e.w));
        for (const e of item.edges) {
          if ((e.y1 < viewMinY && e.y2 < viewMinY) || (e.y1 > viewMaxY && e.y2 > viewMaxY)) continue;
          const match =
            !isFocused ||
            (activeCell.kind === "neuron" && e.dstIdx === activeCell.idx) ||
            (activeCell.kind === "edge" && e.srcIdx === activeCell.srcIdx && e.dstIdx === activeCell.dstIdx);
          const norm = clamp(Math.abs(e.w) / maxW, 0.06, 1);
          ctx.strokeStyle = e.w >= 0 ? C.slate : C.vermilion;
          ctx.globalAlpha = isFocused ? (match ? 0.92 : 0.05) : (0.12 + norm * 0.44);
          ctx.lineWidth = (isFocused && match ? 1.4 + norm * 2.2 : 0.6 + norm * 1.6);
          ctx.beginPath();
          ctx.moveTo(e.x1, e.y1);
          ctx.lineTo(e.x2, e.y2);
          ctx.stroke();
        }
        ctx.globalAlpha = 1;
      }
    }

    // 3D Isometric Input & Kernel Slabs (for C_in > 1 conv!)
    if (item.slabIn && item.slabK) {
      const kRows = item.slabK.rows;
      const kCols = item.slabK.cols;
      const outMap = item.maps[0];
      const maxStepsR = Math.max(1, item.slabIn.rows - kRows + 1);
      const maxStepsC = Math.max(1, item.slabIn.cols - kCols + 1);
      const scan = computeSmoothScan(timeSec, maxStepsR, maxStepsC, animPlaying && !activeCell, activeCell, item.index);
      const ar = scan.r;
      const ac = scan.c;
      const outR = outMap ? clamp(Math.round((scan.intR / Math.max(1, maxStepsR - 1)) * Math.max(0, outMap.rows - 1)), 0, Math.max(0, outMap.rows - 1)) : 0;
      const outC = outMap ? clamp(Math.round((scan.intC / Math.max(1, maxStepsC - 1)) * Math.max(0, outMap.cols - 1)), 0, Math.max(0, outMap.cols - 1)) : 0;

      // 1. Draw 3D input volume (stacked output maps from previous layer!) with solid 3D kernel intersecting ALL panes
      const inMaxAbs = colorMode === "global" ? globalMax : Math.max(0.05, slabMaxAbs(item.slabIn.slices));
      const kMaxAbs = Math.max(0.05, slabMaxAbs(item.slabK.slices));
      drawIsoSlab(ctx, item.slabIn, inMaxAbs, zoom, {
        r: ar,
        c: ac,
        h: kRows,
        w: kCols,
        kernelSlices: item.slabK.slices,
        kernelMaxAbs: kMaxAbs,
      });
      drawSlabLabel(ctx, item.slabIn, `Stacked Input (${item.slabIn.totalDepth} maps · ${item.slabIn.rows}×${item.slabIn.cols})`);

      // 2. Standalone 3D filter stack reference (all input channels combined into 1 output map)
      drawIsoSlab(ctx, item.slabK, kMaxAbs, zoom, null, { isKernel: true });
      drawSlabLabel(ctx, item.slabK, `3D Filter (${item.slabK.totalDepth}×${kRows}×${kCols}) → 1 Map${item.hiddenDepth ? ` (+${item.hiddenDepth} hidden)` : ""}`);

      // Clean "×" badge between intersecting volume and kernel reference
      const midIKx = (item.slabIn.x + item.slabIn.w + (item.slabIn.slices.length - 1) * item.slabIn.depthStep + item.slabK.x) * 0.5;
      drawOpBadge(ctx, midIKx, item.slabK.y + item.slabK.h * 0.5, "×", C.ochre);

      if (outMap) {
        const dstX = outMap.x + outC * outMap.cell;
        const dstY = outMap.y + outR * outMap.cell;
        const dstCx = dstX + outMap.cell * 0.5;
        const dstCy = dstY + outMap.cell * 0.5;
        const kOff = (item.slabK.slices.length - 1) * item.slabK.depthStep;

        // Single clean converging vector from the kernel exit face straight into the active output cell
        ctx.save();
        ctx.strokeStyle = C.sage;
        ctx.lineWidth = 1.6;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.moveTo(item.slabK.x + item.slabK.w + kOff + 4, item.slabK.y + item.slabK.h * 0.5 - kOff * 0.35);
        ctx.lineTo(dstX, dstCy);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = C.sage;
        ctx.beginPath();
        ctx.arc(dstCx, dstCy, Math.max(2.2, outMap.cell * 0.24), 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();

        // Store active output highlight for this frame
        item._animOutHL = { r: outR, c: outC, color: C.sage };

        // Live crisp dot-product equation readout underneath kernel
        const outVal = Number(outMap.grid?.[outR]?.[outC] ?? 0);
        const biasVal = Array.isArray(item.layer?.bias_slice) ? Number(item.layer.bias_slice[0] ?? 0) : 0;
        drawLiveConvEquation(ctx, item, outVal, biasVal);
      }
    }

    // 2D Kernel tiles (for C_in === 1 conv): animate which kernel k produces output map k
    if (item.kernels.length > 0) {
      const kCount = item.kernels.length;
      const activeK = (animPlaying && !activeCell) ? Math.floor(timeSec * 0.28) % kCount : 0;
      const kActive = item.kernels[activeK];
      const outMap = item.maps[activeK] || item.maps[0];
      for (let ki = 0; ki < kCount; ki++) {
        const k = item.kernels[ki];
        const isCurrent = ki === activeK;
        ctx.save();
        ctx.fillStyle = C.paperCell;
        ctx.strokeStyle = isCurrent ? C.ochre : C.rule;
        ctx.lineWidth = isCurrent ? 2.0 : 0.9;
        ctx.fillRect(k.x - 2, k.y - 2, k.cols * k.cell + 4, k.rows * k.cell + 4);
        ctx.strokeRect(k.x - 2, k.y - 2, k.cols * k.cell + 4, k.rows * k.cell + 4);
        ctx.fillStyle = isCurrent ? C.ochre : C.inkFaint;
        ctx.font = `700 8px ${FONT_MONO}`;
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        ctx.fillText(`F${ki + 1}`, k.x - 6, k.y + k.rows * k.cell * 0.5);
        ctx.restore();
        drawMatrix2D(ctx, k.grid, k.x, k.y, k.cell, slabMaxAbs([k.grid]), zoom, null, isCurrent ? C.ink : C.ruleStrong);
        // Subtle 1-to-1 arrow tying each filter F(k) to its own output map M(k)
        const pairMap = item.maps[ki];
        if (pairMap) {
          drawArrow(
            ctx,
            k.x + k.cols * k.cell + 5,
            k.y + k.rows * k.cell * 0.5,
            pairMap.x - 5,
            pairMap.y + pairMap.rows * pairMap.cell * 0.5,
            isCurrent ? C.ochre : C.ruleStrong,
            isCurrent ? 1.8 : 0.9,
            isCurrent ? 7 : 5
          );
        }
      }
      if (outMap && kActive) {
        const scan = computeSmoothScan(timeSec, Math.max(1, outMap.rows), Math.max(1, outMap.cols), animPlaying && !activeCell, activeCell, item.index);
        item._animOutHL = { r: scan.intR, c: scan.intC, color: C.sage, ch: outMap.ch };
        const outVal = Number(outMap.grid?.[scan.intR]?.[scan.intC] ?? 0);
        const biasVal = Array.isArray(item.layer?.bias_slice) ? Number(item.layer.bias_slice[activeK] ?? 0) : 0;
        drawLiveConvEquation(ctx, item, outVal, biasVal);
        // Clear concise label directly under active filter pair
        ctx.save();
        ctx.fillStyle = C.ochre;
        ctx.font = `700 9px ${FONT_MONO}`;
        ctx.textAlign = "center";
        ctx.textBaseline = "top";
        ctx.fillText(`Filter F${activeK + 1} → Map M${activeK + 1}  (stacked as ${item.layer?.total_out || item.maps.length} channels)`, item.x + item.w * 0.5, item.botY + 54);
        ctx.restore();
      }
    }

    // Output feature maps
    for (let mi = 0; mi < item.maps.length; mi++) {
      const m = item.maps[mi];
      let hl = null;
      if (item.op === "conv" && item._animOutHL && m.ch === (item._animOutHL.ch ?? 0) && !activeCell) {
        hl = item._animOutHL;
      } else if (item.op === "pool" && animPlaying && !activeCell && mi === 0) {
        const scan = computeSmoothScan(timeSec, Math.max(1, m.rows), Math.max(1, m.cols), true, null, item.index);
        hl = { r: scan.intR, c: scan.intC, color: C.ochre };
      } else if (activeCell && activeCell.nodeIndex === item.index && activeCell.kind === "mapCell" && activeCell.ch === m.ch) {
        hl = { r: activeCell.r, c: activeCell.c, color: C.sage };
      }
      drawMatrix2D(ctx, m.grid, m.x, m.y, m.cell, scaleMax, zoom, hl, hl ? C.ochre : C.ruleStrong);
      if (item.op === "conv" && item.maps.length > 1) {
        ctx.save();
        ctx.fillStyle = hl ? C.sage : C.inkFaint;
        ctx.font = `600 8px ${FONT_MONO}`;
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText(`M${mi + 1}`, m.x + m.cols * m.cell + 5, m.y + m.rows * m.cell * 0.5);
        ctx.restore();
      }
    }

    // 1D bars (activation / norm / flatten)
    for (const bar of item.bars) {
      const f = divFill(bar.val, scaleMax);
      const isZero = item.op === "activation" && Math.abs(bar.val) < 1e-5;
      ctx.fillStyle = isZero ? C.paperElevated : f.bg;
      ctx.fillRect(bar.x, bar.y, bar.w, bar.h);
      ctx.strokeStyle = activeCell?.nodeIndex === item.index && activeCell?.i === bar.i ? C.ochre : C.rule;
      ctx.lineWidth = 0.8;
      ctx.strokeRect(bar.x, bar.y, bar.w, bar.h);
      if (bar.h * zoom >= 15) {
        ctx.fillStyle = isZero ? C.inkFaint : f.fg;
        ctx.font = `600 ${clamp(bar.h * 0.50, 7, 11)}px ${FONT_MONO}`;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(fmtNum(bar.val, 2), bar.x + bar.w * 0.5, bar.y + bar.h * 0.5);
      }
    }

    // Neuron circles (linear / head / softmax)
    const probs = Array.isArray(probeResult?.probs) ? probeResult.probs : null;
    const winnerIdx = item.op === "softmax" && probs ? probs.indexOf(Math.max(...probs)) : -1;
    for (const n of item.neurons) {
      if (n.y + n.r < viewMinY || n.y - n.r > viewMaxY) continue;
      const isSel = activeCell?.nodeIndex === item.index && activeCell?.kind === "neuron" && activeCell?.idx === n.i;
      const isWin = item.op === "softmax" && n.i === winnerIdx;
      const f = item.op === "softmax"
        ? { bg: `rgba(61, 107, 82, ${(0.07 + clamp(n.val, 0, 1) * 0.86).toFixed(3)})`, fg: n.val > 0.52 ? C.paperCell : C.ink }
        : divFill(n.val, scaleMax);

      ctx.fillStyle = isSel ? C.ochreSoft : f.bg;
      ctx.strokeStyle = isSel ? C.ochre : isWin ? C.sage : C.ink;
      ctx.lineWidth = isSel || isWin ? 2.2 : 1.1;
      ctx.beginPath();
      ctx.arc(n.x, n.y, n.r, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      if (item.op === "head") {
        // Always show digit index (0-9) neatly to the left of the pre-softmax logit circle
        ctx.fillStyle = C.inkMuted;
        ctx.font = `700 ${clamp(n.r * 0.62, 7.5, 11)}px ${FONT_MONO}`;
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        ctx.fillText(n.label, n.x - n.r - 5, n.y);
      }

      if (n.r * 2 * zoom >= 16) {
        ctx.fillStyle = f.fg;
        const text = item.op === "softmax" ? n.label : fmtNum(n.val, item.op === "head" ? 2 : 1);
        ctx.font = `700 ${clamp(n.r * (item.op === "head" ? 0.48 : 0.65), 6.5, 12)}px ${FONT_MONO}`;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(text, n.x, n.y);
      }

      if (item.op === "softmax") {
        // Horizontal probability bar beside digit circle
        const barX = n.x + n.r + 10;
        const barW = clamp(n.val, 0, 1) * 90;
        ctx.fillStyle = isWin ? C.sage : C.slate;
        ctx.globalAlpha = isWin ? 0.9 : 0.45;
        ctx.fillRect(barX, n.y - 7, barW, 14);
        ctx.globalAlpha = 1;
        ctx.fillStyle = isWin ? C.sage : C.ink;
        ctx.font = `${isWin ? "700" : "600"} 10px ${FONT_MONO}`;
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText(`${(clamp(n.val, 0, 1) * 100).toFixed(1)}%`, barX + barW + 6, n.y);
      }
    }

    // "+N hidden" footer notes
    const notes = [];
    if (item.hiddenMaps > 0) notes.push(`+${item.hiddenMaps} ch hidden`);
    if (item.hiddenNeurons > 0) notes.push(`+${item.hiddenNeurons} hidden`);
    if (item.op === "activation" && Number.isFinite(item.layer?.act_zero_pct)) {
      notes.push(`${item.layer.act_zero_pct.toFixed(0)}% zeroed`);
    }
    if (notes.length > 0) {
      ctx.fillStyle = C.inkFaint;
      ctx.font = `600 10px ${FONT_MONO}`;
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.fillText(notes.join(" · "), item.x + item.w * 0.5, item.botY + 12);
    }
  }

  // 3. Cross-layer trace links for hovered/locked cell
  if (showTraceLinks.length > 0) {
    ctx.save();
    for (const ln of showTraceLinks) {
      ctx.strokeStyle = ln.role === "weight_neg" ? C.vermilion : ln.role === "depth" ? C.ochre : C.sage;
      ctx.lineWidth = 1.6;
      ctx.globalAlpha = 0.78;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(ln.x1, ln.y1);
      ctx.lineTo(ln.x2, ln.y2);
      ctx.stroke();
    }
    ctx.setLineDash([]);
    ctx.restore();
  }

  ctx.restore();
}

function describeStep(layer, op) {
  switch (op) {
    case "input": return { tag: "Input Image", desc: "The raw 28×28 handwritten digit enters as brightness numbers between 0 and 1." };
    case "standardize": return { tag: "Standardize", desc: "Shifts and scales pixel brightness so training stays centered and steady." };
    case "conv": return { tag: "Convolution", desc: "Slides small learned weight filters across the image (or 3D channel stack) to detect edges and patterns." };
    case "pool": return { tag: "Pooling", desc: "Shrinks each feature map by keeping the strongest (max) or average value in each small window." };
    case "activation": return { tag: layer?.module_type || "Activation", desc: "Applies a nonlinear rule (e.g. ReLU turns negative values into 0) so the network can learn curves and shapes." };
    case "norm": return { tag: layer?.module_type || "Normalization", desc: "Re-balances values around zero with consistent spread so learning stays smooth." };
    case "dropout": return { tag: layer?.module_type || "Dropout", desc: "Randomly silences neurons during training to prevent memorizing; kept off during evaluation." };
    case "flatten": return { tag: "Flatten", desc: "Unrolls all 2D feature maps into one long list of numbers for the final decision layers." };
    case "linear": return { tag: "Linear Layer", desc: "Combines every incoming number with learned weights and adds a bias to form higher-level clues." };
    case "head": return { tag: "Output Logits (Before Softmax)", desc: "Final raw score for each digit (0–9) before softmax. Higher score = stronger match." };
    case "softmax": return { tag: "Softmax Probabilities", desc: "Converts raw logit scores into percentages (0–100%) that add up to 100%." };
    default: return { tag: layer?.module_type || layer?.op_kind || "Step", desc: "Transforms the numbers from the previous step into the next stage." };
  }
}

function drawLayerHeader(ctx, item, example, probeResult) {
  const cx = item.x + item.w * 0.5;
  const stepNum = item.index + 1;
  const info = describeStep(item.layer, item.op);
  ctx.save();
  ctx.textAlign = "center";
  ctx.textBaseline = "bottom";

  // Crisp step badge (STEP N · KIND)
  ctx.fillStyle = item.op === "input" || item.op === "softmax" ? C.sage : C.slate;
  ctx.font = `700 9.5px ${FONT_MONO}`;
  ctx.fillText(`STEP ${stepNum} · ${info.tag}`, cx, item.topY - 37);

  ctx.fillStyle = C.ink;
  ctx.font = `700 12px ${FONT_SANS}`;
  ctx.fillText(item.layer?.name || item.op.toUpperCase(), cx, item.topY - 22);

  ctx.fillStyle = C.inkMuted;
  ctx.font = `500 10px ${FONT_MONO}`;
  ctx.fillText(fmtShape(item.layer?.output_shape), cx, item.topY - 8);

  if (item.op === "input" && example?.label !== undefined && example?.label !== null) {
    ctx.fillStyle = C.sage;
    ctx.font = `700 11px ${FONT_MONO}`;
    ctx.fillText(`True: ${example.label}`, cx, item.topY - 52);
  } else if (item.op === "softmax" && probeResult) {
    const pred = probeResult.prediction;
    const hasTruth = example?.label !== undefined && example?.label !== null;
    const ok = hasTruth && Number(pred) === Number(example.label);
    ctx.fillStyle = hasTruth ? (ok ? C.sage : C.vermilion) : C.slate;
    ctx.font = `700 11px ${FONT_MONO}`;
    ctx.fillText(`Guess ${pred}${hasTruth ? (ok ? " · RIGHT" : " · WRONG") : ""}`, cx, item.topY - 52);
  }
  ctx.restore();
}

function slabMaxAbs(slices) {
  let mx = 0.05;
  for (const s of slices || []) {
    if (!is2D(s)) continue;
    for (let r = 0; r < s.length; r++) {
      for (let c = 0; c < s[r].length; c++) {
        mx = Math.max(mx, Math.abs(Number(s[r][c]) || 0));
      }
    }
  }
  return mx;
}

function drawSlabLabel(ctx, slab, text) {
  ctx.save();
  ctx.fillStyle = C.inkMuted;
  ctx.font = `600 9.5px ${FONT_MONO}`;
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  const off = (slab.slices.length - 1) * slab.depthStep;
  ctx.fillText(text, slab.x + (slab.w + off) * 0.5, slab.y + slab.h + 10);
  ctx.restore();
}

function computeSmoothScan(timeSec, rows, cols, animate, activeCell, nodeIndex) {
  const total = Math.max(1, rows * cols);
  if (activeCell && activeCell.nodeIndex === nodeIndex && activeCell.kind === "mapCell") {
    const r = clamp(activeCell.r, 0, Math.max(0, rows - 1));
    const c = clamp(activeCell.c, 0, Math.max(0, cols - 1));
    return { r, c, intR: r, intC: c };
  }
  if (!animate || total === 1) {
    return { r: 0, c: 0, intR: 0, intC: 0 };
  }
  // Smooth hold-then-glide easing (0..0.60 holds on cell to read numbers, 0.60..1.0 glides cleanly)
  const speed = 0.95;
  const raw = (timeSec * speed) % total;
  const idx = Math.floor(raw);
  const nextIdx = (idx + 1) % total;
  const frac = raw - idx;
  const move = frac < 0.6 ? 0 : (frac - 0.6) / 0.4;
  const ease = move < 0.5 ? 2 * move * move : 1 - Math.pow(-2 * move + 2, 2) / 2;
  const r0 = Math.floor(idx / cols);
  const c0 = idx % cols;
  const r1 = Math.floor(nextIdx / cols);
  const c1 = nextIdx % cols;
  return {
    r: r0 + (r1 - r0) * ease,
    c: c0 + (c1 - c0) * ease,
    intR: ease > 0.5 ? r1 : r0,
    intC: ease > 0.5 ? c1 : c0,
  };
}

function drawProjectionFrustum(ctx, srcRect, dstRect, color, alpha = 0.45) {
  ctx.save();
  ctx.strokeStyle = color;
  ctx.globalAlpha = alpha;
  ctx.lineWidth = 1.1;
  ctx.setLineDash([4, 3]);
  const sPts = [
    [srcRect.x + srcRect.w, srcRect.y],
    [srcRect.x + srcRect.w, srcRect.y + srcRect.h],
    [srcRect.x, srcRect.y],
    [srcRect.x, srcRect.y + srcRect.h],
  ];
  const dPts = [
    [dstRect.x, dstRect.y],
    [dstRect.x, dstRect.y + dstRect.h],
    [dstRect.x, dstRect.y],
    [dstRect.x, dstRect.y + dstRect.h],
  ];
  for (let i = 0; i < 4; i++) {
    ctx.beginPath();
    ctx.moveTo(sPts[i][0], sPts[i][1]);
    ctx.lineTo(dPts[i][0], dPts[i][1]);
    ctx.stroke();
  }
  ctx.setLineDash([]);
  // Subtle translucent sweep polygon bridging front face -> destination cell
  ctx.fillStyle = color;
  ctx.globalAlpha = alpha * 0.14;
  ctx.beginPath();
  ctx.moveTo(srcRect.x + srcRect.w, srcRect.y);
  ctx.lineTo(dstRect.x, dstRect.y);
  ctx.lineTo(dstRect.x, dstRect.y + dstRect.h);
  ctx.lineTo(srcRect.x + srcRect.w, srcRect.y + srcRect.h);
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

function drawOpBadge(ctx, cx, cy, symbol, color) {
  ctx.save();
  ctx.fillStyle = C.paperCell;
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.3;
  ctx.beginPath();
  ctx.arc(cx, cy, 9.5, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();
  ctx.fillStyle = color;
  ctx.font = `700 12px ${FONT_MONO}`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(symbol, cx, cy + 0.5);
  ctx.restore();
}

function drawLiveConvEquation(ctx, item, outVal, biasVal) {
  const cx = item.x + item.w * 0.5;
  const y = item.botY + 30;
  ctx.save();
  ctx.font = `600 9.5px ${FONT_MONO}`;
  ctx.textBaseline = "middle";
  const parts = [
    { text: "Σ(", color: C.inkMuted },
    { text: "patch", color: C.ink },
    { text: " × ", color: C.inkMuted },
    { text: "kernel", color: C.slate },
    { text: ") + ", color: C.inkMuted },
    { text: fmtSignedInline(biasVal, 2), color: C.ochre },
    { text: " = ", color: C.inkMuted },
    { text: fmtNum(outVal, 2), color: C.sage },
  ];
  let totalW = 0;
  for (const p of parts) totalW += ctx.measureText(p.text).width;
  const padX = 8;
  ctx.fillStyle = C.paperCell;
  ctx.strokeStyle = C.rule;
  ctx.lineWidth = 0.9;
  ctx.fillRect(cx - totalW * 0.5 - padX, y - 9, totalW + padX * 2, 18);
  ctx.strokeRect(cx - totalW * 0.5 - padX, y - 9, totalW + padX * 2, 18);
  let tx = cx - totalW * 0.5;
  ctx.textAlign = "left";
  for (const p of parts) {
    ctx.fillStyle = p.color;
    ctx.fillText(p.text, tx, y + 0.5);
    tx += ctx.measureText(p.text).width;
  }
  ctx.restore();
}

function drawIsoSlab(ctx, slab, maxAbs, zoom, prism, opts = {}) {
  const n = slab.slices.length;
  const edgeThick = 3.5;
  for (let d = n - 1; d >= 0; d--) {
    const ox = slab.x + d * slab.depthStep;
    const oy = slab.y - d * slab.depthStep * 0.7;

    // Subtle physical paper-card side & top bevel for true 3D volume craft
    ctx.save();
    ctx.fillStyle = opts.isKernel ? "#DFD9CA" : "#E5E0D5";
    ctx.strokeStyle = C.ruleStrong;
    ctx.lineWidth = 0.8;
    // Right extrusion
    ctx.beginPath();
    ctx.moveTo(ox + slab.w, oy);
    ctx.lineTo(ox + slab.w + edgeThick, oy - edgeThick * 0.7);
    ctx.lineTo(ox + slab.w + edgeThick, oy + slab.h - edgeThick * 0.7);
    ctx.lineTo(ox + slab.w, oy + slab.h);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    // Top extrusion
    ctx.fillStyle = opts.isKernel ? "#EAE5D8" : "#ECE8DF";
    ctx.beginPath();
    ctx.moveTo(ox, oy);
    ctx.lineTo(ox + edgeThick, oy - edgeThick * 0.7);
    ctx.lineTo(ox + slab.w + edgeThick, oy - edgeThick * 0.7);
    ctx.lineTo(ox + slab.w, oy);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    ctx.restore();

    drawMatrix2D(ctx, slab.slices[d], ox, oy, slab.cell, maxAbs, zoom, null, opts.isKernel ? C.ink : C.ruleStrong);

    if (prism) {
      const px = ox + prism.c * slab.cell;
      const py = oy + prism.r * slab.cell;
      const pw = prism.w * slab.cell;
      const ph = prism.h * slab.cell;
      const kSlice = prism.kernelSlices?.[d];

      // Draw the actual 3D kernel weight slice intersecting this input pane!
      if (is2D(kSlice)) {
        const kw = kSlice[0].length;
        const kh = kSlice.length;
        const kMax = Math.max(0.05, Number(prism.kernelMaxAbs) || 1);
        ctx.save();
        for (let kr = 0; kr < kh; kr++) {
          for (let kc = 0; kc < kw; kc++) {
            const kv = Number(kSlice[kr][kc]) || 0;
            const kf = divFill(kv, kMax);
            ctx.globalAlpha = d === 0 ? 0.62 : 0.42;
            ctx.fillStyle = kf.bg;
            ctx.fillRect(px + kc * slab.cell, py + kr * slab.cell, slab.cell, slab.cell);
          }
        }
        ctx.restore();
      } else {
        ctx.save();
        ctx.fillStyle = d === 0 ? "rgba(184, 134, 11, 0.22)" : "rgba(184, 134, 11, 0.10)";
        ctx.fillRect(px, py, pw, ph);
        ctx.restore();
      }

      // Crisp intersection collar outlining the kernel slice embedded inside pane d
      ctx.save();
      ctx.strokeStyle = C.ochre;
      ctx.lineWidth = d === 0 ? 2.2 : 1.4;
      ctx.globalAlpha = d === 0 ? 1.0 : 0.78;
      ctx.strokeRect(px, py, pw, ph);
      ctx.restore();
    }
  }
  // Solid translucent 3D kernel body walls connecting ALL panes from back to front
  if (prism && n > 1) {
    const x0 = slab.x + prism.c * slab.cell;
    const y0 = slab.y + prism.r * slab.cell;
    const x1 = x0 + (n - 1) * slab.depthStep;
    const y1 = y0 - (n - 1) * slab.depthStep * 0.7;
    const pw = prism.w * slab.cell;
    const ph = prism.h * slab.cell;
    ctx.save();
    // Translucent top face of the 3D kernel cube punching through all panes
    ctx.fillStyle = "rgba(184, 134, 11, 0.22)";
    ctx.beginPath();
    ctx.moveTo(x0, y0);
    ctx.lineTo(x1, y1);
    ctx.lineTo(x1 + pw, y1);
    ctx.lineTo(x0 + pw, y0);
    ctx.closePath();
    ctx.fill();
    // Translucent right face of the 3D kernel cube
    ctx.fillStyle = "rgba(184, 134, 11, 0.30)";
    ctx.beginPath();
    ctx.moveTo(x0 + pw, y0);
    ctx.lineTo(x1 + pw, y1);
    ctx.lineTo(x1 + pw, y1 + ph);
    ctx.lineTo(x0 + pw, y0 + ph);
    ctx.closePath();
    ctx.fill();
    // Crisp solid ochre outer prism rails connecting every pane corner
    ctx.strokeStyle = C.ochre;
    ctx.lineWidth = 1.6;
    ctx.globalAlpha = 0.95;
    for (const [dx, dy] of [[0, 0], [pw, 0], [0, ph], [pw, ph]]) {
      ctx.beginPath();
      ctx.moveTo(x0 + dx, y0 + dy);
      ctx.lineTo(x1 + dx, y1 + dy);
      ctx.stroke();
    }
    ctx.restore();
  }
}

function drawMatrix2D(ctx, grid, x, y, cell, maxAbs, zoom, hl, borderColor) {
  if (!is2D(grid)) return;
  const rows = grid.length;
  const cols = grid[0].length;
  const showNums = cell * zoom >= 15;

  ctx.save();
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const v = Number(grid[r][c]) || 0;
      const f = divFill(v, maxAbs);
      ctx.fillStyle = f.bg;
      ctx.fillRect(x + c * cell, y + r * cell, cell, cell);
      if (cell * zoom >= 6) {
        ctx.strokeStyle = C.ruleFaint;
        ctx.lineWidth = 0.5 / Math.max(0.5, Math.min(2, zoom));
        ctx.strokeRect(x + c * cell, y + r * cell, cell, cell);
      }
      if (showNums) {
        const label = fmtNum(v, 2);
        const fitByWidth = (cell * 0.86) / Math.max(2.4, label.length * 0.62);
        const fontPx = clamp(Math.min(cell * 0.36, fitByWidth), 2.0, cell * 0.40);
        ctx.fillStyle = f.fg;
        ctx.font = `600 ${fontPx.toFixed(2)}px ${FONT_MONO}`;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(label, x + (c + 0.5) * cell, y + (r + 0.5) * cell);
      }
    }
  }
  ctx.strokeStyle = borderColor;
  ctx.lineWidth = 1;
  ctx.strokeRect(x, y, cols * cell, rows * cell);

  if (hl) {
    ctx.strokeStyle = hl.color || C.ochre;
    ctx.lineWidth = 2.2;
    ctx.strokeRect(x + hl.c * cell, y + hl.r * cell, cell, cell);
  }
  ctx.restore();
}

// ===========================================================================
// Hit-Testing: Exact World-Space Formula Tooltip + Cross-Layer Trace Links
// ===========================================================================

export function hitTest(scene, wx, wy, zoom = 1) {
  if (!scene || !scene.items) return null;

  for (const item of scene.items) {
    // 0. Step header tooltip (plain-English description of what this step does)
    const hdrW = Math.max(item.w, 120);
    const hdrX = item.x + item.w * 0.5 - hdrW * 0.5;
    if (wx >= hdrX && wx <= hdrX + hdrW && wy >= item.topY - 62 && wy <= item.topY - 2) {
      const info = describeStep(item.layer, item.op);
      const lyr = item.layer || {};
      const statsNote = Number.isFinite(lyr.act_min) && Number.isFinite(lyr.act_max)
        ? `Range: ${fmtNum(lyr.act_min, 2)} to ${fmtNum(lyr.act_max, 2)}${Number.isFinite(lyr.act_zero_pct) && lyr.act_zero_pct > 0 ? ` · ${lyr.act_zero_pct.toFixed(0)}% zero` : ""}`
        : "";
      return {
        kind: "header",
        nodeIndex: item.index,
        layer: lyr,
        traceLinks: [],
        formulaInfo: {
          title: `Step ${item.index + 1}: ${lyr.name || info.tag}`,
          category: info.tag,
          parts: [
            { text: fmtShape(lyr.input_shape), role: "input" },
            { text: "  →  ", role: "op" },
            { text: fmtShape(lyr.output_shape), role: "output" },
          ],
          legend: [
            { label: "input shape", color: C.ink },
            { label: "output shape", color: C.sage },
          ],
          note: statsNote ? `${info.desc} (${statsNote})` : info.desc,
        },
      };
    }

    // 1. Check neuron circles
    for (const n of item.neurons) {
      if (Math.hypot(wx - n.x, wy - n.y) <= n.r + 3 / Math.max(0.4, zoom)) {
        const edgeSample = item.edges.find((e) => e.dstIdx === n.i) || null;
        const traceLinks = item.edges
          .filter((e) => e.dstIdx === n.i)
          .slice(0, 12)
          .map((e) => ({ x1: e.x1, y1: e.y1, x2: e.x2, y2: e.y2, role: e.w >= 0 ? "weight" : "weight_neg" }));
        return {
          kind: "neuron",
          nodeIndex: item.index,
          idx: n.i,
          layer: item.layer,
          traceLinks,
          formulaInfo: item.op === "softmax"
            ? {
              title: `Digit ${n.label} Probability`,
              category: "Formula",
              parts: [
                { text: "softmax(logit ", role: "op" },
                { text: n.label, role: "input" },
                { text: ") = ", role: "op" },
                { text: `${(clamp(n.val, 0, 1) * 100).toFixed(1)}%`, role: "output" },
              ],
              legend: [{ label: "probability", color: C.sage }],
              note: "Turns raw scores (logits) into percentages that add up to 100%.",
            }
            : {
              title: `${item.layer?.name || "Neuron"} ${n.label}`,
              category: "Formula",
              parts: edgeSample
                ? [
                  { text: "Σ(", role: "op" },
                  { text: fmtNum(edgeSample.srcVal, 2), role: "input" },
                  { text: "×", role: "op" },
                  { text: fmtSignedInline(edgeSample.w, 2), role: edgeSample.w >= 0 ? "weight" : "weight_neg" },
                  { text: "+…) + ", role: "op" },
                  { text: fmtSignedInline(n.bias, 2), role: "bias" },
                  { text: " = ", role: "op" },
                  { text: fmtNum(n.val, 2), role: "output" },
                ]
                : [{ text: fmtNum(n.val, 2), role: "output" }],
              legend: FORMULA_LEGEND_FULL,
              note: "Adds up every incoming value times its weight, plus this neuron's bias.",
            },
        };
      }
    }

    // 2. Check weight edges
    const tol = Math.max(3, 6 / Math.max(0.3, zoom));
    for (const e of item.edges) {
      if (distToSeg(wx, wy, e.x1, e.y1, e.x2, e.y2) <= tol) {
        return {
          kind: "edge",
          nodeIndex: item.index,
          srcIdx: e.srcIdx,
          dstIdx: e.dstIdx,
          layer: item.layer,
          traceLinks: [{ x1: e.x1, y1: e.y1, x2: e.x2, y2: e.y2, role: e.w >= 0 ? "weight" : "weight_neg" }],
          formulaInfo: {
            title: "Weight Connection",
            category: "Formula",
            parts: [
              { text: fmtNum(e.srcVal, 2), role: "input" },
              { text: " × ", role: "op" },
              { text: fmtSignedInline(e.w, 2), role: e.w >= 0 ? "weight" : "weight_neg" },
              { text: " = ", role: "op" },
              { text: fmtSignedInline(e.srcVal * e.w, 2), role: "output" },
            ],
            legend: FORMULA_LEGEND_FULL,
            note: `Contribution from ${e.srcLabel} into ${e.dstLabel} (${e.w >= 0 ? "pushes up" : "pushes down"}).`,
          },
        };
      }
    }

    // 3. Check 2D output feature map / input cells
    for (const m of item.maps) {
      const mw = m.cols * m.cell;
      const mh = m.rows * m.cell;
      if (wx >= m.x && wx <= m.x + mw && wy >= m.y && wy <= m.y + mh) {
        const c = clamp(Math.floor((wx - m.x) / m.cell), 0, m.cols - 1);
        const r = clamp(Math.floor((wy - m.y) / m.cell), 0, m.rows - 1);
        const val = Number(m.grid[r]?.[c]) || 0;
        const traceLinks = [];
        if (item.slabIn && item.slabK) {
          const tx = m.x + (c + 0.5) * m.cell;
          const ty = m.y + (r + 0.5) * m.cell;
          const dMax = item.slabIn.slices.length;
          for (let d = 0; d < dMax; d++) {
            const ox = item.slabIn.x + d * item.slabIn.depthStep + clamp(c, 0, item.slabIn.cols - 1) * item.slabIn.cell;
            const oy = item.slabIn.y - d * item.slabIn.depthStep * 0.7 + clamp(r, 0, item.slabIn.rows - 1) * item.slabIn.cell;
            traceLinks.push({ x1: ox, y1: oy, x2: tx, y2: ty, role: "depth" });
          }
        }
        return {
          kind: "mapCell",
          nodeIndex: item.index,
          ch: m.ch,
          r,
          c,
          layer: item.layer,
          traceLinks,
          formulaInfo: {
            title: `${item.layer?.name || item.op} [ch ${m.ch}, ${r},${c}]`,
            category: "Formula",
            parts: [{ text: `${item.op} = `, role: "op" }, { text: fmtNum(val, 3), role: "output" }],
            legend: item.slabIn ? [{ label: "3D input stack", color: C.ochre }, { label: "output cell", color: C.sage }] : [{ label: "cell value", color: C.sage }],
            note: item.slabIn
              ? `Sums the ${item.slabIn.totalDepth}-channel 3D receptive field across depth slices into this single output cell.`
              : `Real value at row ${r}, column ${c} of channel ${m.ch}.`,
          },
        };
      }
    }

    // 4. Check 1D bars
    for (const bar of item.bars) {
      if (wx >= bar.x && wx <= bar.x + bar.w && wy >= bar.y && wy <= bar.y + bar.h) {
        return {
          kind: "bar",
          nodeIndex: item.index,
          i: bar.i,
          layer: item.layer,
          traceLinks: [],
          formulaInfo: {
            title: `${item.layer?.name || item.op} [${bar.i}]`,
            category: "Formula",
            parts: [
              { text: fmtNum(bar.inVal, 2), role: "input" },
              { text: " → ", role: "op" },
              { text: fmtNum(bar.val, 2), role: "output" },
            ],
            legend: [{ label: "before", color: C.ink }, { label: "after", color: C.sage }],
            note: item.op === "activation" && Math.abs(bar.val) < 1e-5
              ? "Switched off to 0.00 by activation."
              : "Real value passing through this layer.",
          },
        };
      }
    }
  }

  return null;
}

/**
 * Class wrapper matching #56 WorldScene contract.
 */
export class WorldScene {
  constructor() {
    this.scene = null;
  }

  buildLayout(layers, opts = {}) {
    this.scene = buildLayout(layers, opts);
    return this.scene;
  }

  render(opts = {}) {
    render({ ...opts, scene: opts.scene || this.scene });
  }

  hitTest(sceneOrWx, wxOrWy, wyOrZoom, maybeZoom) {
    if (sceneOrWx && typeof sceneOrWx === "object" && Array.isArray(sceneOrWx.items)) {
      return hitTest(sceneOrWx, wxOrWy, wyOrZoom, maybeZoom);
    }
    return hitTest(this.scene, sceneOrWx, wxOrWy, wyOrZoom);
  }
}
