/**
 * Pure DPR-scaled vector Canvas2D infinite-zoom neural network scene (v0.6).
 * Warm drafting-paper aesthetic: zero boxes, zero blur/glow/neon, real data only.
 *
 * v0.6 upgrades:
 *  - Zero hidden caps in `detail = "full"` mode
 *  - Single-column Y-aligned horizontal channel lanes across spatial stages
 *  - Animated horizontal flow traces (per-channel lanes + non-spatial links)
 *  - Standardized 3-phase Convolution loop: 1. Stack Maps -> 2. Sweep Filter -> 3. Emit Output
 *  - Cached offscreen weight heatmap (`_heatmapCache`) for silky 60fps large MLPs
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

const SPATIAL_OPS = new Set(["conv", "norm", "activation", "pool", "dropout"]);
const MAX_HEATMAP_CACHE = 64;
const _moduleHeatmapCache = new Map();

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

function layerMaxAbs(layer) {
  const mn = Number.isFinite(layer?.act_min) ? Math.abs(layer.act_min) : 0;
  const mx = Number.isFinite(layer?.act_max) ? Math.abs(layer.act_max) : 0;
  return Math.max(mn, mx, 0.05);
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

function detailCaps(detail) {
  switch (String(detail || "full").toLowerCase()) {
    case "low": return { maps: 6, vec: 8, kDepth: 3 };
    case "medium": return { maps: 12, vec: 14, kDepth: 4 };
    case "high": return { maps: 24, vec: 24, kDepth: 8 };
    case "full": return { maps: Infinity, vec: Infinity, kDepth: Infinity };
    default: return { maps: Infinity, vec: Infinity, kDepth: Infinity };
  }
}

/**
 * Standardized 3-phase convolution rhythm (identical for every Conv layer).
 * Returns { phase: "stack"|"sweep"|"emit", localT: 0..1, rawT: 0..1, label }.
 */
export function getConvPhase(timeSec = 0) {
  const cycleSec = 5.4;
  const rawT = ((Number(timeSec) || 0) % cycleSec + cycleSec) % cycleSec / cycleSec;
  if (rawT < 0.28) {
    return { phase: "stack", localT: rawT / 0.28, rawT, label: "1. Stack Maps" };
  }
  if (rawT < 0.82) {
    return { phase: "sweep", localT: (rawT - 0.28) / 0.54, rawT, label: "2. Sweep Filter" };
  }
  return { phase: "emit", localT: (rawT - 0.82) / 0.18, rawT, label: "3. Emit Output" };
}

function drawAnimatedTrace(ctx, x1, y1, x2, y2, color, lw, head) {
  // Calm, crisp solid hairline connector (no distracting marching dashes)
  ctx.save();
  ctx.strokeStyle = C.ruleStrong;
  ctx.globalAlpha = 0.72;
  ctx.lineWidth = Math.max(0.85, lw * 0.85);
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x2, y2);
  ctx.stroke();

  // Crisp small arrowhead at destination
  const ang = Math.atan2(y2 - y1, x2 - x1);
  ctx.fillStyle = color;
  ctx.globalAlpha = 0.65;
  ctx.beginPath();
  ctx.moveTo(x2, y2);
  ctx.lineTo(x2 - head * Math.cos(ang - 0.52), y2 - head * Math.sin(ang - 0.52));
  ctx.lineTo(x2 - head * Math.cos(ang + 0.52), y2 - head * Math.sin(ang + 0.52));
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

function getOrCreateHeatmap(cache, key, weightSlice) {
  if (!cache || !is2D(weightSlice)) return null;
  if (cache.has(key)) return cache.get(key);
  if (typeof document === "undefined") return null;

  const rows = weightSlice.length;
  const cols = weightSlice[0]?.length || 0;
  if (rows === 0 || cols === 0) return null;

  let maxAbs = 0.01;
  for (let r = 0; r < rows; r++) {
    const row = weightSlice[r];
    if (!Array.isArray(row)) continue;
    for (let c = 0; c < cols; c++) {
      const a = Math.abs(Number(row[c]) || 0);
      if (a > maxAbs) maxAbs = a;
    }
  }

  const off = document.createElement("canvas");
  off.width = cols;
  off.height = rows;
  const octx = off.getContext("2d");
  if (!octx) return null;

  const img = octx.createImageData(cols, rows);
  const data = img.data;
  // Paper #FAF8F3 = (250, 248, 243), Slate #2F5D8A = (47, 93, 138), Vermilion #C94A2E = (201, 74, 46)
  for (let r = 0; r < rows; r++) {
    const row = weightSlice[r];
    for (let c = 0; c < cols; c++) {
      const v = Number(row?.[c]) || 0;
      const t = clamp(Math.abs(v) / maxAbs, 0, 1);
      const offIdx = (r * cols + c) * 4;
      if (v >= 0) {
        data[offIdx] = Math.round(250 + (47 - 250) * t);
        data[offIdx + 1] = Math.round(248 + (93 - 248) * t);
        data[offIdx + 2] = Math.round(243 + (138 - 243) * t);
      } else {
        data[offIdx] = Math.round(250 + (201 - 250) * t);
        data[offIdx + 1] = Math.round(248 + (74 - 248) * t);
        data[offIdx + 2] = Math.round(243 + (46 - 243) * t);
      }
      data[offIdx + 3] = Math.round(255 * (0.28 + t * 0.72));
    }
  }
  octx.putImageData(img, 0, 0);

  if (cache.size >= MAX_HEATMAP_CACHE) {
    const firstKey = cache.keys().next().value;
    cache.delete(firstKey);
  }
  const entry = { canvas: off, rows, cols };
  cache.set(key, entry);
  return entry;
}

// ===========================================================================
// Layout Builder: single-column Y-aligned horizontal channel lanes
// ===========================================================================

export function buildLayout(layers, { detail = "full" } = {}) {
  const list = Array.isArray(layers) ? layers : [];
  const caps = detailCaps(detail);
  const items = [];
  const connections = [];
  const laneRails = []; // per-channel horizontal rails between adjacent spatial layers

  // Precompute unified vertical lane pitch for contiguous spatial stages
  const lanePitchByIdx = new Array(list.length).fill(116);
  let iStart = 0;
  while (iStart < list.length) {
    const opS = String(list[iStart]?.op_kind || "other").toLowerCase();
    const mapsS = to3D(list[iStart]?.out_preview);
    if (!SPATIAL_OPS.has(opS) || mapsS.length === 0) {
      iStart++;
      continue;
    }
    let iEnd = iStart;
    let maxMapH = 60;
    while (iEnd < list.length) {
      const opE = String(list[iEnd]?.op_kind || "other").toLowerCase();
      const mapsE = to3D(list[iEnd]?.out_preview);
      if (!SPATIAL_OPS.has(opE) || mapsE.length === 0) break;
      const rowsE = mapsE[0]?.length || 14;
      const colsE = mapsE[0]?.[0]?.length || 14;
      const cellE = opE === "pool"
        ? clamp(84 / Math.max(rowsE, colsE, 1), 4.5, 11)
        : clamp(104 / Math.max(rowsE, colsE, 1), 3.8, 9.5);
      maxMapH = Math.max(maxMapH, rowsE * cellE);
      iEnd++;
    }
    const pitch = maxMapH + 18;
    for (let k = iStart; k < iEnd; k++) lanePitchByIdx[k] = pitch;
    iStart = iEnd;
  }

  let cursorX = 0;
  let minY = -80;
  let maxY = 80;
  const layerGap = 156;

  for (let idx = 0; idx < list.length; idx++) {
    const layer = list[idx];
    const op = String(layer?.op_kind || "other").toLowerCase();
    const outMaps = to3D(layer?.out_preview);
    const inMaps = to3D(layer?.in_preview);
    const outVec = to1D(layer?.out_preview);
    const inVec = to1D(layer?.in_preview);
    const lanePitch = lanePitchByIdx[idx];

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
      maps: [],      // [{ ch, grid, x, y, rows, cols, cell, centerY }]
      kernels: [],   // [{ ch, grid, x, y, rows, cols, cell, centerY }]
      slabIn: null,
      slabK: null,
      neurons: [],   // [{ i, x, y, r, val, bias, label }]
      bars: [],      // [{ i, x, y, w, h, val, inVal }]
      edges: [],     // [{ x1, y1, x2, y2, w, srcIdx, dstIdx }]
      weightSlice: is2D(layer?.weight_slice) ? layer.weight_slice : null,
      heatmapBox: null,
      hiddenMaps: 0,
      hiddenNeurons: 0,
      hiddenDepth: 0,
      isSpatial: false,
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
      item.maps.push({ ch: 0, grid: grid || [], x: cursorX, y: -gh * 0.5, rows, cols, cell, centerY: 0 });
    } else if (op === "conv") {
      item.isSpatial = outMaps.length > 0;
      const inCh = Number(layer?.in_channels) || (inMaps.length > 0 ? inMaps.length : 1);
      const totalOut = Number(layer?.total_out) || outMaps.length || 1;
      const kVol = is3D(layer?.kernel_volume) ? layer.kernel_volume : [];
      const kTiles = is3D(layer?.kernel_tiles) ? layer.kernel_tiles : [];
      const kRows = kVol[0]?.length || kTiles[0]?.length || 3;
      const kCols = kVol[0]?.[0]?.length || kTiles[0]?.[0]?.length || 3;
      const is3DConv = inCh > 1 && (kVol.length > 1 || inMaps.length > 1);

      const showM = Math.min(outMaps.length, caps.maps);
      item.hiddenMaps = Math.max(0, totalOut - showM);
      const mRows = outMaps[0]?.length || 14;
      const mCols = outMaps[0]?.[0]?.length || 14;
      const mCell = clamp(104 / Math.max(mRows, mCols, 1), 3.8, 9.5);
      const mW = mCols * mCell;
      const mH = mRows * mCell;
      const totSpanH = Math.max(0, showM - 1) * lanePitch;
      const firstCenterY = -totSpanH * 0.5;

      let subX = cursorX;
      if (is3DConv) {
        const depthSlicesIn = Math.min(inMaps.length || 1, caps.kDepth);
        const depthSlicesK = Math.min(kVol.length || 1, caps.kDepth);
        const depthStep = depthSlicesK > 12 ? 6 : depthSlicesK > 6 ? 9 : 12;
        const inRows = inMaps[0]?.length || 14;
        const inCols = inMaps[0]?.[0]?.length || 14;
        const inCell = clamp(120 / Math.max(inRows, inCols, 1), 4.2, 10);
        const inW = inCols * inCell;
        const inH = inRows * inCell;
        const inOff = (depthSlicesIn - 1) * depthStep;
        item.slabIn = {
          x: subX,
          y: -inH * 0.5 + inOff * 0.32,
          rows: inRows,
          cols: inCols,
          cell: inCell,
          w: inW,
          h: inH,
          slices: inMaps.slice(0, depthSlicesIn),
          depthStep,
          totalDepth: inCh,
        };
        subX += inW + inOff + 52;

        const kCell = clamp(86 / Math.max(kRows, kCols, 1), 16, 28);
        const kW = kCols * kCell;
        const kH = kRows * kCell;
        const kOff = (depthSlicesK - 1) * depthStep;
        item.slabK = {
          x: subX,
          y: -kH * 0.5 + kOff * 0.32,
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
        subX += kW + kOff + 60;
      } else {
        // Every 2D kernel matrix aligned directly beside the output row it produces
        const showK = Math.min(kTiles.length || 1, caps.maps, showM);
        const kCell = clamp(76 / Math.max(kRows, kCols, 1), 12, 22);
        const kW = kCols * kCell;
        const kH = kRows * kCell;
        for (let i = 0; i < showK; i++) {
          const cy = firstCenterY + i * lanePitch;
          if (kTiles[i]) {
            item.kernels.push({ ch: i, grid: kTiles[i], x: subX, y: cy - kH * 0.5, rows: kRows, cols: kCols, cell: kCell, centerY: cy });
          }
        }
        subX += kW + 52;
      }

      // Also place each output channel's kernel thumbnail beside its row for 3D conv
      if (is3DConv && kTiles.length > 0) {
        const kCell = clamp(56 / Math.max(kRows, kCols, 1), 10, 18);
        const kW = kCols * kCell;
        const kH = kRows * kCell;
        const showK = Math.min(kTiles.length, caps.maps, showM);
        for (let i = 0; i < showK; i++) {
          const cy = firstCenterY + i * lanePitch;
          if (kTiles[i]) {
            item.kernels.push({ ch: i, grid: kTiles[i], x: subX, y: cy - kH * 0.5, rows: kRows, cols: kCols, cell: kCell, centerY: cy });
          }
        }
        subX += kW + 38;
      }

      // Single-column output feature maps aligned to horizontal channel lanes
      for (let i = 0; i < showM; i++) {
        const cy = firstCenterY + i * lanePitch;
        item.maps.push({
          ch: i,
          grid: outMaps[i],
          x: subX,
          y: cy - mH * 0.5,
          rows: mRows,
          cols: mCols,
          cell: mCell,
          centerY: cy,
        });
      }

      item.w = (subX - cursorX) + mW;
      const slabH = Math.max(
        item.slabIn ? item.slabIn.h + (item.slabIn.slices.length - 1) * item.slabIn.depthStep + 48 : 0,
        item.slabK ? item.slabK.h + (item.slabK.slices.length - 1) * item.slabK.depthStep + 48 : 0
      );
      item.h = Math.max(totSpanH + mH, slabH, 160);
    } else if (op === "pool") {
      item.isSpatial = outMaps.length > 0;
      const totalOut = Number(layer?.total_out) || outMaps.length || 1;
      const showM = Math.min(outMaps.length, caps.maps);
      item.hiddenMaps = Math.max(0, totalOut - showM);
      const mRows = outMaps[0]?.length || 7;
      const mCols = outMaps[0]?.[0]?.length || 7;
      const mCell = clamp(84 / Math.max(mRows, mCols, 1), 4.5, 11);
      const mW = mCols * mCell;
      const mH = mRows * mCell;
      const totSpanH = Math.max(0, showM - 1) * lanePitch;
      const firstCenterY = -totSpanH * 0.5;
      for (let i = 0; i < showM; i++) {
        const cy = firstCenterY + i * lanePitch;
        item.maps.push({ ch: i, grid: outMaps[i], x: cursorX, y: cy - mH * 0.5, rows: mRows, cols: mCols, cell: mCell, centerY: cy });
      }
      item.w = mW;
      item.h = Math.max(totSpanH + mH, 140);
    } else if (op === "linear" || op === "head" || op === "softmax") {
      const totalOut = Number(layer?.total_out) || outVec.length || 1;
      const showN = op === "head" || op === "softmax"
        ? Math.min(outVec.length || 10, 10)
        : Math.min(outVec.length || 1, caps.vec);
      item.hiddenNeurons = Math.max(0, totalOut - showN);
      const bSlice = is1D(layer?.bias_slice) ? layer.bias_slice : [];
      const r = op === "softmax" ? 18 : op === "head" ? 17 : clamp(260 / Math.max(showN, 6), 8, 17);
      const gapY = r * 2.55;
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
      // Single-column Y-aligned activation / norm / dropout feature maps (NO 8-cap!)
      item.isSpatial = true;
      const totalOut = Number(layer?.total_out) || outMaps.length || 1;
      const showM = Math.min(outMaps.length, caps.maps);
      item.hiddenMaps = Math.max(0, totalOut - showM);
      const mRows = outMaps[0].length;
      const mCols = outMaps[0][0].length;
      const mCell = clamp(104 / Math.max(mRows, mCols, 1), 3.8, 9.5);
      const mW = mCols * mCell;
      const mH = mRows * mCell;
      const totSpanH = Math.max(0, showM - 1) * lanePitch;
      const firstCenterY = -totSpanH * 0.5;
      for (let i = 0; i < showM; i++) {
        const cy = firstCenterY + i * lanePitch;
        item.maps.push({ ch: i, grid: outMaps[i], x: cursorX, y: cy - mH * 0.5, rows: mRows, cols: mCols, cell: mCell, centerY: cy });
      }
      item.w = mW;
      item.h = Math.max(totSpanH + mH, 140);
    } else {
      // 1D vector strip (activation / norm / flatten / dropout / other)
      const showB = Math.min(outVec.length || 1, caps.vec);
      item.hiddenNeurons = Math.max(0, (Number(layer?.total_out) || outVec.length) - showB);
      const bw = 28;
      const bh = clamp(240 / Math.max(showB, 6), 8, 22);
      const gap = 3;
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
    minY = Math.min(minY, item.topY - 76);
    maxY = Math.max(maxY, item.botY + 76);

    // Connect real weight lines + cached heatmap bounds for linear/head
    if ((op === "linear" || op === "head") && items.length > 0) {
      const prev = items[items.length - 1];
      const wSlice = item.weightSlice || [];
      const srcs = prev.neurons.length > 0
        ? prev.neurons.map((n) => ({ x: n.x + n.r, y: n.y, val: n.val, label: n.label, i: n.i }))
        : prev.bars.map((b) => ({ x: b.x + b.w, y: b.y + b.h * 0.5, val: b.val, label: `v${b.i}`, i: b.i }));

      if (srcs.length > 0 && item.neurons.length > 0) {
        const minSrcY = Math.min(...srcs.map((s) => s.y));
        const maxSrcY = Math.max(...srcs.map((s) => s.y));
        const minDstY = Math.min(...item.neurons.map((n) => n.y));
        const maxDstY = Math.max(...item.neurons.map((n) => n.y));
        const leftEdge = srcs[0].x + 18;
        const rightEdge = item.neurons[0].x - item.neurons[0].r - 18;
        const availW = Math.max(40, rightEdge - leftEdge);
        const availH = Math.min(Math.max(120, Math.max(maxSrcY, maxDstY) - Math.min(minSrcY, minDstY)), 360);
        const wRows = wSlice.length || item.neurons.length;
        const wCols = wSlice[0]?.length || srcs.length;
        const aspect = clamp(wCols / Math.max(1, wRows), 0.35, 3.0);
        let bw = availW;
        let bh = bw / aspect;
        if (bh > availH) {
          bh = availH;
          bw = bh * aspect;
        }
        const bx = leftEdge + (availW - bw) * 0.5;
        const by = -bh * 0.5;
        item.heatmapBox = {
          x: bx,
          y: by,
          w: bw,
          h: bh,
          srcX: srcs[0].x,
          srcMinY: minSrcY,
          srcMaxY: maxSrcY,
          dstX: item.neurons[0].x - item.neurons[0].r,
          dstMinY: minDstY,
          dstMaxY: maxDstY,
        };
      }

      // Skip materializing dense edge arrays when way too huge (heatmap handles overview!)
      const edgeBudget = srcs.length * item.neurons.length;
      if (edgeBudget <= 12000) {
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
    }

    // Horizontal channel lane rails between aligned spatial layers
    if (items.length > 0) {
      const prev = items[items.length - 1];
      if (prev.isSpatial && item.isSpatial && prev.maps.length > 0 && item.maps.length > 0 && !item.slabIn) {
        const pairCount = Math.min(prev.maps.length, item.maps.length);
        for (let ch = 0; ch < pairCount; ch++) {
          const pm = prev.maps[ch];
          const cm = item.maps[ch];
          laneRails.push({
            x1: pm.x + pm.cols * pm.cell + 8,
            y1: pm.centerY,
            x2: cm.x - 8,
            y2: cm.centerY,
            ch,
            op,
          });
        }
      } else {
        connections.push({ x1: prev.x + prev.w + 14, y1: 0, x2: item.x - 14, y2: 0, op });
      }
    }

    items.push(item);
    cursorX += item.w + layerGap;
  }

  const totalW = Math.max(200, cursorX - layerGap);
  return {
    items,
    connections,
    laneRails,
    bounds: { minX: -90, minY, maxX: totalW + 90, maxY },
  };
}

// ===========================================================================
// Renderer: pure DPR-scaled vector Canvas2D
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
  stepKey = null,
  heatmapCache = _moduleHeatmapCache,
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

  // Visible world Y bounds for crisp culling on large full-mode stacks
  const visTop = (-cy) / zoom - 120;
  const visBot = (height - cy) / zoom + 120;

  const globalMax = Math.max(Number(probeResult?.global_max_abs) || 0, 0.5);
  const activeCell = lockedCell || hoveredCell;
  const showTraceLinks = activeCell?.traceLinks || [];
  const convPhase = animPlaying && !activeCell ? getConvPhase(timeSec) : { phase: "sweep", localT: 0.35, rawT: 0.5, label: "2. Sweep Filter" };
  const effStepKey = stepKey ?? probeResult?.step ?? 0;

  // 1. Per-channel horizontal solid lane rails
  for (const rail of scene.laneRails || []) {
    if (rail.y1 < visTop && rail.y2 < visTop) continue;
    if (rail.y1 > visBot && rail.y2 > visBot) continue;
    drawAnimatedTrace(
      ctx,
      rail.x1,
      rail.y1,
      rail.x2,
      rail.y2,
      rail.op === "pool" ? C.ochre : C.slate,
      1.1,
      5.5,
      timeSec,
      rail.ch * 0.17,
      animPlaying
    );
  }

  // 2. Non-spatial animated flow traces (Input -> Conv, Flatten -> Linear, Head -> Softmax)
  for (const conn of scene.connections || []) {
    if (conn.op === "linear" || conn.op === "head") continue;
    drawAnimatedTrace(
      ctx,
      conn.x1,
      conn.y1,
      conn.x2,
      conn.y2,
      conn.op === "softmax" ? C.sage : C.slate,
      1.4,
      7.5,
      timeSec,
      0.3,
      animPlaying
    );
  }

  // 3. Render each layer directly on warm drafting paper
  for (const item of scene.items) {
    const scaleMax = colorMode === "global" ? globalMax : layerMaxAbs(item.layer);
    drawLayerHeader(ctx, item, example, probeResult);

    // Weight heatmap OR batched individual lines for Linear / Head layers (zero lag at any zoom!)
    if ((item.op === "linear" || item.op === "head") && (item.weightSlice || item.edges.length > 0)) {
      const isFocused = Boolean(activeCell && activeCell.nodeIndex === item.index && activeCell.kind === "neuron");
      const useHeatmap = Boolean(item.heatmapBox && item.weightSlice && (item.edges.length > 200 || zoom < 2.0 || item.edges.length === 0));

      if (useHeatmap) {
        const key = `${effStepKey}:${item.index}:${item.layer?.id || item.layer?.name || item.op}`;
        const hm = getOrCreateHeatmap(heatmapCache, key, item.weightSlice);
        if (hm) {
          const hb = item.heatmapBox;
          ctx.save();
          // Subtle converging drafting brackets linking full neuron columns into the proportional W heatmap
          if (Number.isFinite(hb.srcX) && Number.isFinite(hb.dstX)) {
            ctx.strokeStyle = C.rule;
            ctx.lineWidth = 0.9;
            ctx.beginPath();
            ctx.moveTo(hb.srcX, hb.srcMinY);
            ctx.lineTo(hb.x, hb.y);
            ctx.moveTo(hb.srcX, hb.srcMaxY);
            ctx.lineTo(hb.x, hb.y + hb.h);
            ctx.moveTo(hb.x + hb.w, hb.y);
            ctx.lineTo(hb.dstX, hb.dstMinY);
            ctx.moveTo(hb.x + hb.w, hb.y + hb.h);
            ctx.lineTo(hb.dstX, hb.dstMaxY);
            ctx.stroke();
          }
          ctx.imageSmoothingEnabled = false;
          ctx.drawImage(hm.canvas, hb.x, hb.y, hb.w, hb.h);
          ctx.strokeStyle = C.ruleStrong;
          ctx.lineWidth = 1;
          ctx.strokeRect(hb.x, hb.y, hb.w, hb.h);
          if (activeCell && activeCell.nodeIndex === item.index && activeCell.kind === "edge" && Number.isInteger(activeCell.heatmapRow) && Number.isInteger(activeCell.heatmapCol)) {
            const cw = hb.w / Math.max(1, hm.cols);
            const ch = hb.h / Math.max(1, hm.rows);
            ctx.strokeStyle = C.ochre;
            ctx.lineWidth = 1.6;
            ctx.strokeRect(hb.x + activeCell.heatmapCol * cw, hb.y + activeCell.heatmapRow * ch, cw, ch);
          }
          ctx.fillStyle = C.inkMuted;
          ctx.font = `600 10px ${FONT_MONO}`;
          ctx.textAlign = "center";
          ctx.textBaseline = "bottom";
          ctx.fillText(`W (${hm.rows}×${hm.cols})`, hb.x + hb.w * 0.5, hb.y - 5);
          ctx.restore();
        }
      }

      if (isFocused && item.edges.length > 0) {
        // Draw at most top 24 strongest edges for the focused neuron (2 batched strokes = instant 60fps!)
        const dstEdges = item.edges
          .filter((e) => e.dstIdx === activeCell.idx)
          .sort((a, b) => Math.abs(b.w) - Math.abs(a.w))
          .slice(0, 24);
        ctx.save();
        ctx.lineWidth = 1.6;
        ctx.globalAlpha = 0.85;
        ctx.strokeStyle = C.slate;
        ctx.beginPath();
        for (const e of dstEdges) {
          if (e.w < 0) continue;
          ctx.moveTo(e.x1, e.y1);
          ctx.lineTo(e.x2, e.y2);
        }
        ctx.stroke();
        ctx.strokeStyle = C.vermilion;
        ctx.beginPath();
        for (const e of dstEdges) {
          if (e.w >= 0) continue;
          ctx.moveTo(e.x1, e.y1);
          ctx.lineTo(e.x2, e.y2);
        }
        ctx.stroke();
        ctx.restore();
      } else if (!useHeatmap && item.edges.length > 0) {
        // Small layer (<= 200 edges) zoomed in: crisp 2-path batched slate/vermilion lines
        ctx.save();
        ctx.lineWidth = 0.9;
        ctx.globalAlpha = 0.34;
        ctx.strokeStyle = C.slate;
        ctx.beginPath();
        for (const e of item.edges) {
          if (e.w < 0) continue;
          if (Math.max(e.y1, e.y2) < visTop || Math.min(e.y1, e.y2) > visBot) continue;
          ctx.moveTo(e.x1, e.y1);
          ctx.lineTo(e.x2, e.y2);
        }
        ctx.stroke();
        ctx.strokeStyle = C.vermilion;
        ctx.beginPath();
        for (const e of item.edges) {
          if (e.w >= 0) continue;
          if (Math.max(e.y1, e.y2) < visTop || Math.min(e.y1, e.y2) > visBot) continue;
          ctx.moveTo(e.x1, e.y1);
          ctx.lineTo(e.x2, e.y2);
        }
        ctx.stroke();
        ctx.restore();
      }
    }

    // 3D Isometric Input & Kernel Slabs (for C_in > 1 conv!) with standardized 3-phase loop
    if (item.slabIn && item.slabK) {
      const kRows = item.slabK.rows;
      const kCols = item.slabK.cols;
      const outMap = item.maps[0];
      const maxStepsR = Math.max(1, item.slabIn.rows - kRows + 1);
      const maxStepsC = Math.max(1, item.slabIn.cols - kCols + 1);

      let ar = 0;
      let ac = 0;
      if (activeCell && activeCell.nodeIndex === item.index && activeCell.kind === "mapCell") {
        ar = clamp(activeCell.r, 0, maxStepsR - 1);
        ac = clamp(activeCell.c, 0, maxStepsC - 1);
      } else if (convPhase.phase === "sweep") {
        const idxStep = Math.floor(convPhase.localT * maxStepsR * maxStepsC) % (maxStepsR * maxStepsC);
        ar = Math.floor(idxStep / maxStepsC);
        ac = idxStep % maxStepsC;
      } else if (convPhase.phase === "emit") {
        ar = maxStepsR - 1;
        ac = maxStepsC - 1;
      }

      // Smooth stacking animation gliding previous spatial maps into the 3D input volume
      if (animPlaying && !activeCell && item.index > 0) {
        const prev = scene.items[item.index - 1];
        if (prev && Array.isArray(prev.maps) && prev.maps.length > 0) {
          drawStackTransition(ctx, prev, item, scaleMax, timeSec);
        }
      }

      const stackSpread = 1.0; // Steady 3D slab
      const inMax = colorMode === "global" ? globalMax : Math.max(0.05, slabMaxAbs(item.slabIn.slices));
      const hoverInDepth = (activeCell && activeCell.nodeIndex === item.index && activeCell.kind === "slabSlice" && activeCell.slab === "in") ? activeCell.depth : -1;
      const hoverKDepth = (activeCell && activeCell.nodeIndex === item.index && activeCell.kind === "slabSlice" && activeCell.slab === "k") ? activeCell.depth : -1;

      drawIsoSlab(ctx, item.slabIn, inMax, zoom, { r: ar, c: ac, h: kRows, w: kCols }, stackSpread, hoverInDepth);
      drawSlabLabel(ctx, item.slabIn, `Input Volume (${item.slabIn.totalDepth}×${item.slabIn.rows}×${item.slabIn.cols})`);

      drawIsoSlab(ctx, item.slabK, Math.max(0.05, slabMaxAbs(item.slabK.slices)), zoom, null, 1.0, hoverKDepth);
      drawSlabLabel(ctx, item.slabK, `3D Filter (${item.slabK.totalDepth}×${kRows}×${kCols})${item.hiddenDepth ? ` (+${item.hiddenDepth} hidden)` : ""}`);

      if (outMap) {
        const kxEnd = item.slabK.x + item.slabK.w + (item.slabK.slices.length - 1) * item.slabK.depthStep + 10;
        drawAnimatedTrace(ctx, kxEnd, 0, outMap.x - 10, outMap.centerY, C.sage, 1.4, 7);
      }

      // Concise sweep caption below conv slab
      ctx.save();
      ctx.fillStyle = C.ochre;
      ctx.font = `600 9.5px ${FONT_MONO}`;
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.fillText(animPlaying ? "3D filter sweeping across all input channels" : "Filter paused — hover any cell to inspect", item.x + item.w * 0.5, item.botY - 12);
      ctx.restore();
    }

    // Kernel tiles positioned directly beside the output row each kernel produces
    // Render TRUE 3D kernel shape (C_in × kH × kW) whenever in_channels > 1 (never flattened to 2D!)
    const allKVols = Array.isArray(item.layer?.kernel_volumes_all) ? item.layer.kernel_volumes_all : null;
    for (let ki = 0; ki < item.kernels.length; ki++) {
      const k = item.kernels[ki];
      if (k.y > visBot || k.y + k.rows * k.cell < visTop) continue;
      const vol3D = allKVols && is3D(allKVols[k.ch]) ? allKVols[k.ch] : null;
      if (vol3D && vol3D.length > 1) {
        const dShow = Math.min(vol3D.length, 6);
        const dStep = Math.max(2.5, Math.min(5, 18 / dShow));
        const hoverK = (activeCell && activeCell.nodeIndex === item.index && activeCell.kind === "slabSlice" && activeCell.slab === `krow:${k.ch}`) ? activeCell.depth : -1;
        drawIsoSlab(
          ctx,
          { x: k.x, y: k.y, w: k.cols * k.cell, h: k.rows * k.cell, cell: k.cell, slices: vol3D.slice(0, dShow), depthStep: dStep },
          Math.max(0.05, slabMaxAbs(vol3D)),
          zoom,
          null,
          1.0,
          hoverK
        );
        ctx.save();
        ctx.fillStyle = C.inkFaint;
        ctx.font = `600 7.5px ${FONT_MONO}`;
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        ctx.fillText(`F${k.ch + 1} (${vol3D.length}×${k.rows}×${k.cols})`, k.x - 5, k.centerY);
        ctx.restore();
      } else {
        drawMatrix2D(ctx, k.grid, k.x, k.y, k.cell, Math.max(0.05, slabMaxAbs([k.grid])), zoom, null, C.ruleStrong);
        ctx.save();
        ctx.fillStyle = C.inkFaint;
        ctx.font = `600 8px ${FONT_MONO}`;
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        ctx.fillText(`F${k.ch + 1}`, k.x - 5, k.centerY);
        ctx.restore();
      }
      const pairMap = item.maps[ki];
      if (pairMap && activeCell && activeCell.nodeIndex === item.index && (activeCell.ch === k.ch || activeCell.slab === `krow:${k.ch}`)) {
        drawAnimatedTrace(ctx, k.x + k.cols * k.cell + 4, k.centerY, pairMap.x - 4, pairMap.centerY, C.ochre, 1.2, 5);
      }
    }

    // Output feature maps (per-frame individual heatmap contrast in Per-Layer mode!)
    for (let mi = 0; mi < item.maps.length; mi++) {
      const m = item.maps[mi];
      if (m.y > visBot || m.y + m.rows * m.cell < visTop) continue;
      let hl = null;
      if (item.op === "conv" && animPlaying && !activeCell && mi === 0) {
        const tot = Math.max(1, m.rows * m.cols);
        const s = convPhase.phase === "sweep" ? Math.floor(convPhase.localT * tot) % tot : (convPhase.phase === "emit" ? tot - 1 : 0);
        hl = { r: Math.floor(s / m.cols), c: s % m.cols, color: convPhase.phase === "emit" ? C.sage : C.ochre };
      } else if (item.op === "pool" && animPlaying && !activeCell && mi === 0) {
        const s = Math.floor(timeSec * 0.9) % Math.max(1, m.rows * m.cols);
        hl = { r: Math.floor(s / m.cols), c: s % m.cols, color: C.ochre };
      } else if (activeCell && activeCell.nodeIndex === item.index && activeCell.kind === "mapCell" && activeCell.ch === m.ch) {
        hl = { r: activeCell.r, c: activeCell.c, color: C.sage };
      }
      const frameScaleMax = colorMode === "global" ? globalMax : Math.max(0.05, slabMaxAbs([m.grid]));
      drawMatrix2D(ctx, m.grid, m.x, m.y, m.cell, frameScaleMax, zoom, hl, C.ruleStrong);
      if (item.op === "conv" && item.maps.length > 1) {
        ctx.save();
        ctx.fillStyle = C.inkFaint;
        ctx.font = `600 8px ${FONT_MONO}`;
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText(`M${m.ch + 1}`, m.x + m.cols * m.cell + 5, m.centerY);
        ctx.restore();
      }
    }

    // Smooth 2D-maps -> 1D-vector unroll animation for Flatten (e.g. 2x7x7 -> 1x98)
    if (item.op === "flatten" && item.bars.length > 0 && item.index > 0) {
      const prev = scene.items[item.index - 1];
      if (prev && Array.isArray(prev.maps) && prev.maps.length > 0) {
        drawFlattenUnroll(ctx, prev, item, scaleMax, timeSec, animPlaying, activeCell);
      }
    }

    // 1D bars (activation / norm / flatten)
    for (const bar of item.bars) {
      if (bar.y > visBot || bar.y + bar.h < visTop) continue;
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
      if (n.y + n.r < visTop || n.y - n.r > visBot) continue;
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

      if (n.r * 2 * zoom >= 18) {
        ctx.fillStyle = f.fg;
        ctx.font = `700 ${clamp(n.r * 0.65, 7, 12)}px ${FONT_MONO}`;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(item.op === "head" || item.op === "softmax" ? n.label : fmtNum(n.val, 1), n.x, n.y);
      }

      if (item.op === "softmax") {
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

  // 4. Cross-layer trace links for hovered/locked cell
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

function stepDescriptiveTitle(layer, op) {
  switch (op) {
    case "input": return { title: "Input Image", sub: "Raw 28×28 grayscale pixel brightness (0 to 1)" };
    case "standardize": return { title: "Standardize", sub: "Shifts & scales pixels for steady learning" };
    case "conv": return { title: "Convolution", sub: "Slides learned filters to spot edges & patterns" };
    case "pool": return { title: layer?.module_type || "Pooling", sub: "Shrinks maps by keeping the strongest signal" };
    case "activation": return { title: layer?.module_type || "Activation", sub: "Shapes values (e.g. zeroes negatives)" };
    case "norm": return { title: layer?.module_type || "Batch Normalization", sub: "Re-centers values around 0" };
    case "dropout": return { title: layer?.module_type || "Dropout", sub: "Regularizes during training (off in eval)" };
    case "flatten": return { title: "Flatten", sub: "Unrolls 2D maps into one 1D list" };
    case "linear": return { title: "Linear Layer", sub: "Weighted sum of clues + bias" };
    case "head": return { title: "Output Logits (Before Softmax)", sub: "Raw score for each digit 0–9" };
    case "softmax": return { title: "Softmax Probabilities", sub: "Turns raw scores into percentages (sum = 100%)" };
    default: return { title: layer?.module_type || layer?.name || "Transform", sub: "Transforms previous step into next stage" };
  }
}

function drawLayerHeader(ctx, item, example, probeResult) {
  const cx = item.x + item.w * 0.5;
  const info = stepDescriptiveTitle(item.layer, item.op);
  ctx.save();
  ctx.textAlign = "center";
  ctx.textBaseline = "bottom";

  // Numbered descriptive step badge
  ctx.fillStyle = item.op === "input" || item.op === "softmax" ? C.sage : C.slate;
  ctx.font = `700 10.5px ${FONT_MONO}`;
  ctx.fillText(`Step ${item.index + 1} · ${info.title}`, cx, item.topY - 38);

  // Layer name + shape
  ctx.fillStyle = C.ink;
  ctx.font = `600 11px ${FONT_SANS}`;
  const rawName = item.layer?.name || "";
  ctx.fillText(`${rawName ? `${rawName}  ·  ` : ""}${fmtShape(item.layer?.output_shape)}`, cx, item.topY - 23);

  // Calm plain-English one-liner
  ctx.fillStyle = C.inkMuted;
  ctx.font = `400 9.5px ${FONT_SANS}`;
  ctx.fillText(info.sub, cx, item.topY - 9);

  if (item.op === "input" && example?.label !== undefined && example?.label !== null) {
    ctx.fillStyle = C.sage;
    ctx.font = `700 11px ${FONT_MONO}`;
    ctx.fillText(`True: ${example.label}`, cx, item.topY - 54);
  } else if (item.op === "softmax" && probeResult) {
    const pred = probeResult.prediction;
    const hasTruth = example?.label !== undefined && example?.label !== null;
    const ok = hasTruth && Number(pred) === Number(example.label);
    ctx.fillStyle = hasTruth ? (ok ? C.sage : C.vermilion) : C.slate;
    ctx.font = `700 11px ${FONT_MONO}`;
    ctx.fillText(`Guess ${pred}${hasTruth ? (ok ? " · RIGHT" : " · WRONG") : ""}`, cx, item.topY - 54);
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

function drawFlattenUnroll(ctx, prevItem, flatItem, scaleMax, timeSec, animPlaying, activeCell) {
  const maps = prevItem.maps;
  const bars = flatItem.bars;
  if (!maps.length || !bars.length) return;

  // Build ordered list of real source cells: map 0 row-major, map 1 row-major, ...
  const srcCells = [];
  for (let mi = 0; mi < maps.length; mi++) {
    const m = maps[mi];
    for (let r = 0; r < m.rows; r++) {
      for (let c = 0; c < m.cols; c++) {
        srcCells.push({
          mi,
          r,
          c,
          x: m.x + (c + 0.5) * m.cell,
          y: m.y + (r + 0.5) * m.cell,
          cell: m.cell,
          val: Number(m.grid?.[r]?.[c] ?? 0),
        });
      }
    }
  }
  const count = Math.min(srcCells.length, bars.length);
  if (count === 0) return;

  ctx.save();
  // Smooth animated gliding cell wave (row-major unroll from 2D maps -> 1D slots)
  const hoverIdx = (activeCell && activeCell.nodeIndex === flatItem.index && Number.isInteger(activeCell.i))
    ? clamp(activeCell.i, 0, count - 1)
    : -1;

  // Show solid bracket/arc line ONLY when a specific cell is selected/hovered!
  if (hoverIdx >= 0) {
    const src = srcCells[hoverIdx];
    const dst = bars[hoverIdx];
    const midX = (src.x + dst.x) * 0.5;
    const midY = (src.y + dst.y) * 0.5;
    ctx.strokeStyle = C.ochre;
    ctx.lineWidth = 1.9;
    ctx.beginPath();
    ctx.moveTo(src.x, src.y);
    ctx.quadraticCurveTo(midX, midY, dst.x, dst.y + dst.h * 0.5);
    ctx.stroke();
    ctx.strokeRect(src.x - src.cell * 0.5, src.y - src.cell * 0.5, src.cell, src.cell);
  } else if (animPlaying) {
    // 6-cell silky wave gliding continuously along the unroll order
    const waveLen = 6;
    const headPos = (timeSec * 2.6) % count;
    for (let k = 0; k < waveLen; k++) {
      const idx = (Math.floor(headPos) - k + count) % count;
      const frac = clamp((headPos - Math.floor(headPos) + k) / waveLen, 0, 1);
      // Smooth ease-in-out
      const t = frac < 0.5 ? 2 * frac * frac : 1 - Math.pow(-2 * frac + 2, 2) / 2;
      const src = srcCells[idx];
      const dst = bars[idx];
      const tx = dst.x + dst.w * 0.5;
      const ty = dst.y + dst.h * 0.5;
      const midX = (src.x + tx) * 0.5;
      const midY = (src.y + ty) * 0.5 - 12;
      const inv = 1 - t;
      const gx = inv * inv * src.x + 2 * inv * t * midX + t * t * tx;
      const gy = inv * inv * src.y + 2 * inv * t * midY + t * t * ty;
      const gw = src.cell + (dst.w - src.cell) * t;
      const gh = src.cell + (dst.h - src.cell) * t;

      // Subtle guide arc for lead cell
      if (k === 0) {
        ctx.strokeStyle = C.ochre;
        ctx.globalAlpha = 0.55;
        ctx.lineWidth = 1.25;
        ctx.beginPath();
        ctx.moveTo(src.x, src.y);
        ctx.quadraticCurveTo(midX, midY, tx, ty);
        ctx.stroke();
        ctx.strokeRect(src.x - src.cell * 0.5, src.y - src.cell * 0.5, src.cell, src.cell);
        ctx.strokeRect(dst.x, dst.y, dst.w, dst.h);
      }

      const f = divFill(src.val, scaleMax);
      ctx.globalAlpha = 1 - k * 0.13;
      ctx.fillStyle = f.bg;
      ctx.fillRect(gx - gw * 0.5, gy - gh * 0.5, gw, gh);
      ctx.strokeStyle = k === 0 ? C.ochre : C.ink;
      ctx.lineWidth = k === 0 ? 1.6 : 0.8;
      ctx.strokeRect(gx - gw * 0.5, gy - gh * 0.5, gw, gh);
    }
  }
  ctx.restore();
}

function drawStackTransition(ctx, prevItem, convItem, scaleMax, timeSec) {
  const maps = prevItem.maps;
  const slab = convItem.slabIn;
  if (!maps?.length || !slab?.slices?.length) return;
  const count = Math.min(maps.length, slab.slices.length);
  if (count <= 0) return;

  const waveLen = Math.min(4, count);
  const headPos = (timeSec * 1.4) % count;

  ctx.save();
  for (let k = 0; k < waveLen; k++) {
    const d = (Math.floor(headPos) - k + count) % count;
    const frac = clamp((headPos - Math.floor(headPos) + k) / waveLen, 0, 1);
    const t = frac < 0.5 ? 2 * frac * frac : 1 - Math.pow(-2 * frac + 2, 2) / 2;
    const src = maps[d];
    const sx = src.x + src.cols * src.cell * 0.5;
    const sy = src.y + src.rows * src.cell * 0.5;
    const tx = slab.x + d * slab.depthStep + slab.w * 0.5;
    const ty = slab.y - d * slab.depthStep * 0.7 + slab.h * 0.5;
    const gx = sx + (tx - sx) * t;
    const gy = sy + (ty - sy) * t - Math.sin(t * Math.PI) * 18;
    const gw = src.cols * src.cell + (slab.w - src.cols * src.cell) * t;
    const gh = src.rows * src.cell + (slab.h - src.rows * src.cell) * t;

    ctx.globalAlpha = (1 - k * 0.18) * 0.85;
    ctx.fillStyle = C.paperCell;
    ctx.strokeStyle = k === 0 ? C.ochre : C.slate;
    ctx.lineWidth = k === 0 ? 1.8 : 0.9;
    ctx.fillRect(gx - gw * 0.5, gy - gh * 0.5, gw, gh);
    ctx.strokeRect(gx - gw * 0.5, gy - gh * 0.5, gw, gh);
  }
  ctx.restore();
  void scaleMax;
}

function drawIsoSlab(ctx, slab, maxAbs, zoom, prism, spread = 1.0, hoverDepth = -1) {
  const n = slab.slices.length;
  const effStep = slab.depthStep * spread;
  for (let d = n - 1; d >= 0; d--) {
    const ox = slab.x + d * effStep;
    const oy = slab.y - d * effStep * 0.7;
    // Peel back every slice IN FRONT OF the hovered slice so the hovered layer is crystal clear!
    const peeled = hoverDepth >= 0 && d < hoverDepth;
    const isTarget = hoverDepth >= 0 && d === hoverDepth;
    const sliceMax = Math.max(0.05, slabMaxAbs([slab.slices[d]]));

    ctx.save();
    if (peeled) {
      // Ghost outline only for slices above the cursor
      ctx.globalAlpha = 0.08;
      ctx.strokeStyle = C.inkMuted;
      ctx.lineWidth = 0.8;
      ctx.strokeRect(ox, oy, slab.w, slab.h);
      ctx.restore();
      continue;
    }

    drawMatrix2D(
      ctx,
      slab.slices[d],
      ox,
      oy,
      slab.cell,
      prism ? maxAbs : sliceMax,
      zoom,
      null,
      isTarget ? C.ochre : C.ruleStrong
    );
    if (isTarget) {
      ctx.strokeStyle = C.ochre;
      ctx.lineWidth = 2.2;
      ctx.strokeRect(ox, oy, slab.w, slab.h);
    }
    if (prism) {
      ctx.strokeStyle = C.ochre;
      ctx.lineWidth = d === 0 || isTarget ? 2 : 1.1;
      ctx.globalAlpha = d === 0 || isTarget ? 0.95 : 0.55;
      ctx.strokeRect(ox + prism.c * slab.cell, oy + prism.r * slab.cell, prism.w * slab.cell, prism.h * slab.cell);
    }
    ctx.restore();
  }
  if (prism && n > 1) {
    const x0 = slab.x + prism.c * slab.cell;
    const y0 = slab.y + prism.r * slab.cell;
    const x1 = x0 + (n - 1) * effStep;
    const y1 = y0 - (n - 1) * effStep * 0.7;
    const pw = prism.w * slab.cell;
    const ph = prism.h * slab.cell;
    ctx.save();
    ctx.strokeStyle = C.ochre;
    ctx.lineWidth = 1.1;
    ctx.setLineDash([3, 2]);
    for (const [dx, dy] of [[0, 0], [pw, 0], [0, ph], [pw, ph]]) {
      ctx.beginPath();
      ctx.moveTo(x0 + dx, y0 + dy);
      ctx.lineTo(x1 + dx, y1 + dy);
      ctx.stroke();
    }
    ctx.setLineDash([]);
    ctx.restore();
  }
}

function drawMatrix2D(ctx, grid, x, y, cell, maxAbs, zoom, hl, borderColor) {
  if (!is2D(grid)) return;
  const rows = grid.length;
  const cols = grid[0].length;
  const showNums = cell * zoom >= 18;
  const showGrid = cell * zoom >= 7;

  ctx.save();
  // Opaque warm drafting-paper backing so stacked 3D slices never bleed muddy numbers through!
  ctx.fillStyle = C.paperCell;
  ctx.fillRect(x, y, cols * cell, rows * cell);

  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const v = Number(grid[r][c]) || 0;
      const f = divFill(v, maxAbs);
      ctx.fillStyle = f.bg;
      ctx.fillRect(x + c * cell, y + r * cell, cell, cell);
      if (showGrid) {
        ctx.strokeStyle = C.ruleFaint;
        ctx.lineWidth = 0.5 / Math.max(0.5, Math.min(2, zoom));
        ctx.strokeRect(x + c * cell, y + r * cell, cell, cell);
      }
      if (showNums) {
        const label = fmtNum(v, 2);
        const fitW = (cell * 0.88) / Math.max(2.6, label.length * 0.58);
        const fontPx = clamp(Math.min(cell * 0.36, fitW), 2.5, cell * 0.42);
        ctx.fillStyle = f.fg;
        ctx.font = `700 ${fontPx.toFixed(2)}px ${FONT_MONO}`;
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

export function hitTest(scene, wx, wy, zoom = 1, lockedCell = null) {
  if (!scene || !scene.items) return null;

  for (const item of scene.items) {
    // 0b. Hit-test 3D isometric slab slices (hovering peels back every layer ABOVE the cursor!)
    for (const [slabKey, slabObj, label] of [
      ["in", item.slabIn, "Input Depth Slice"],
      ["k", item.slabK, "3D Filter Depth Slice"],
    ]) {
      if (!slabObj || !Array.isArray(slabObj.slices)) continue;
      for (let d = 0; d < slabObj.slices.length; d++) {
        const ox = slabObj.x + d * slabObj.depthStep;
        const oy = slabObj.y - d * slabObj.depthStep * 0.7;
        if (wx >= ox && wx <= ox + slabObj.w && wy >= oy && wy <= oy + slabObj.h) {
          return {
            kind: "slabSlice",
            nodeIndex: item.index,
            slab: slabKey,
            depth: d,
            layer: item.layer,
            traceLinks: [],
            formulaInfo: {
              title: `${label} #${d + 1} of ${slabObj.totalDepth}`,
              category: "3D Slice",
              parts: [
                { text: `[${slabObj.rows}×${slabObj.cols}]`, role: "output" },
                { text: `  at depth ${d}`, role: "op" },
              ],
              legend: [{ label: "peeled slice", color: C.ochre }],
              note: "Slices in front of your cursor turn transparent so you can read this layer clearly.",
            },
          };
        }
      }
    }

    // 1. Neuron circles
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

    // 2. O(1) probe ANY single weight inside the cached weight heatmap W (zero lag even on 200×200!)
    if (item.heatmapBox && item.weightSlice && is2D(item.weightSlice)) {
      const hb = item.heatmapBox;
      if (wx >= hb.x && wx <= hb.x + hb.w && wy >= hb.y && wy <= hb.y + hb.h) {
        const rows = item.weightSlice.length;
        const cols = item.weightSlice[0]?.length || 0;
        if (rows > 0 && cols > 0) {
          const row = clamp(Math.floor(((wy - hb.y) / hb.h) * rows), 0, rows - 1);
          const col = clamp(Math.floor(((wx - hb.x) / hb.w) * cols), 0, cols - 1);
          const w = Number(item.weightSlice[row]?.[col] ?? 0);
          const prevItem = item.index > 0 ? scene.items[item.index - 1] : null;
          const srcNode = prevItem?.neurons?.[col] || prevItem?.bars?.[col] || null;
          const dstNode = item.neurons?.[row] || null;
          const srcVal = Number(srcNode?.val ?? item.layer?.in_preview?.[col] ?? 0);
          const srcLabel = srcNode?.label || `in[${col}]`;
          const dstLabel = dstNode?.label || `out[${row}]`;
          const x1 = srcNode ? (srcNode.x + (srcNode.r ?? srcNode.w ?? 0)) : hb.x;
          const y1 = srcNode ? (srcNode.y + (srcNode.r ? 0 : (srcNode.h ?? 0) * 0.5)) : hb.y + ((col + 0.5) / cols) * hb.h;
          const x2 = dstNode ? (dstNode.x - (dstNode.r ?? 0)) : hb.x + hb.w;
          const y2 = dstNode ? dstNode.y : hb.y + ((row + 0.5) / rows) * hb.h;
          return {
            kind: "edge",
            nodeIndex: item.index,
            srcIdx: col,
            dstIdx: row,
            heatmapRow: row,
            heatmapCol: col,
            layer: item.layer,
            traceLinks: [{ x1, y1, x2, y2, role: w >= 0 ? "weight" : "weight_neg" }],
            formulaInfo: {
              title: `Weight W[${row}, ${col}]`,
              category: "Formula",
              parts: [
                { text: fmtNum(srcVal, 2), role: "input" },
                { text: " × ", role: "op" },
                { text: fmtSignedInline(w, 3), role: w >= 0 ? "weight" : "weight_neg" },
                { text: " = ", role: "op" },
                { text: fmtSignedInline(srcVal * w, 3), role: "output" },
              ],
              legend: FORMULA_LEGEND_FULL,
              note: `Direct connection from ${srcLabel} → ${dstLabel} (${w >= 0 ? "pushes up" : "pushes down"}). Click to lock.`,
            },
          };
        }
      }
    }

    // 2b. Direct weight line probing (all edges on small layers, or top-24 drawn edges on focused neuron)
    const edgesToTest = item.edges.length <= 200
      ? item.edges
      : (lockedCell && lockedCell.nodeIndex === item.index && lockedCell.kind === "neuron"
        ? item.edges
          .filter((e) => e.dstIdx === lockedCell.idx)
          .sort((a, b) => Math.abs(b.w) - Math.abs(a.w))
          .slice(0, 24)
        : []);
    if (edgesToTest.length > 0) {
      const tol = Math.max(3, 6 / Math.max(0.3, zoom));
      for (const e of edgesToTest) {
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
    }

    // 3. 2D output feature map / input cells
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

    // 4. 1D bars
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
 * Stateful WorldScene class owning its offscreen MLP weight heatmap cache.
 */
export class WorldScene {
  constructor() {
    this.scene = null;
    this._heatmapCache = new Map();
  }

  buildLayout(layers, opts = {}) {
    this.scene = buildLayout(layers, opts);
    return this.scene;
  }

  render(opts = {}) {
    render({
      ...opts,
      scene: opts.scene || this.scene,
      heatmapCache: this._heatmapCache,
    });
  }

  hitTest(sceneOrWx, wxOrWy, wyOrZoom, maybeZoom, maybeLocked = null) {
    if (sceneOrWx && typeof sceneOrWx === "object" && Array.isArray(sceneOrWx.items)) {
      return hitTest(sceneOrWx, wxOrWy, wyOrZoom, maybeZoom, maybeLocked);
    }
    return hitTest(this.scene, sceneOrWx, wxOrWy, wyOrZoom, maybeZoom);
  }
}
