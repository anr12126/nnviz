/**
 * Crisp drafting-paper, beginner-friendly visual explainers for neural network ops.
 * Pure modern ES module, zero build step, warm paper palette (no neon/glow/glass).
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
  slateMid: "rgba(47, 93, 138, 0.35)",
  vermilion: "#C94A2E",
  vermilionSoft: "rgba(201, 74, 46, 0.14)",
  vermilionMid: "rgba(201, 74, 46, 0.35)",
  ochre: "#B8860B",
  ochreSoft: "rgba(184, 134, 11, 0.16)",
  sage: "#3D6B52",
  sageSoft: "rgba(61, 107, 82, 0.14)",
};

const FONT_MONO = '"SF Mono", "JetBrains Mono", ui-monospace, Menlo, monospace';
const FONT_SANS = '"Inter", "Helvetica Neue", Helvetica, Arial, system-ui, sans-serif';

// --- Small deterministic helpers ---

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function hashSeed(str) {
  const s = String(str || "layer");
  let h = 2166136261 >>> 0;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h || 1;
}

function seededRand(seed) {
  let x = seed >>> 0 || 123456789;
  return () => {
    x ^= x << 13;
    x ^= x >>> 17;
    x ^= x << 5;
    return ((x >>> 0) % 100000) / 100000;
  };
}

function findBlob(nodeState, names) {
  const blobs = nodeState?.blobs || {};
  for (const name of names) {
    const b = blobs[name];
    if (b && b.data && b.data.length > 0) return { name, ...b };
  }
  return null;
}

function fmtNum(v, digits = 2) {
  if (!Number.isFinite(v)) return "0.00";
  const sign = v < 0 ? "−" : "";
  const abs = Math.abs(v);
  if (abs >= 100) return `${sign}${abs.toFixed(0)}`;
  return `${sign}${abs.toFixed(digits)}`;
}

function fmtSigned(v, digits = 2) {
  if (!Number.isFinite(v)) return "0.00";
  if (Math.abs(v) < 1e-6) return "0.00";
  return `${v > 0 ? "+" : "−"}${Math.abs(v).toFixed(digits)}`;
}

function getBox(box) {
  return {
    x: Number(box?.x ?? 0),
    y: Number(box?.y ?? 0),
    w: Math.max(40, Number(box?.w ?? 200)),
    h: Math.max(30, Number(box?.h ?? 120)),
  };
}

function crop2D(grid, targetR, targetC) {
  if (!Array.isArray(grid) || grid.length === 0 || !Array.isArray(grid[0])) return null;
  const srcR = grid.length;
  const srcC = grid[0].length;
  const startR = srcR > targetR ? Math.floor((srcR - targetR) / 2) : 0;
  const startC = srcC > targetC ? Math.floor((srcC - targetC) / 2) : 0;
  const rows = Math.min(targetR, srcR);
  const cols = Math.min(targetC, srcC);
  const out = [];
  for (let r = 0; r < rows; r++) {
    const row = [];
    for (let c = 0; c < cols; c++) {
      const v = Number(grid[startR + r]?.[startC + c]);
      row.push(Number.isFinite(v) ? v : 0);
    }
    out.push(row);
  }
  return out;
}

function getPreview2D(preview, ch = 0) {
  if (!Array.isArray(preview) || preview.length === 0) return null;
  if (Array.isArray(preview[0]) && Array.isArray(preview[0][0])) {
    return preview[Math.min(ch, preview.length - 1)] || null;
  }
  if (Array.isArray(preview[0])) return preview;
  return null;
}

function getPreview1D(preview) {
  if (!Array.isArray(preview) || preview.length === 0) return null;
  const out = [];
  const walk = (x) => {
    if (out.length >= 64) return;
    if (Array.isArray(x)) {
      for (let i = 0; i < x.length; i++) walk(x[i]);
    } else if (typeof x === "number" && Number.isFinite(x)) {
      out.push(x);
    }
  };
  walk(preview);
  return out.length > 0 ? out : null;
}

function fmtSignedInline(v, digits = 2) {
  if (!Number.isFinite(v)) return "0.00";
  const abs = Math.abs(v);
  return v < 0 ? `(−${abs.toFixed(digits)})` : abs.toFixed(digits);
}

function distToSeg(px, py, x1, y1, x2, y2) {
  const dx = x2 - x1;
  const dy = y2 - y1;
  const lenSq = dx * dx + dy * dy;
  if (lenSq < 1e-6) return Math.hypot(px - x1, py - y1);
  const t = clamp(((px - x1) * dx + (py - y1) * dy) / lenSq, 0, 1);
  return Math.hypot(px - (x1 + t * dx), py - (y1 + t * dy));
}

function inferDims(node, weightBlob, probeLayer = null) {
  if (probeLayer && (probeLayer.total_in > 0 || probeLayer.total_out > 0)) {
    return {
      totalIn: Math.max(1, Number(probeLayer.total_in) || 8),
      totalOut: Math.max(1, Number(probeLayer.total_out) || 6),
    };
  }
  const inShape = Array.isArray(node?.input_shapes?.[0])
    ? node.input_shapes[0]
    : Array.isArray(node?.in_shape)
      ? node.in_shape
      : null;
  const outShape = Array.isArray(node?.output_shapes?.[0])
    ? node.output_shapes[0]
    : Array.isArray(node?.out_shape)
      ? node.out_shape
      : null;
  let totalIn = 0;
  let totalOut = 0;

  if (weightBlob && Array.isArray(weightBlob.shape) && weightBlob.shape.length >= 2) {
    totalOut = Math.max(1, Number(weightBlob.shape[0]) || 1);
    totalIn = Math.max(1, Number(weightBlob.shape[1]) || 1);
  } else {
    if (inShape && inShape.length >= 2) totalIn = Number(inShape[inShape.length - 1]) || 0;
    else if (inShape && inShape.length === 1) totalIn = Number(inShape[0]) || 0;
    if (outShape && outShape.length >= 2) totalOut = Number(outShape[outShape.length - 1]) || 0;
    else if (outShape && outShape.length === 1) totalOut = Number(outShape[0]) || 0;
  }

  return {
    totalIn: Math.max(1, totalIn || 8),
    totalOut: Math.max(1, totalOut || 6),
  };
}

function drawRoundedRect(ctx, x, y, w, h, r = 0) {
  if (r <= 0) {
    ctx.beginPath();
    ctx.rect(x, y, w, h);
    return;
  }
  const rr = Math.min(r, w * 0.5, h * 0.5);
  ctx.beginPath();
  ctx.moveTo(x + rr, y);
  ctx.lineTo(x + w - rr, y);
  ctx.arcTo(x + w, y, x + w, y + rr, rr);
  ctx.lineTo(x + w, y + h - rr);
  ctx.arcTo(x + w, y + h, x + w - rr, y + h, rr);
  ctx.lineTo(x + rr, y + h);
  ctx.arcTo(x, y + h, x, y + h - rr, rr);
  ctx.lineTo(x, y + rr);
  ctx.arcTo(x, y, x + rr, y, rr);
  ctx.closePath();
}

function drawArrow(ctx, x1, y1, x2, y2, color, lineWidth = 1.4, headSize = 6) {
  const angle = Math.atan2(y2 - y1, x2 - x1);
  ctx.save();
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = lineWidth;
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x2, y2);
  ctx.stroke();

  ctx.beginPath();
  ctx.moveTo(x2, y2);
  ctx.lineTo(x2 - headSize * Math.cos(angle - Math.PI / 6), y2 - headSize * Math.sin(angle - Math.PI / 6));
  ctx.lineTo(x2 - headSize * Math.cos(angle + Math.PI / 6), y2 - headSize * Math.sin(angle + Math.PI / 6));
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

function drawHairlineFrame(ctx, b, titleText, badgeText) {
  ctx.save();
  ctx.fillStyle = C.paperCell;
  ctx.fillRect(b.x, b.y, b.w, b.h);
  ctx.strokeStyle = C.rule;
  ctx.lineWidth = 1;
  ctx.strokeRect(b.x + 0.5, b.y + 0.5, b.w - 1, b.h - 1);
  if (titleText) {
    ctx.fillStyle = C.inkMuted;
    ctx.font = `600 10px ${FONT_SANS}`;
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.fillText(titleText, b.x + 8, b.y + 6);
  }
  if (badgeText) {
    ctx.fillStyle = C.inkFaint;
    ctx.font = `500 9.5px ${FONT_MONO}`;
    ctx.textAlign = "right";
    ctx.textBaseline = "top";
    ctx.fillText(badgeText, b.x + b.w - 8, b.y + 6);
  }
  ctx.restore();
}

function valueToCellColor(val, maxAbs = 1) {
  const n = clamp(val / Math.max(1e-5, maxAbs), -1, 1);
  if (n >= 0) {
    const a = 0.08 + n * 0.72;
    return `rgba(47, 93, 138, ${a.toFixed(3)})`;
  }
  const a = 0.08 + Math.abs(n) * 0.72;
  return `rgba(201, 74, 46, ${a.toFixed(3)})`;
}

// ===========================================================================
// 1. Neuron Layout & Connected Web (Linear / Head / MLP layers)
// ===========================================================================

/**
 * Deterministic curated slice of neurons + weighted edges for a node.
 * Returns { inputs, outputs, edges, totalIn, totalOut, shownIn, shownOut }.
 */
export function buildNeuronLayout(node, nodeState, box, maxNeurons = 12, probeLayer = null) {
  const b = getBox(box);
  const limit = clamp(Math.round(Number(maxNeurons) || 12), 4, 32);

  const wBlob = findBlob(nodeState, ["weight", "weight_sample", "w", "w_sample"]);
  const gBlob = findBlob(nodeState, ["grad", "grad_sample", "g", "g_sample"]);
  const aBlob = findBlob(nodeState, ["act", "act_sample", "a", "a_sample"]);
  const bBlob = findBlob(nodeState, ["bias", "bias_sample", "b"]);

  const pIn = probeLayer ? getPreview1D(probeLayer.in_preview) : null;
  const pOut = probeLayer ? getPreview1D(probeLayer.out_preview) : null;
  const pW = probeLayer && Array.isArray(probeLayer.weight_slice) && Array.isArray(probeLayer.weight_slice[0]) ? probeLayer.weight_slice : null;
  const pB = probeLayer && Array.isArray(probeLayer.bias_slice) ? probeLayer.bias_slice : null;

  const { totalIn, totalOut } = inferDims(node, wBlob, probeLayer);
  const shownIn = Math.min(totalIn, limit, pIn ? pIn.length : limit);
  const shownOut = Math.min(totalOut, limit, pOut ? pOut.length : limit);

  const rand = seededRand(hashSeed(node?.id || node?.name || "neuron"));
  const wData = wBlob?.data || null;
  const gData = gBlob?.data || null;
  const aData = aBlob?.data || null;
  const bData = bBlob?.data || null;

  const wCols = Array.isArray(wBlob?.shape) && wBlob.shape.length >= 2 ? Number(wBlob.shape[1]) || 0 : 0;
  const wRows = Array.isArray(wBlob?.shape) && wBlob.shape.length >= 2 ? Number(wBlob.shape[0]) || 0 : 0;

  const padX = clamp(b.w * 0.16, 18, 64);
  const padTop = clamp(b.h * 0.14, 16, 36);
  const padBot = clamp(b.h * 0.15, 18, 38);
  const usableH = Math.max(24, b.h - padTop - padBot);

  const maxCount = Math.max(shownIn, shownOut);
  const stepY = usableH / Math.max(1, maxCount);
  const r = clamp(Math.min(stepY * 0.36, b.w * 0.048, 13), 3.2, 12);

  const leftX = b.x + padX;
  const rightX = b.x + b.w - padX;

  const inputs = [];
  const inGap = shownIn > 1 ? usableH / (shownIn - 1) : 0;
  const inStartY = shownIn > 1 ? b.y + padTop : b.y + padTop + usableH * 0.5;
  for (let i = 0; i < shownIn; i++) {
    const srcIdx = shownIn === totalIn ? i : Math.round((i * (totalIn - 1)) / Math.max(1, shownIn - 1));
    const val = pIn && i < pIn.length
      ? Number(pIn[i])
      : aData && aData.length > 0 ? Number(aData[i % aData.length]) : (rand() * 1.6 - 0.5);
    inputs.push({
      x: leftX,
      y: inStartY + i * inGap,
      r,
      label: `x${srcIdx}`,
      value: Number.isFinite(val) ? val : 0,
      index: srcIdx,
    });
  }

  const outputs = [];
  const outGap = shownOut > 1 ? usableH / (shownOut - 1) : 0;
  const outStartY = shownOut > 1 ? b.y + padTop : b.y + padTop + usableH * 0.5;
  for (let j = 0; j < shownOut; j++) {
    const dstIdx = shownOut === totalOut ? j : Math.round((j * (totalOut - 1)) / Math.max(1, shownOut - 1));
    const bias = pB && j < pB.length
      ? Number(pB[j])
      : bData && bData.length > 0 ? Number(bData[j % bData.length]) : (rand() * 0.4 - 0.2);
    const val = pOut && j < pOut.length
      ? Number(pOut[j])
      : aData && aData.length > 0 ? Number(aData[(j + shownIn) % aData.length]) : (rand() * 1.8 - 0.4);
    outputs.push({
      x: rightX,
      y: outStartY + j * outGap,
      r,
      label: node?.is_head ? `${dstIdx}` : `h${dstIdx}`,
      value: Number.isFinite(val) ? val : 0,
      bias: Number.isFinite(bias) ? bias : 0,
      index: dstIdx,
    });
  }

  const edges = [];
  for (let j = 0; j < shownOut; j++) {
    for (let i = 0; i < shownIn; i++) {
      let weight;
      if (pW && j < pW.length && i < (pW[j]?.length || 0)) {
        weight = Number(pW[j][i]);
      } else if (wData && wData.length > 0) {
        if (wRows > 0 && wCols > 0) {
          const ri = Math.min(wRows - 1, Math.floor((j * wRows) / Math.max(1, shownOut)));
          const ci = Math.min(wCols - 1, Math.floor((i * wCols) / Math.max(1, shownIn)));
          weight = Number(wData[ri * wCols + ci]);
        } else {
          weight = Number(wData[(j * shownIn + i) % wData.length]);
        }
      } else {
        weight = (rand() * 2 - 1) * 0.9;
      }
      if (!Number.isFinite(weight)) weight = 0;

      let grad = 0;
      if (gData && gData.length > 0) {
        grad = Number(gData[(j * shownIn + i) % gData.length]);
        if (!Number.isFinite(grad)) grad = 0;
      } else {
        grad = (rand() * 2 - 1) * 0.12;
      }

      edges.push({
        x1: inputs[i].x,
        y1: inputs[i].y,
        x2: outputs[j].x,
        y2: outputs[j].y,
        weight,
        grad,
        srcIdx: i,
        dstIdx: j,
        srcLabel: inputs[i].label,
        dstLabel: outputs[j].label,
      });
    }
  }

  return {
    inputs,
    outputs,
    edges,
    totalIn,
    totalOut,
    shownIn,
    shownOut,
  };
}

/**
 * Draw real connected neuron circles and slate (+w) / vermilion (−w) weight lines.
 * Supports hover highlighting and optional math banner.
 */
export function drawNeuronWeb(ctx, node, nodeState, box, opts = {}) {
  const b = getBox(box);
  const {
    maxNeurons = 12,
    hoveredDetail = null,
    timeSec = 0,
    flowMode = "both",
    showMath = false,
    probeLayer = null,
  } = opts;

  const layout = buildNeuronLayout(node, nodeState, b, maxNeurons, probeLayer);
  const { inputs, outputs, edges, totalIn, totalOut, shownIn, shownOut } = layout;

  let maxAbsW = 0.01;
  for (const e of edges) {
    const a = Math.abs(e.weight);
    if (a > maxAbsW) maxAbsW = a;
  }

  const hoverType = hoveredDetail?.type || null;
  const hoverIdx = Number.isInteger(hoveredDetail?.index) ? hoveredDetail.index : -1;
  const hoverSrc = Number.isInteger(hoveredDetail?.srcIdx) ? hoveredDetail.srcIdx : -1;
  const hoverDst = Number.isInteger(hoveredDetail?.dstIdx) ? hoveredDetail.dstIdx : -1;
  const hasHover = hoverType !== null;

  ctx.save();

  // Subtle column guide labels when box is tall enough
  if (b.h >= 84 && b.w >= 130) {
    ctx.fillStyle = C.inkFaint;
    ctx.font = `600 9px ${FONT_SANS}`;
    ctx.textBaseline = "top";
    ctx.textAlign = "center";
    if (inputs.length > 0) ctx.fillText("IN", inputs[0].x, b.y + 4);
    if (outputs.length > 0) ctx.fillText(node?.is_head ? "SCORES" : "OUT", outputs[0].x, b.y + 4);
  }

  // Draw weight edges
  const pulse = (timeSec * 0.55) % 1;
  for (const e of edges) {
    const isMatch =
      !hasHover ||
      (hoverType === "input" && e.srcIdx === hoverIdx) ||
      (hoverType === "output" && e.dstIdx === hoverIdx) ||
      (hoverType === "edge" && e.srcIdx === hoverSrc && e.dstIdx === hoverDst);

    const normW = clamp(Math.abs(e.weight) / maxAbsW, 0.06, 1);
    const baseColor = e.weight >= 0 ? C.slate : C.vermilion;
    const isGradOnly = flowMode === "gradients";
    const alpha = hasHover
      ? isMatch ? 0.92 : 0.08
      : (0.18 + normW * 0.56);

    ctx.strokeStyle = isGradOnly ? C.vermilion : baseColor;
    ctx.globalAlpha = alpha;
    ctx.lineWidth = isMatch && hasHover ? clamp(1.2 + normW * 2.8, 1.4, 3.8) : clamp(0.6 + normW * 2.1, 0.6, 2.8);
    ctx.beginPath();
    ctx.moveTo(e.x1, e.y1);
    ctx.lineTo(e.x2, e.y2);
    ctx.stroke();

    // Gentle animated signal dot on a sparse subset or hovered edges
    if ((hasHover && isMatch) || (!hasHover && ((e.srcIdx + e.dstIdx) % Math.max(2, Math.floor(shownIn * 0.9)) === 0))) {
      const dirT = isGradOnly ? 1 - pulse : pulse;
      const px = e.x1 + (e.x2 - e.x1) * dirT;
      const py = e.y1 + (e.y2 - e.y1) * dirT;
      ctx.fillStyle = isGradOnly ? C.vermilion : baseColor;
      ctx.globalAlpha = hasHover ? 0.95 : 0.65;
      ctx.beginPath();
      ctx.arc(px, py, hasHover ? 2.6 : 1.9, 0, Math.PI * 2);
      ctx.fill();
    }
  }
  ctx.globalAlpha = 1;

  // Draw input neurons
  for (let i = 0; i < inputs.length; i++) {
    const n = inputs[i];
    const isSel = hoverType === "input" && hoverIdx === i;
    const isDim = hasHover && hoverType === "input" && hoverIdx !== i;
    const fill = n.value >= 0 ? `rgba(47, 93, 138, ${clamp(0.1 + Math.abs(n.value) * 0.25, 0.1, 0.45)})` : C.paperSunken;

    ctx.globalAlpha = isDim ? 0.35 : 1;
    ctx.fillStyle = isSel ? C.ochreSoft : fill;
    ctx.strokeStyle = isSel ? C.ochre : C.ink;
    ctx.lineWidth = isSel ? 2 : 1.1;
    ctx.beginPath();
    ctx.arc(n.x, n.y, n.r, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    if (n.r >= 7.5 && b.w >= 140) {
      ctx.fillStyle = C.inkMuted;
      ctx.font = `500 8.5px ${FONT_MONO}`;
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText(n.label, n.x - n.r - 4, n.y);
    }
  }

  // Draw output neurons
  for (let j = 0; j < outputs.length; j++) {
    const n = outputs[j];
    const isSel = hoverType === "output" && hoverIdx === j;
    const isDim = hasHover && hoverType === "output" && hoverIdx !== j;
    const fill = n.value >= 0 ? `rgba(61, 107, 82, ${clamp(0.12 + Math.abs(n.value) * 0.28, 0.12, 0.5)})` : C.vermilionSoft;

    ctx.globalAlpha = isDim ? 0.35 : 1;
    ctx.fillStyle = isSel ? C.ochreSoft : fill;
    ctx.strokeStyle = isSel ? C.ochre : (node?.is_head ? C.sage : C.ink);
    ctx.lineWidth = isSel ? 2 : 1.2;
    ctx.beginPath();
    ctx.arc(n.x, n.y, n.r, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    if (n.r >= 7.5 && b.w >= 140) {
      ctx.fillStyle = C.ink;
      ctx.font = `600 8.5px ${FONT_MONO}`;
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText(n.label, n.x + n.r + 4, n.y);
    }
  }
  ctx.globalAlpha = 1;

  // "+N more neurons" caption when sliced
  const moreIn = Math.max(0, totalIn - shownIn);
  const moreOut = Math.max(0, totalOut - shownOut);
  if ((moreIn > 0 || moreOut > 0) && b.h >= 60) {
    ctx.fillStyle = C.inkFaint;
    ctx.font = `500 9.5px ${FONT_MONO}`;
    ctx.textBaseline = "bottom";
    if (moreIn > 0) {
      ctx.textAlign = "left";
      ctx.fillText(`+${moreIn} more`, b.x + 8, b.y + b.h - 4);
    }
    if (moreOut > 0) {
      ctx.textAlign = "right";
      ctx.fillText(`+${moreOut} more neurons`, b.x + b.w - 8, b.y + b.h - 4);
    }
  }

  // Hover formula banner
  if (hasHover && b.w >= 160 && b.h >= 80) {
    let banner = "";
    if (hoverType === "edge") {
      const e = edges.find((ed) => ed.srcIdx === hoverSrc && ed.dstIdx === hoverDst);
      if (e) {
        const iv = inputs[e.srcIdx]?.value ?? 0;
        const prod = iv * e.weight;
        banner = `${e.srcLabel} (${fmtNum(iv)}) × ${fmtSigned(e.weight)} = ${fmtSigned(prod)}`;
      }
    } else if (hoverType === "output" && outputs[hoverIdx]) {
      const outN = outputs[hoverIdx];
      banner = showMath
        ? `${outN.label} = Σ(input × weight) + ${fmtSigned(outN.bias)}`
        : `${outN.label}: adds up weighted inputs + bias (${fmtSigned(outN.bias)})`;
    } else if (hoverType === "input" && inputs[hoverIdx]) {
      const inN = inputs[hoverIdx];
      banner = `${inN.label} = ${fmtNum(inN.value)} → feeds ${shownOut} neurons`;
    }
    if (banner) {
      const bw = Math.min(b.w - 16, Math.max(120, banner.length * 6.1 + 16));
      const bx = b.x + (b.w - bw) * 0.5;
      const by = b.y + 4;
      ctx.fillStyle = C.paperCell;
      ctx.strokeStyle = C.ochre;
      ctx.lineWidth = 1;
      ctx.fillRect(bx, by, bw, 18);
      ctx.strokeRect(bx + 0.5, by + 0.5, bw - 1, 17);
      ctx.fillStyle = C.ink;
      ctx.font = `600 9.5px ${FONT_MONO}`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(banner, bx + bw * 0.5, by + 9.5);
    }
  }

  ctx.restore();
  return layout;
}

// ===========================================================================
// 2. Convolution Sliding Window Animation
// ===========================================================================

function buildConvModel(node, nodeState, box, { timeSec = 0, showMath = false, probeLayer = null } = {}) {
  const b = getBox(box);
  const pKernel = probeLayer && Array.isArray(probeLayer.kernel_tiles) ? probeLayer.kernel_tiles[0] : null;
  const k = Array.isArray(pKernel) && pKernel.length >= 2 && pKernel.length <= 5 ? pKernel.length : 3;
  const inSize = Math.max(k + 2, 5);
  const outSize = inSize - k + 1;

  const pIn2D = probeLayer ? crop2D(getPreview2D(probeLayer.in_preview, 0), inSize, inSize) : null;
  const inputGrid = pIn2D && pIn2D.length === inSize && pIn2D[0].length === inSize
    ? pIn2D
    : [
      [0.0, 0.2, 0.9, 0.8, 0.1],
      [0.1, 0.8, 0.9, 0.2, 0.0],
      [0.7, 0.9, 0.3, 0.1, 0.4],
      [0.8, 0.2, 0.1, 0.7, 0.9],
      [0.1, 0.0, 0.5, 0.9, 0.3],
    ].slice(0, inSize).map((r) => r.slice(0, inSize));

  let kernel;
  if (pKernel && pKernel.length === k && pKernel[0]?.length === k) {
    kernel = pKernel.map((row) => row.map((v) => Number.isFinite(Number(v)) ? Number(v) : 0));
  } else {
    const wBlob = findBlob(nodeState, ["weight", "weight_sample", "w"]);
    kernel = [
      [1, 0, -1],
      [1, 0, -1],
      [1, 0, -1],
    ];
    if (wBlob?.data && wBlob.data.length >= k * k) {
      let maxA = 0.01;
      for (let i = 0; i < k * k; i++) maxA = Math.max(maxA, Math.abs(wBlob.data[i]));
      kernel = [];
      for (let r = 0; r < k; r++) {
        const row = [];
        for (let c = 0; c < k; c++) {
          row.push(Number((wBlob.data[r * k + c] / maxA).toFixed(2)));
        }
        kernel.push(row);
      }
    }
  }

  const pBias = probeLayer && Array.isArray(probeLayer.bias_slice) && probeLayer.bias_slice.length > 0
    ? Number(probeLayer.bias_slice[0])
    : 0;
  const bias = Number.isFinite(pBias) ? pBias : 0;

  let maxAbsK = 0.01;
  for (let r = 0; r < k; r++) for (let c = 0; c < k; c++) maxAbsK = Math.max(maxAbsK, Math.abs(kernel[r][c]));

  let maxAbsIn = 0.01;
  for (let r = 0; r < inSize; r++) for (let c = 0; c < inSize; c++) maxAbsIn = Math.max(maxAbsIn, Math.abs(inputGrid[r][c]));

  const outGrid = [];
  let maxOut = 0.01;
  for (let r = 0; r < outSize; r++) {
    const row = [];
    for (let c = 0; c < outSize; c++) {
      let sum = bias;
      for (let kr = 0; kr < k; kr++) {
        for (let kc = 0; kc < k; kc++) {
          sum += inputGrid[r + kr][c + kc] * kernel[kr][kc];
        }
      }
      row.push(sum);
      maxOut = Math.max(maxOut, Math.abs(sum));
    }
    outGrid.push(row);
  }

  const totalSteps = outSize * outSize;
  const stepIdx = Math.floor(timeSec * 1.15) % totalSteps;
  const outR = Math.floor(stepIdx / outSize);
  const outC = stepIdx % outSize;

  const contentTop = b.y + 30;
  const contentBot = b.y + b.h - (showMath ? 34 : 24);
  const availH = Math.max(40, contentBot - contentTop);
  const availW = Math.max(120, b.w - 28);

  const cellSize = clamp(Math.min(availH / (inSize + 0.5), availW / (inSize + k + outSize + 4.2)), 10, 42);
  const inW = cellSize * inSize;
  const kCell = cellSize * 1.08;
  const kW = kCell * k;
  const outCell = cellSize * 1.18;
  const outW = outCell * outSize;
  const gap = clamp((availW - inW - kW - outW) / 2, 16, 56);
  const startX = b.x + (b.w - (inW + kW + outW + gap * 2)) * 0.5;
  const centerY = contentTop + availH * 0.5;

  return {
    b, k, inSize, outSize, inputGrid, kernel, bias, outGrid,
    maxAbsK, maxAbsIn, maxOut, stepIdx, outR, outC,
    cellSize, kCell, outCell, inW, kW, outW, gap, centerY,
    inX: startX, inY: centerY - inW * 0.5,
    kX: startX + inW + gap, kY: centerY - kW * 0.5,
    outX: startX + inW + gap + kW + gap, outY: centerY - outW * 0.5,
    isReal: Boolean(pIn2D || pKernel),
  };
}

export function drawConvAnimation(ctx, node, nodeState, box, opts = {}) {
  const m = buildConvModel(node, nodeState, box, opts);
  const { b, k, inSize, outSize, inputGrid, kernel, bias, outGrid, maxAbsK, maxAbsIn, maxOut, stepIdx, outR, outC, cellSize, kCell, outCell, inW, kW, outW, gap, centerY, inX, inY, kX, kY, outX, outY, isReal } = m;
  drawHairlineFrame(ctx, b, isReal ? "CONV · REAL SLICE" : "SLIDING PATTERN DETECTOR", `k=${k}×${k}`);

  ctx.save();

  ctx.fillStyle = C.inkMuted;
  ctx.font = `600 10px ${FONT_SANS}`;
  ctx.textAlign = "center";
  ctx.textBaseline = "bottom";
  ctx.fillText(`Input (${inSize}×${inSize})`, inX + inW * 0.5, inY - 6);

  for (let r = 0; r < inSize; r++) {
    for (let c = 0; c < inSize; c++) {
      const v = inputGrid[r][c];
      const norm = clamp(Math.abs(v) / maxAbsIn, 0, 1);
      ctx.fillStyle = v >= 0 ? `rgba(47, 93, 138, ${(0.05 + norm * 0.55).toFixed(3)})` : `rgba(201, 74, 46, ${(0.06 + norm * 0.55).toFixed(3)})`;
      ctx.fillRect(inX + c * cellSize, inY + r * cellSize, cellSize, cellSize);
      ctx.strokeStyle = C.rule;
      ctx.lineWidth = 0.8;
      ctx.strokeRect(inX + c * cellSize + 0.5, inY + r * cellSize + 0.5, cellSize - 1, cellSize - 1);
      if (cellSize >= 20) {
        ctx.fillStyle = norm > 0.65 ? C.paperCell : C.ink;
        ctx.font = `600 ${clamp(cellSize * 0.30, 8, 12)}px ${FONT_MONO}`;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(fmtNum(v, 1), inX + (c + 0.5) * cellSize, inY + (r + 0.5) * cellSize);
      }
    }
  }

  ctx.strokeStyle = C.ochre;
  ctx.lineWidth = 2.5;
  ctx.strokeRect(inX + outC * cellSize, inY + outR * cellSize, k * cellSize, k * cellSize);

  ctx.fillStyle = C.inkMuted;
  ctx.font = `700 ${clamp(cellSize * 0.85, 13, 22)}px ${FONT_MONO}`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText("×", inX + inW + gap * 0.5, centerY);

  ctx.fillStyle = C.inkMuted;
  ctx.font = `600 10px ${FONT_SANS}`;
  ctx.textAlign = "center";
  ctx.textBaseline = "bottom";
  ctx.fillText(`Kernel (${k}×${k})`, kX + kW * 0.5, kY - 6);

  for (let r = 0; r < k; r++) {
    for (let c = 0; c < k; c++) {
      const kv = kernel[r][c];
      ctx.fillStyle = valueToCellColor(kv, maxAbsK);
      ctx.fillRect(kX + c * kCell, kY + r * kCell, kCell, kCell);
      ctx.strokeStyle = C.ruleStrong;
      ctx.lineWidth = 0.9;
      ctx.strokeRect(kX + c * kCell + 0.5, kY + r * kCell + 0.5, kCell - 1, kCell - 1);
      if (kCell >= 19) {
        ctx.fillStyle = Math.abs(kv) / maxAbsK > 0.58 ? C.paperCell : C.ink;
        ctx.font = `600 ${clamp(kCell * 0.30, 8, 12)}px ${FONT_MONO}`;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(fmtSigned(kv, 2), kX + (c + 0.5) * kCell, kY + (r + 0.5) * kCell);
      }
    }
  }

  ctx.fillStyle = C.ochre;
  ctx.font = `700 9.5px ${FONT_MONO}`;
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  ctx.fillText(`+ bias ${fmtSigned(bias, 2)}`, kX + kW * 0.5, kY + kW + 5);

  drawArrow(ctx, kX + kW + 6, centerY, outX - 6, centerY, C.sage, 1.8, 7);

  ctx.fillStyle = C.inkMuted;
  ctx.font = `600 10px ${FONT_SANS}`;
  ctx.textAlign = "center";
  ctx.textBaseline = "bottom";
  ctx.fillText(`Output (${outSize}×${outSize})`, outX + outW * 0.5, outY - 6);

  for (let r = 0; r < outSize; r++) {
    for (let c = 0; c < outSize; c++) {
      const linear = r * outSize + c;
      const done = linear <= stepIdx;
      const isCur = r === outR && c === outC;
      const val = outGrid[r][c];
      const norm = clamp(Math.abs(val) / maxOut, 0, 1);
      ctx.fillStyle = isCur
        ? `rgba(61, 107, 82, ${(0.22 + norm * 0.55).toFixed(3)})`
        : done ? valueToCellColor(val, maxOut) : C.paper;
      ctx.fillRect(outX + c * outCell, outY + r * outCell, outCell, outCell);
      ctx.strokeStyle = isCur ? C.sage : C.rule;
      ctx.lineWidth = isCur ? 2.4 : 0.8;
      ctx.strokeRect(outX + c * outCell + 0.5, outY + r * outCell + 0.5, outCell - 1, outCell - 1);

      if (done && outCell >= 20) {
        ctx.fillStyle = (!isCur && norm > 0.58) || (isCur && norm > 0.65) ? C.paperCell : C.ink;
        ctx.font = `${isCur ? "700" : "600"} ${clamp(outCell * 0.30, 8, 12)}px ${FONT_MONO}`;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(fmtNum(val, 2), outX + (c + 0.5) * outCell, outY + (r + 0.5) * outCell);
      }
    }
  }

  const curVal = outGrid[outR][outC];
  ctx.fillStyle = C.ink;
  ctx.font = `600 10.5px ${FONT_MONO}`;
  ctx.textAlign = "center";
  ctx.textBaseline = "bottom";
  ctx.fillText(
    opts.showMath
      ? `sum(patch[${outR},${outC}] × kernel) + bias(${fmtSigned(bias, 2)}) = ${fmtNum(curVal, 2)}`
      : `Window (${outR + 1},${outC + 1}) × kernel + bias → ${fmtNum(curVal, 2)} (hover any output cell)`,
    b.x + b.w * 0.5,
    b.y + b.h - 7
  );
  ctx.restore();
}

// ===========================================================================
// 3. Pooling Animation (MaxPool / AvgPool)
// ===========================================================================

function buildPoolModel(node, nodeState, box, { timeSec = 0, probeLayer = null } = {}) {
  const b = getBox(box);
  const op = String(node?.op_kind || node?.name || probeLayer?.module_type || "").toLowerCase();
  const isAvg = op.includes("avg");

  const pIn = probeLayer ? crop2D(getPreview2D(probeLayer.in_preview, 0), 4, 4) : null;
  const grid = pIn && pIn.length === 4 && pIn[0].length === 4
    ? pIn
    : [
      [1.2, 4.8, 0.5, 2.1],
      [3.0, 2.4, 3.7, 1.0],
      [0.9, 1.6, 5.2, 2.8],
      [2.7, 0.4, 1.9, 4.1],
    ];

  const outGrid = [[0, 0], [0, 0]];
  const winners = [[0, 0], [0, 0]];
  for (let pr = 0; pr < 2; pr++) {
    for (let pc = 0; pc < 2; pc++) {
      let mx = -Infinity;
      let mxPos = [pr * 2, pc * 2];
      let sum = 0;
      for (let dr = 0; dr < 2; dr++) {
        for (let dc = 0; dc < 2; dc++) {
          const r = pr * 2 + dr;
          const c = pc * 2 + dc;
          const v = grid[r][c];
          sum += v;
          if (v > mx) { mx = v; mxPos = [r, c]; }
        }
      }
      outGrid[pr][pc] = isAvg ? sum / 4 : mx;
      winners[pr][pc] = mxPos;
    }
  }

  const stepIdx = Math.floor(timeSec * 0.9) % 4;
  const pr = Math.floor(stepIdx / 2);
  const pc = stepIdx % 2;

  const contentTop = b.y + 30;
  const contentBot = b.y + b.h - 28;
  const availH = Math.max(40, contentBot - contentTop);
  const availW = Math.max(120, b.w - 36);

  const cell = clamp(Math.min(availH / 4.2, availW / 8.5), 10, 44);
  const inW = cell * 4;
  const outCell = cell * 1.45;
  const outW = outCell * 2;
  const gap = clamp(availW - inW - outW, 24, 96);
  const startX = b.x + (b.w - (inW + gap + outW)) * 0.5;
  const centerY = contentTop + availH * 0.5;

  return {
    b, isAvg, grid, outGrid, winners, stepIdx, pr, pc,
    cell, outCell, inW, outW, gap,
    inX: startX, inY: centerY - inW * 0.5,
    outX: startX + inW + gap, outY: centerY - outW * 0.5,
    isReal: Boolean(pIn),
  };
}

export function drawPoolAnimation(ctx, node, nodeState, box, opts = {}) {
  const m = buildPoolModel(node, nodeState, box, opts);
  const { b, isAvg, grid, outGrid, winners, stepIdx, pr, pc, cell, outCell, inW, outW, inX, inY, outX, outY, isReal } = m;
  drawHairlineFrame(ctx, b, isAvg ? (isReal ? "AVG POOL · REAL SLICE" : "AVERAGE POOLING (2×2)") : (isReal ? "MAX POOL · REAL SLICE" : "MAX POOLING (2×2)"), "shrinks by 2×");

  const winMaxPos = winners[pr][pc];
  const winOut = outGrid[pr][pc];

  ctx.save();
  ctx.fillStyle = C.inkMuted;
  ctx.font = `600 10px ${FONT_SANS}`;
  ctx.textAlign = "center";
  ctx.textBaseline = "bottom";
  ctx.fillText("4×4 Input", inX + inW * 0.5, inY - 6);
  ctx.fillText("2×2 Summary", outX + outW * 0.5, outY - 6);

  for (let r = 0; r < 4; r++) {
    for (let c = 0; c < 4; c++) {
      const inWin = r >= pr * 2 && r < pr * 2 + 2 && c >= pc * 2 && c < pc * 2 + 2;
      const isWinner = !isAvg && r === winMaxPos[0] && c === winMaxPos[1];
      ctx.fillStyle = isWinner ? C.sageSoft : inWin ? C.ochreSoft : C.paper;
      ctx.fillRect(inX + c * cell, inY + r * cell, cell, cell);
      ctx.strokeStyle = isWinner ? C.sage : C.rule;
      ctx.lineWidth = isWinner ? 2 : 0.8;
      ctx.strokeRect(inX + c * cell + 0.5, inY + r * cell + 0.5, cell - 1, cell - 1);

      if (cell >= 20) {
        ctx.fillStyle = isWinner ? C.sage : C.ink;
        ctx.font = `${isWinner ? "700" : "500"} ${clamp(cell * 0.34, 9, 13)}px ${FONT_MONO}`;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(fmtNum(grid[r][c], 1), inX + (c + 0.5) * cell, inY + (r + 0.5) * cell);
      }
    }
  }

  ctx.strokeStyle = C.ochre;
  ctx.lineWidth = 2.5;
  ctx.strokeRect(inX + pc * 2 * cell, inY + pr * 2 * cell, cell * 2, cell * 2);

  drawArrow(
    ctx,
    inX + pc * 2 * cell + cell * 2 + 5,
    inY + pr * 2 * cell + cell,
    outX + pc * outCell - 5,
    outY + pr * outCell + outCell * 0.5,
    isAvg ? C.slate : C.sage,
    1.8,
    7
  );

  for (let r = 0; r < 2; r++) {
    for (let c = 0; c < 2; c++) {
      const idx = r * 2 + c;
      const done = idx <= stepIdx;
      const isCur = r === pr && c === pc;
      const val = outGrid[r][c];
      ctx.fillStyle = done ? (isCur ? C.sageSoft : C.slateSoft) : C.paper;
      ctx.fillRect(outX + c * outCell, outY + r * outCell, outCell, outCell);
      ctx.strokeStyle = isCur ? C.sage : C.ruleStrong;
      ctx.lineWidth = isCur ? 2.2 : 1;
      ctx.strokeRect(outX + c * outCell + 0.5, outY + r * outCell + 0.5, outCell - 1, outCell - 1);

      if (done && outCell >= 22) {
        ctx.fillStyle = isCur ? C.sage : C.ink;
        ctx.font = `700 ${clamp(outCell * 0.32, 10, 15)}px ${FONT_MONO}`;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(fmtNum(val, 2), outX + (c + 0.5) * outCell, outY + (r + 0.5) * outCell);
      }
    }
  }

  ctx.fillStyle = C.ink;
  ctx.font = `600 10.5px ${FONT_MONO}`;
  ctx.textAlign = "center";
  ctx.textBaseline = "bottom";
  ctx.fillText(
    isAvg
      ? (opts.showMath ? `mean(2×2) = ${fmtNum(winOut, 2)}` : `Averages the 4 numbers → keeps ${fmtNum(winOut, 2)}`)
      : (opts.showMath ? `max(2×2) = ${fmtNum(winOut, 2)}` : `Picks biggest value → ${fmtNum(winOut, 2)} wins!`),
    b.x + b.w * 0.5,
    b.y + b.h - 7
  );
  ctx.restore();
}

// ===========================================================================
// 4. Activation Bars Animation (ReLU / LeakyReLU / GELU / Sigmoid / Tanh)
// ===========================================================================

function applyActivation(x, kind) {
  if (kind.includes("leaky")) return x >= 0 ? x : x * 0.15;
  if (kind.includes("gelu")) return 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x * x * x)));
  if (kind.includes("sigmoid")) return 1 / (1 + Math.exp(-x * 2.2));
  if (kind.includes("tanh")) return Math.tanh(x * 1.4);
  return Math.max(0, x);
}

function buildActivationModel(node, nodeState, box, { timeSec = 0, probeLayer = null } = {}) {
  const b = getBox(box);
  const raw = String(node?.op_kind || probeLayer?.module_type || node?.name || "relu").toLowerCase();
  const label = raw.includes("leaky")
    ? "LeakyReLU"
    : raw.includes("gelu")
      ? "GELU"
      : raw.includes("sigmoid")
        ? "Sigmoid"
        : raw.includes("tanh")
          ? "Tanh"
          : "ReLU";

  const pIn = probeLayer ? getPreview1D(probeLayer.in_preview) : null;
  const pOut = probeLayer ? getPreview1D(probeLayer.out_preview) : null;
  const inputs = pIn && pIn.length >= 4
    ? pIn.slice(0, 6)
    : [-1.4, -0.7, -0.25, 0.35, 0.85, 1.35];
  const outputs = inputs.map((x, i) => (pOut && i < pOut.length ? pOut[i] : applyActivation(x, raw)));

  const padX = clamp(b.w * 0.10, 16, 42);
  const topY = b.y + 34;
  const botY = b.y + b.h - 32;
  const midY = (topY + botY) * 0.52;
  const maxBarH = (botY - topY) * 0.44;
  const chartW = Math.max(60, b.w - padX * 2);
  const slotW = chartW / inputs.length;
  const barW = clamp(slotW * 0.58, 10, 42);

  let maxAbs = 0.5;
  for (let i = 0; i < inputs.length; i++) {
    maxAbs = Math.max(maxAbs, Math.abs(inputs[i]), Math.abs(outputs[i]));
  }
  const zeroCount = outputs.filter((v) => Math.abs(v) < 1e-5).length;

  return { b, raw, label, inputs, outputs, padX, topY, botY, midY, maxBarH, slotW, barW, maxAbs, zeroCount, isReal: Boolean(pIn) };
}

export function drawActivationAnimation(ctx, node, nodeState, box, opts = {}) {
  const m = buildActivationModel(node, nodeState, box, opts);
  const { b, label, inputs, outputs, padX, midY, maxBarH, slotW, barW, maxAbs, zeroCount, isReal } = m;
  drawHairlineFrame(ctx, b, isReal ? `${label.toUpperCase()} · REAL SLICE` : `ACTIVATION · ${label.toUpperCase()}`, label === "ReLU" ? `${zeroCount} turned to 0` : "before → after");

  const phase = (Math.sin((opts.timeSec || 0) * 1.4 - Math.PI * 0.5) + 1) * 0.5;
  const morph = clamp(phase * 1.35 - 0.15, 0, 1);

  ctx.save();
  ctx.strokeStyle = C.ruleStrong;
  ctx.lineWidth = 1.2;
  ctx.beginPath();
  ctx.moveTo(b.x + padX - 8, midY);
  ctx.lineTo(b.x + b.w - padX + 8, midY);
  ctx.stroke();

  ctx.fillStyle = C.inkFaint;
  ctx.font = `600 9.5px ${FONT_MONO}`;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  ctx.fillText("0", b.x + padX - 12, midY);

  for (let i = 0; i < inputs.length; i++) {
    const xVal = inputs[i];
    const yVal = outputs[i];
    const curVal = xVal + (yVal - xVal) * morph;
    const cx = b.x + padX + (i + 0.5) * slotW;

    const origH = (xVal / maxAbs) * maxBarH;
    ctx.strokeStyle = C.ruleStrong;
    ctx.setLineDash([2, 2]);
    ctx.lineWidth = 1;
    ctx.strokeRect(cx - barW * 0.5, origH >= 0 ? midY - origH : midY, barW, Math.max(1, Math.abs(origH)));
    ctx.setLineDash([]);

    const curH = (curVal / maxAbs) * maxBarH;
    const squashed = label === "ReLU" && xVal < 0 && morph > 0.7;
    ctx.fillStyle = squashed ? C.vermilion : curVal >= 0 ? C.sage : C.vermilion;
    ctx.globalAlpha = squashed ? 0.30 : 0.84;
    if (Math.abs(curH) >= 1.5) {
      ctx.fillRect(cx - barW * 0.5, curH >= 0 ? midY - curH : midY, barW, Math.abs(curH));
    } else {
      ctx.fillRect(cx - barW * 0.5, midY - 2, barW, 4);
    }
    ctx.globalAlpha = 1;

    ctx.fillStyle = squashed ? C.vermilion : C.inkMuted;
    ctx.font = `600 9.5px ${FONT_MONO}`;
    ctx.textAlign = "center";
    ctx.textBaseline = curVal >= 0 ? "bottom" : "top";
    ctx.fillText(fmtNum(curVal, 2), cx, curVal >= 0 ? midY - Math.max(4, curH) - 3 : midY + Math.max(4, -curH) + 3);
  }

  ctx.fillStyle = C.ink;
  ctx.font = `600 10.5px ${FONT_SANS}`;
  ctx.textAlign = "center";
  ctx.textBaseline = "bottom";
  ctx.fillText(
    label === "ReLU"
      ? (opts.showMath ? `ReLU(x) = max(0, x)  ·  ${zeroCount}/${inputs.length} → 0` : `${zeroCount} of ${inputs.length} values turned to 0 (negatives switched off)`)
      : `${label} reshapes each number before the next layer`,
    b.x + b.w * 0.5,
    b.y + b.h - 7
  );
  ctx.restore();
}

// ===========================================================================
// 4b. Color-Coded Formula Hit-Testing (Conv / Pool / Activation / Linear)
// ===========================================================================

const FORMULA_LEGEND = [
  { label: "input", color: C.ink },
  { label: "weight (+/−)", color: C.slate },
  { label: "bias", color: C.ochre },
  { label: "output", color: C.sage },
];

export function hitTestOpCell(node, nodeState, box, lx, ly, opts = {}) {
  const { probeLayer = null, timeSec = 0, maxNeurons = 12 } = opts;
  const op = String(node?.op_kind || probeLayer?.op_kind || "").toLowerCase();

  if (node?.is_conv || op.includes("conv")) {
    const m = buildConvModel(node, nodeState, box, { timeSec, probeLayer });
    if (lx >= m.outX && lx <= m.outX + m.outW && ly >= m.outY && ly <= m.outY + m.outW) {
      const c = clamp(Math.floor((lx - m.outX) / m.outCell), 0, m.outSize - 1);
      const r = clamp(Math.floor((ly - m.outY) / m.outCell), 0, m.outSize - 1);
      const outVal = m.outGrid[r][c];
      const parts = [];
      const terms = [];
      for (let kr = 0; kr < m.k; kr++) {
        for (let kc = 0; kc < m.k; kc++) {
          const iv = m.inputGrid[r + kr][c + kc];
          const kv = m.kernel[kr][kc];
          if (Math.abs(iv) < 1e-4 || Math.abs(kv) < 1e-4) continue;
          if (parts.length > 0) parts.push({ text: " + ", role: "op" });
          parts.push({ text: fmtNum(iv, 2), role: "input" });
          parts.push({ text: "×", role: "op" });
          parts.push({ text: fmtSignedInline(kv, 2), role: kv >= 0 ? "weight" : "weight_neg" });
          terms.push(`${fmtNum(iv, 2)}×${fmtSignedInline(kv, 2)}`);
          if (terms.length >= 3) break;
        }
        if (terms.length >= 3) break;
      }
      if (parts.length === 0) {
        parts.push({ text: "0.00", role: "input" });
        terms.push("0.00");
      }
      if (terms.length >= 3 && m.k * m.k > 3) {
        parts.push({ text: " + …", role: "op" });
        terms.push("…");
      }
      parts.push({ text: " + ", role: "op" });
      parts.push({ text: fmtSignedInline(m.bias, 2), role: "bias" });
      parts.push({ text: " = ", role: "op" });
      parts.push({ text: fmtNum(outVal, 2), role: "output" });
      return {
        title: `Conv Output [${r},${c}]`,
        category: "Formula",
        formula: `${terms.join(" + ")} + ${fmtSignedInline(m.bias, 2)} = ${fmtNum(outVal, 2)}`,
        parts,
        legend: FORMULA_LEGEND,
        note: "Multiplies each pixel in the patch by its matching filter weight, adds the bias, and sums them into one output pixel.",
      };
    }
    return null;
  }

  if (node?.is_pool || op.includes("pool")) {
    const m = buildPoolModel(node, nodeState, box, { timeSec, probeLayer });
    if (lx >= m.outX && lx <= m.outX + m.outW && ly >= m.outY && ly <= m.outY + m.outW) {
      const c = clamp(Math.floor((lx - m.outX) / m.outCell), 0, 1);
      const r = clamp(Math.floor((ly - m.outY) / m.outCell), 0, 1);
      const vals = [
        m.grid[r * 2][c * 2],
        m.grid[r * 2][c * 2 + 1],
        m.grid[r * 2 + 1][c * 2],
        m.grid[r * 2 + 1][c * 2 + 1],
      ];
      const outVal = m.outGrid[r][c];
      const fn = m.isAvg ? "mean" : "max";
      const parts = [{ text: `${fn}(`, role: "op" }];
      vals.forEach((v, idx) => {
        if (idx > 0) parts.push({ text: ", ", role: "op" });
        parts.push({ text: fmtNum(v, 2), role: "input" });
      });
      parts.push({ text: ") = ", role: "op" });
      parts.push({ text: fmtNum(outVal, 2), role: "output" });
      return {
        title: `${m.isAvg ? "AvgPool" : "MaxPool"} Cell [${r},${c}]`,
        category: "Formula",
        formula: `${fn}(${vals.map((v) => fmtNum(v, 2)).join(", ")}) = ${fmtNum(outVal, 2)}`,
        parts,
        legend: [
          { label: "input patch", color: C.ink },
          { label: "output", color: C.sage },
        ],
        note: m.isAvg
          ? "Averages the 4 numbers inside the 2×2 window into one summary number."
          : "Keeps only the largest number inside the 2×2 window so strong patterns survive shrinking.",
      };
    }
    return null;
  }

  if (node?.is_activation || ["relu", "leaky", "gelu", "sigmoid", "tanh"].some((k) => op.includes(k))) {
    const m = buildActivationModel(node, nodeState, box, { timeSec, probeLayer });
    for (let i = 0; i < m.inputs.length; i++) {
      const cx = m.b.x + m.padX + (i + 0.5) * m.slotW;
      if (lx >= cx - m.barW * 0.6 && lx <= cx + m.barW * 0.6 && ly >= m.topY && ly <= m.botY) {
        const iv = m.inputs[i];
        const ov = m.outputs[i];
        return {
          title: `${m.label} Cell #${i}`,
          category: "Formula",
          formula: `${m.label}(${fmtNum(iv, 2)}) = ${fmtNum(ov, 2)}`,
          parts: [
            { text: `${m.label}(`, role: "op" },
            { text: fmtNum(iv, 2), role: "input" },
            { text: ") = ", role: "op" },
            { text: fmtNum(ov, 2), role: "output" },
          ],
          legend: [
            { label: "before", color: C.ink },
            { label: "after", color: C.sage },
          ],
          note: m.label === "ReLU" && iv < 0
            ? "Negative value was switched off (turned to 0.00)."
            : "Positive values pass straight through to the next layer.",
        };
      }
    }
    return null;
  }

  if (node?.is_linear || node?.is_head || op.includes("linear") || op.includes("head")) {
    const layout = buildNeuronLayout(node, nodeState, box, maxNeurons, probeLayer);
    for (const outN of layout.outputs) {
      if (Math.hypot(lx - outN.x, ly - outN.y) <= outN.r + 4) {
        const inSample = layout.inputs[0]?.value ?? 0;
        const wSample = layout.edges.find((e) => e.dstLabel === outN.label)?.weight ?? 0;
        return {
          title: `Neuron ${outN.label}`,
          category: "Formula",
          formula: `Σ(${fmtNum(inSample, 2)}×${fmtSignedInline(wSample, 2)} + …) + ${fmtSignedInline(outN.bias, 2)} = ${fmtNum(outN.value, 2)}`,
          parts: [
            { text: "Σ(", role: "op" },
            { text: fmtNum(inSample, 2), role: "input" },
            { text: "×", role: "op" },
            { text: fmtSignedInline(wSample, 2), role: wSample >= 0 ? "weight" : "weight_neg" },
            { text: " + …) + ", role: "op" },
            { text: fmtSignedInline(outN.bias, 2), role: "bias" },
            { text: " = ", role: "op" },
            { text: fmtNum(outN.value, 2), role: "output" },
          ],
          legend: FORMULA_LEGEND,
          note: "Adds up every incoming value multiplied by its weight, plus this neuron's bias.",
        };
      }
    }
    for (const e of layout.edges) {
      if (distToSeg(lx, ly, e.x1, e.y1, e.x2, e.y2) <= 5.5) {
        const iv = layout.inputs[e.srcIdx]?.value ?? 0;
        const outN = layout.outputs[e.dstIdx];
        const prod = iv * e.weight;
        return {
          title: "Weight Connection",
          category: "Formula",
          formula: `${fmtNum(iv, 2)} × ${fmtSignedInline(e.weight, 2)} = ${fmtSignedInline(prod, 2)}`,
          parts: [
            { text: fmtNum(iv, 2), role: "input" },
            { text: " × ", role: "op" },
            { text: fmtSignedInline(e.weight, 2), role: e.weight >= 0 ? "weight" : "weight_neg" },
            { text: " = ", role: "op" },
            { text: fmtSignedInline(prod, 2), role: "output" },
          ],
          legend: [
            { label: "input", color: C.ink },
            { label: e.weight >= 0 ? "weight (+)" : "weight (−)", color: e.weight >= 0 ? C.slate : C.vermilion },
            { label: "contribution", color: C.sage },
          ],
          note: `How much ${e.srcLabel} pushes ${outN?.label ?? e.dstLabel} ${e.weight >= 0 ? "up" : "down"}.`,
        };
      }
    }
  }

  return null;
}

// ===========================================================================
// 5. Normalization Animation (Before / After centering around 0)
// ===========================================================================

export function drawNormAnimation(ctx, node, nodeState, box, { timeSec = 0, showMath = false } = {}) {
  const b = getBox(box);
  drawHairlineFrame(ctx, b, "NORMALIZATION", "re-centers around 0");

  const rawDots = [0.55, 0.72, 0.88, 0.42, 0.94, 0.66, 0.78, 0.50]; // skewed high
  const normDots = [-0.45, 0.15, 0.55, -0.75, 0.78, -0.10, 0.35, -0.58];
  const rawY = [-14, 8, -4, 15, 4, -10, 12, -2];

  const t = clamp((Math.sin(timeSec * 1.25 - Math.PI * 0.5) + 1) * 0.62 - 0.1, 0, 1);

  const padX = clamp(b.w * 0.12, 22, 48);
  const trackW = Math.max(60, b.w - padX * 2);
  const leftX = b.x + padX;
  const centerX = leftX + trackW * 0.5;
  const centerY = b.y + b.h * 0.52;

  ctx.save();
  // Number line
  ctx.strokeStyle = C.ruleStrong;
  ctx.lineWidth = 1.2;
  ctx.beginPath();
  ctx.moveTo(leftX, centerY);
  ctx.lineTo(leftX + trackW, centerY);
  ctx.stroke();

  // Target zero vertical guide
  ctx.strokeStyle = C.sage;
  ctx.setLineDash([3, 3]);
  ctx.beginPath();
  ctx.moveTo(centerX, centerY - 34);
  ctx.lineTo(centerX, centerY + 34);
  ctx.stroke();
  ctx.setLineDash([]);

  ctx.fillStyle = C.sage;
  ctx.font = `600 9.5px ${FONT_MONO}`;
  ctx.textAlign = "center";
  ctx.textBaseline = "bottom";
  ctx.fillText("mean = 0", centerX, centerY - 36);

  // Move dots smoothly from skewed cluster to balanced around 0
  for (let i = 0; i < rawDots.length; i++) {
    const startX = leftX + rawDots[i] * trackW;
    const endX = centerX + normDots[i] * (trackW * 0.38);
    const px = startX + (endX - startX) * t;
    const py = centerY + rawY[i] * (1 - t * 0.35);

    ctx.fillStyle = t > 0.5 ? C.slate : C.ochre;
    ctx.beginPath();
    ctx.arc(px, py, 6.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = C.paperCell;
    ctx.lineWidth = 1.2;
    ctx.stroke();
  }

  ctx.fillStyle = C.ink;
  ctx.font = `600 10.5px ${FONT_SANS}`;
  ctx.textAlign = "center";
  ctx.textBaseline = "bottom";
  ctx.fillText(
    showMath ? "x̂ = (x − μ) / √(σ² + ε)" : (t > 0.5 ? "Balanced around 0 so training stays steady" : "Values drifted off-center… re-balancing"),
    b.x + b.w * 0.5,
    b.y + b.h - 7
  );
  ctx.restore();
}

// ===========================================================================
// 6. Dropout Animation (random dashed cells temporarily off)
// ===========================================================================

export function drawDropoutAnimation(ctx, node, nodeState, box, { timeSec = 0, showMath = false } = {}) {
  const b = getBox(box);
  drawHairlineFrame(ctx, b, "DROPOUT", "prevents memorizing");

  const cols = 5;
  const rows = 3;
  const cycle = Math.floor(timeSec * 0.9);
  const rand = seededRand(cycle * 997 + 42);

  const availW = Math.max(80, b.w - 40);
  const availH = Math.max(40, b.h - 62);
  const r = clamp(Math.min(availW / (cols * 3.1), availH / (rows * 3.0)), 6, 18);
  const gapX = r * 2.9;
  const gapY = r * 2.8;
  const gridW = (cols - 1) * gapX;
  const gridH = (rows - 1) * gapY;
  const startX = b.x + (b.w - gridW) * 0.5;
  const startY = b.y + 32 + (availH - gridH) * 0.5;

  let dropped = 0;
  ctx.save();
  for (let row = 0; row < rows; row++) {
    for (let col = 0; col < cols; col++) {
      const isOff = rand() < 0.32;
      if (isOff) dropped++;
      const cx = startX + col * gapX;
      const cy = startY + row * gapY;

      ctx.beginPath();
      ctx.arc(cx, cy, r, 0, Math.PI * 2);
      if (isOff) {
        ctx.fillStyle = C.paper;
        ctx.fill();
        ctx.strokeStyle = C.vermilion;
        ctx.setLineDash([3, 2]);
        ctx.lineWidth = 1.4;
        ctx.stroke();
        ctx.setLineDash([]);
        // X mark
        ctx.beginPath();
        ctx.moveTo(cx - r * 0.38, cy - r * 0.38);
        ctx.lineTo(cx + r * 0.38, cy + r * 0.38);
        ctx.moveTo(cx + r * 0.38, cy - r * 0.38);
        ctx.lineTo(cx - r * 0.38, cy + r * 0.38);
        ctx.stroke();
      } else {
        ctx.fillStyle = C.slateSoft;
        ctx.fill();
        ctx.strokeStyle = C.slate;
        ctx.lineWidth = 1.4;
        ctx.stroke();
      }
    }
  }

  ctx.fillStyle = C.ink;
  ctx.font = `600 10.5px ${FONT_SANS}`;
  ctx.textAlign = "center";
  ctx.textBaseline = "bottom";
  ctx.fillText(
    showMath
      ? `mask ~ Bernoulli(1 − p)  ·  ${dropped}/${cols * rows} zeroed`
      : `Temporarily switches off ${dropped} random neurons each step`,
    b.x + b.w * 0.5,
    b.y + b.h - 7
  );
  ctx.restore();
}

// ===========================================================================
// 7. Merge Animation (Skip Add or Concat)
// ===========================================================================

export function drawMergeAnimation(ctx, node, nodeState, box, { timeSec = 0, showMath = false } = {}) {
  const b = getBox(box);
  const op = String(node?.op_kind || node?.name || "add").toLowerCase();
  const isConcat = op.includes("cat") || op.includes("concat");
  drawHairlineFrame(ctx, b, isConcat ? "CONCAT MERGE" : "SKIP ADD MERGE", isConcat ? "side-by-side" : "shortcut + main");

  const stripA = [0.7, 0.2, 0.9, 0.4];
  const stripB = [0.3, 0.8, 0.1, 0.6];
  const pulse = (Math.sin(timeSec * 2.0) + 1) * 0.5;

  const cell = clamp(Math.min((b.w - 72) / (isConcat ? 8.8 : 6), (b.h - 72) / 3.5), 14, 34);
  const stripW = stripA.length * cell;
  const centerY = b.y + b.h * 0.5;

  ctx.save();
  if (isConcat) {
    const startX = b.x + (b.w - (stripW * 2 + 10)) * 0.5;
    const topY = centerY - cell - 14;
    const botY = centerY + 14;

    drawStrip(ctx, startX + (stripW * 0.5) * (1 - pulse), topY, cell, stripA, C.slate, "A");
    drawStrip(ctx, startX + stripW + 10 - (stripW * 0.5) * (1 - pulse), topY, cell, stripB, C.sage, "B");
    drawArrow(ctx, b.x + b.w * 0.5, topY + cell + 4, b.x + b.w * 0.5, botY - 4, C.inkMuted, 1.5, 6);
    drawStrip(ctx, startX, botY, cell, [...stripA, ...stripB], C.slate, "A | B", stripA.length);
  } else {
    const leftX = b.x + (b.w - (stripW * 2 + 44)) * 0.5;
    const rightX = leftX + stripW + 44;
    const yA = centerY - cell - 10;
    const yB = centerY + 10;

    drawStrip(ctx, leftX, yA, cell, stripA, C.slate, "Main");
    drawStrip(ctx, leftX, yB, cell, stripB, C.sage, "Skip");

    ctx.fillStyle = C.sage;
    ctx.font = `700 18px ${FONT_MONO}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("+", leftX + stripW + 22, centerY);

    drawArrow(ctx, leftX + stripW + 29, centerY, rightX - 4, centerY, C.sage, 1.6, 6);
    const sum = stripA.map((v, i) => Number((v + stripB[i]).toFixed(1)));
    drawStrip(ctx, rightX, centerY - cell * 0.5, cell, sum, C.ochre, "Sum");
  }

  ctx.fillStyle = C.ink;
  ctx.font = `600 10.5px ${FONT_SANS}`;
  ctx.textAlign = "center";
  ctx.textBaseline = "bottom";
  ctx.fillText(
    isConcat
      ? (showMath ? "y = concat(A, B, dim=C)" : "Stacks two feature strips side-by-side")
      : (showMath ? "y = F(x) + x  (residual shortcut)" : "Adds the shortcut signal right back into the main path"),
    b.x + b.w * 0.5,
    b.y + b.h - 7
  );
  ctx.restore();
}

function drawStrip(ctx, x, y, cell, values, color, label, splitAt = -1) {
  ctx.save();
  ctx.fillStyle = C.inkMuted;
  ctx.font = `600 9px ${FONT_SANS}`;
  ctx.textAlign = "left";
  ctx.textBaseline = "bottom";
  ctx.fillText(label, x, y - 3);
  for (let i = 0; i < values.length; i++) {
    const c = splitAt >= 0 && i >= splitAt ? C.sage : color;
    ctx.fillStyle = c;
    ctx.globalAlpha = clamp(0.18 + values[i] * 0.48, 0.18, 0.78);
    ctx.fillRect(x + i * cell, y, cell, cell);
    ctx.globalAlpha = 1;
    ctx.strokeStyle = C.ruleStrong;
    ctx.lineWidth = 0.9;
    ctx.strokeRect(x + i * cell + 0.5, y + 0.5, cell - 1, cell - 1);
    if (cell >= 18) {
      ctx.fillStyle = C.ink;
      ctx.font = `600 9px ${FONT_MONO}`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(values[i].toFixed(1), x + (i + 0.5) * cell, y + cell * 0.5);
    }
  }
  ctx.restore();
}

// ===========================================================================
// 8. Backprop Animation (Prediction vs Target → Loss → Gradient pulse)
// ===========================================================================

export function drawBackpropAnimation(ctx, box, { timeSec = 0, loss = null, lr = null, showMath = false } = {}) {
  const b = getBox(box);
  drawHairlineFrame(ctx, b, "ERROR → BACKWARD GRADIENT", Number.isFinite(loss) ? `loss ${loss.toFixed(3)}` : "blame signal");

  const padX = clamp(b.w * 0.1, 20, 48);
  const topY = b.y + 38;
  const barAreaH = clamp(b.h * 0.36, 36, 92);
  const barW = clamp(b.w * 0.16, 26, 62);
  const baseY = topY + barAreaH;

  const predVal = 0.46;
  const targetVal = 0.88;
  const leftBarX = b.x + padX + barW * 0.25;
  const rightBarX = leftBarX + barW + 24;

  ctx.save();
  // Baseline
  ctx.strokeStyle = C.ruleStrong;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(b.x + padX, baseY);
  ctx.lineTo(rightBarX + barW + 12, baseY);
  ctx.stroke();

  // Predicted bar
  const predH = predVal * barAreaH;
  ctx.fillStyle = C.slate;
  ctx.globalAlpha = 0.82;
  ctx.fillRect(leftBarX, baseY - predH, barW, predH);
  ctx.globalAlpha = 1;

  // Target bar
  const targH = targetVal * barAreaH;
  ctx.fillStyle = C.sage;
  ctx.globalAlpha = 0.82;
  ctx.fillRect(rightBarX, baseY - targH, barW, targH);
  ctx.globalAlpha = 1;

  ctx.fillStyle = C.inkMuted;
  ctx.font = `600 9.5px ${FONT_SANS}`;
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  ctx.fillText("Guess", leftBarX + barW * 0.5, baseY + 5);
  ctx.fillText("Truth", rightBarX + barW * 0.5, baseY + 5);

  // Error gap bracket
  const errX = rightBarX + barW + 16;
  const errTop = baseY - targH;
  const errBot = baseY - predH;
  ctx.strokeStyle = C.vermilion;
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(errX, errTop);
  ctx.lineTo(errX, errBot);
  ctx.stroke();
  ctx.fillStyle = C.vermilion;
  ctx.font = `700 10px ${FONT_MONO}`;
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  ctx.fillText(Number.isFinite(loss) ? `Error ${loss.toFixed(2)}` : "Error Gap", errX + 7, (errTop + errBot) * 0.5);

  // Backward gradient wire
  const wireY = baseY + clamp(b.h * 0.18, 28, 52);
  const wRightX = b.x + b.w - padX - 18;
  const wLeftX = b.x + padX + 18;

  ctx.strokeStyle = C.vermilionSoft;
  ctx.lineWidth = 5;
  ctx.beginPath();
  ctx.moveTo(wLeftX, wireY);
  ctx.lineTo(wRightX, wireY);
  ctx.stroke();

  drawArrow(ctx, wRightX, wireY, wLeftX, wireY, C.vermilion, 1.8, 8);

  // Nodes along wire
  const stops = [0, 0.35, 0.7, 1];
  for (const s of stops) {
    const nx = wLeftX + (wRightX - wLeftX) * s;
    ctx.fillStyle = C.paperCell;
    ctx.strokeStyle = C.vermilion;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.arc(nx, wireY, 7, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }

  // Animated vermilion pulse traveling RIGHT → LEFT (backward!)
  const p = (timeSec * 0.85) % 1;
  const pulseX = wRightX - (wRightX - wLeftX) * p;
  ctx.fillStyle = C.vermilion;
  ctx.beginPath();
  ctx.arc(pulseX, wireY, 5.5, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = C.vermilion;
  ctx.font = `600 9.5px ${FONT_SANS}`;
  ctx.textAlign = "center";
  ctx.textBaseline = "bottom";
  ctx.fillText("◀  gradient flows backward to blame each weight", b.x + b.w * 0.5, wireY - 12);

  ctx.fillStyle = C.ink;
  ctx.font = `600 10.5px ${FONT_SANS}`;
  ctx.textAlign = "center";
  ctx.textBaseline = "bottom";
  ctx.fillText(
    showMath
      ? `∂L/∂w = (∂L/∂y) · (∂y/∂w)${Number.isFinite(lr) ? `  ·  lr=${lr.toExponential(1)}` : ""}`
      : "Compares guess vs. truth, then sends a blame signal backward",
    b.x + b.w * 0.5,
    b.y + b.h - 7
  );
  ctx.restore();
}

// ===========================================================================
// 9. Weight Update Number-Line Animation
// ===========================================================================

export function drawWeightUpdateAnimation(ctx, box, { timeSec = 0, lr = null, showMath = false } = {}) {
  const b = getBox(box);
  const effLr = Number.isFinite(lr) && lr > 0 ? lr : 0.01;
  drawHairlineFrame(ctx, b, "WEIGHT UPDATE STEP", `lr ${effLr < 0.001 ? effLr.toExponential(1) : effLr}`);

  const oldW = -0.35;
  const grad = -1.8;
  const stepNudge = 0.42; // visual scale
  const newW = oldW + stepNudge;

  const t = clamp((Math.sin(timeSec * 1.4 - Math.PI * 0.5) + 1) * 0.68 - 0.12, 0, 1);
  const curW = oldW + (newW - oldW) * t;

  const padX = clamp(b.w * 0.12, 24, 52);
  const lineY = b.y + b.h * 0.52;
  const minX = b.x + padX;
  const maxX = b.x + b.w - padX;
  const toX = (w) => minX + ((w + 1) / 2) * (maxX - minX);

  ctx.save();
  // Number line
  ctx.strokeStyle = C.ruleStrong;
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  ctx.moveTo(minX, lineY);
  ctx.lineTo(maxX, lineY);
  ctx.stroke();

  // Tick marks
  for (const tick of [-1, -0.5, 0, 0.5, 1]) {
    const tx = toX(tick);
    ctx.strokeStyle = tick === 0 ? C.ink : C.ruleStrong;
    ctx.lineWidth = tick === 0 ? 1.5 : 1;
    ctx.beginPath();
    ctx.moveTo(tx, lineY - 6);
    ctx.lineTo(tx, lineY + 6);
    ctx.stroke();
    ctx.fillStyle = C.inkFaint;
    ctx.font = `500 9.5px ${FONT_MONO}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.fillText(tick.toFixed(1), tx, lineY + 10);
  }

  const ox = toX(oldW);
  const nx = toX(newW);
  const cx = toX(curW);

  // Old weight marker
  ctx.fillStyle = C.paperCell;
  ctx.strokeStyle = C.inkMuted;
  ctx.lineWidth = 1.8;
  ctx.beginPath();
  ctx.arc(ox, lineY, 7, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();
  ctx.fillStyle = C.inkMuted;
  ctx.font = `600 9.5px ${FONT_MONO}`;
  ctx.textAlign = "center";
  ctx.textBaseline = "bottom";
  ctx.fillText(`old ${oldW.toFixed(2)}`, ox, lineY - 12);

  // Nudge arrow
  drawArrow(ctx, ox + 9, lineY - 22, nx - 9, lineY - 22, C.ochre, 2, 7);
  ctx.fillStyle = C.ochre;
  ctx.font = `700 9.5px ${FONT_MONO}`;
  ctx.textAlign = "center";
  ctx.textBaseline = "bottom";
  ctx.fillText(`+nudge (${stepNudge.toFixed(2)})`, (ox + nx) * 0.5, lineY - 27);

  // Active moving marker (becomes sage at destination)
  ctx.fillStyle = t > 0.8 ? C.sage : C.ochre;
  ctx.beginPath();
  ctx.arc(cx, lineY, 8.5, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = C.paperCell;
  ctx.lineWidth = 1.5;
  ctx.stroke();

  // New weight destination label
  ctx.fillStyle = C.sage;
  ctx.font = `700 9.5px ${FONT_MONO}`;
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  ctx.fillText(`new ${newW.toFixed(2)}`, nx, lineY + 26);

  ctx.fillStyle = C.ink;
  ctx.font = `600 10.5px ${FONT_SANS}`;
  ctx.textAlign = "center";
  ctx.textBaseline = "bottom";
  ctx.fillText(
    showMath
      ? `w_new = w_old − lr × grad  (${oldW.toFixed(2)} − lr·(${grad.toFixed(1)}))`
      : "Each weight takes one tiny step toward a better guess",
    b.x + b.w * 0.5,
    b.y + b.h - 7
  );
  ctx.restore();
}

// ===========================================================================
// 10. Spotlight Stage Overlay (for Guided Pass Tour)
// ===========================================================================

export function drawSpotlightStage(ctx, viewportW, viewportH, stage, node, nodeState, stepData, opts = {}) {
  const { timeSec = 0, showMath = false } = opts;
  if (!stage) return;

  const cardW = clamp(viewportW * 0.54, 340, 560);
  const cardH = clamp(viewportH * 0.44, 240, 340);
  const x = (viewportW - cardW) * 0.5;
  const y = clamp((viewportH - cardH) * 0.40, 56, Math.max(56, viewportH - cardH - 140));
  const innerBox = { x: x + 16, y: y + 40, w: cardW - 32, h: cardH - 56 };

  ctx.save();
  // Crisp warm paper card with hairline border (no blur / glow / neon)
  ctx.fillStyle = C.paper;
  ctx.strokeStyle = C.ruleStrong;
  ctx.lineWidth = 1.5;
  drawRoundedRect(ctx, x, y, cardW, cardH, 2);
  ctx.fill();
  ctx.stroke();

  // Header strip inside card
  ctx.fillStyle = C.paperElevated;
  ctx.fillRect(x + 1, y + 1, cardW - 2, 32);
  ctx.strokeStyle = C.rule;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(x, y + 33.5);
  ctx.lineTo(x + cardW, y + 33.5);
  ctx.stroke();

  // Phase badge color
  const phase = String(stage.phase || "FORWARD").toUpperCase();
  const badgeColor =
    phase === "LOSS" || phase === "BACKWARD"
      ? C.vermilion
      : phase === "UPDATE"
        ? C.sage
        : C.slate;

  ctx.fillStyle = badgeColor;
  ctx.font = `700 10px ${FONT_MONO}`;
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  ctx.fillText(stage.badge || phase, x + 16, y + 17);

  ctx.fillStyle = C.ink;
  ctx.font = `700 12.5px ${FONT_SANS}`;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  ctx.fillText(stage.title || node?.name || "Layer", x + cardW - 16, y + 17);

  const opType = String(stage.opType || "generic").toLowerCase();
  const lossVal = Number.isFinite(stepData?.loss) ? Number(stepData.loss) : null;
  const lrVal = Number.isFinite(stepData?.lr) ? Number(stepData.lr) : null;

  if (opType === "conv") {
    drawConvAnimation(ctx, node, nodeState, innerBox, { timeSec, showMath });
  } else if (opType === "pool") {
    drawPoolAnimation(ctx, node, nodeState, innerBox, { timeSec, showMath });
  } else if (opType === "activation") {
    drawActivationAnimation(ctx, node, nodeState, innerBox, { timeSec, showMath });
  } else if (opType === "norm") {
    drawNormAnimation(ctx, node, nodeState, innerBox, { timeSec, showMath });
  } else if (opType === "dropout") {
    drawDropoutAnimation(ctx, node, nodeState, innerBox, { timeSec, showMath });
  } else if (opType === "merge") {
    drawMergeAnimation(ctx, node, nodeState, innerBox, { timeSec, showMath });
  } else if (opType === "loss" || opType === "backward") {
    drawBackpropAnimation(ctx, innerBox, { timeSec, loss: lossVal, lr: lrVal, showMath });
  } else if (opType === "update") {
    drawWeightUpdateAnimation(ctx, innerBox, { timeSec, lr: lrVal, showMath });
  } else if (opType === "linear" || opType === "head") {
    drawHairlineFrame(ctx, innerBox, opType === "head" ? "OUTPUT SCORES" : "CONNECTED NEURONS", "slate +w · vermilion −w");
    const webBox = { x: innerBox.x + 12, y: innerBox.y + 24, w: innerBox.w - 24, h: innerBox.h - 32 };
    drawNeuronWeb(ctx, node, nodeState, webBox, {
      maxNeurons: 8,
      timeSec,
      flowMode: "forward",
      showMath,
    });
  } else if (opType === "input") {
    drawInputPreview(ctx, node, nodeState, innerBox, timeSec);
  } else {
    drawHairlineFrame(ctx, innerBox, "LAYER TRANSFORM", node?.op_kind || "OP");
    drawNeuronWeb(ctx, node, nodeState, {
      x: innerBox.x + 12,
      y: innerBox.y + 24,
      w: innerBox.w - 24,
      h: innerBox.h - 32,
    }, { maxNeurons: 6, timeSec, flowMode: "forward", showMath });
  }

  ctx.restore();
}

function drawInputPreview(ctx, node, nodeState, box, timeSec) {
  const b = getBox(box);
  const inShape = node?.input_shapes?.[0] ?? node?.in_shape;
  drawHairlineFrame(ctx, b, "RAW INPUT NUMBERS", Array.isArray(inShape) ? `[${inShape.join("×")}]` : "pixels");

  const grid = [
    [0.0, 0.0, 0.1, 0.8, 0.8, 0.1, 0.0],
    [0.0, 0.1, 0.9, 0.9, 0.9, 0.2, 0.0],
    [0.0, 0.0, 0.2, 0.2, 0.9, 0.1, 0.0],
    [0.0, 0.0, 0.0, 0.6, 0.8, 0.0, 0.0],
    [0.0, 0.0, 0.2, 0.9, 0.2, 0.0, 0.0],
    [0.0, 0.0, 0.8, 0.6, 0.0, 0.0, 0.0],
    [0.0, 0.2, 0.9, 0.9, 0.9, 0.8, 0.0],
  ];
  const n = 7;
  const cell = clamp(Math.min((b.w - 80) / n, (b.h - 60) / n), 12, 28);
  const gw = cell * n;
  const gx = b.x + (b.w - gw) * 0.5;
  const gy = b.y + 26 + (b.h - 54 - gw) * 0.5;
  const scanRow = Math.floor(timeSec * 2.5) % n;

  ctx.save();
  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) {
      const v = grid[r][c];
      ctx.fillStyle = v > 0 ? `rgba(47, 93, 138, ${0.12 + v * 0.78})` : C.paper;
      ctx.fillRect(gx + c * cell, gy + r * cell, cell, cell);
      ctx.strokeStyle = r === scanRow ? C.ochre : C.rule;
      ctx.lineWidth = r === scanRow ? 1.4 : 0.7;
      ctx.strokeRect(gx + c * cell + 0.5, gy + r * cell + 0.5, cell - 1, cell - 1);
    }
  }
  ctx.fillStyle = C.ink;
  ctx.font = `600 10.5px ${FONT_SANS}`;
  ctx.textAlign = "center";
  ctx.textBaseline = "bottom";
  ctx.fillText("Every pixel enters the network as a simple number (0 to 1)", b.x + b.w * 0.5, b.y + b.h - 7);
  ctx.restore();
}
