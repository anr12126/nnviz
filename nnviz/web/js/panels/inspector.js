// nnviz/web/js/panels/inspector.js
// Right-side layer inspector drafting sheet: histograms, activation curve, dead-ReLU gauge, stats & Adam telemetry.

import { getNodeSubtitle } from '../explainer.js';

function injectStyles() {
  if (document.getElementById('nnviz-style-inspector')) return;
  const style = document.createElement('style');
  style.id = 'nnviz-style-inspector';
  style.textContent = `
    .nnviz-insp {
      height: 100%;
      overflow-y: auto;
      padding: 12px;
      background: var(--paper-elevated, #EFECE4);
      color: var(--ink, #1C1B18);
      font-family: var(--font-sans, "Inter", "Helvetica Neue", system-ui, sans-serif);
      font-size: 12px;
      box-sizing: border-box;
    }
    .nnviz-insp-empty {
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      min-height: 220px;
      padding: 20px;
      text-align: center;
      border: 1px dashed var(--rule, #D4CFC3);
      background: var(--paper-cell, #FAF8F3);
      color: var(--ink-muted, #5A564D);
      font-size: 11px;
      line-height: 1.5;
    }
    .nnviz-insp-empty-title {
      font-family: var(--font-mono, ui-monospace, monospace);
      font-size: 10px;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--ink-faint, #8A8579);
      margin-bottom: 6px;
    }
    .nnviz-insp-header {
      padding-bottom: 10px;
      margin-bottom: 12px;
      border-bottom: 1px solid var(--rule, #D4CFC3);
    }
    .nnviz-insp-title-row {
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 8px;
      margin-bottom: 6px;
    }
    .nnviz-insp-name {
      font-family: var(--font-mono, "SF Mono", "JetBrains Mono", ui-monospace, monospace);
      font-size: 13px;
      font-weight: 600;
      color: var(--ink, #1C1B18);
      word-break: break-word;
    }
    .nnviz-insp-subtitle {
      font-size: 11px;
      color: var(--ink-muted, #5A564D);
      margin-top: -2px;
      margin-bottom: 7px;
      line-height: 1.35;
    }
    .nnviz-insp-opt-note {
      font-size: 10px;
      color: var(--ink-faint, #8A8579);
      margin-bottom: 5px;
      line-height: 1.3;
    }
    .nnviz-insp-jump {
      flex-shrink: 0;
      padding: 3px 7px;
      border: 1px solid var(--rule, #D4CFC3);
      border-radius: 2px;
      background: var(--paper-cell, #FAF8F3);
      color: var(--slate, #2F5D8A);
      font-family: var(--font-mono, ui-monospace, monospace);
      font-size: 10px;
      cursor: pointer;
    }
    .nnviz-insp-jump:hover {
      border-color: var(--slate, #2F5D8A);
    }
    .nnviz-insp-tags {
      display: flex;
      flex-wrap: wrap;
      gap: 4px;
      margin-bottom: 8px;
    }
    .nnviz-insp-tag {
      padding: 1px 5px;
      border: 1px solid var(--rule, #D4CFC3);
      border-radius: 2px;
      background: var(--paper-cell, #FAF8F3);
      font-family: var(--font-mono, ui-monospace, monospace);
      font-size: 9px;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--ink-muted, #5A564D);
    }
    .nnviz-insp-tag.is-head { border-color: var(--sage, #3D6B52); color: var(--sage, #3D6B52); }
    .nnviz-insp-tag.is-branch { border-color: var(--ochre, #B8860B); color: var(--ochre, #B8860B); }
    .nnviz-insp-tag.is-skip { border-color: var(--slate, #2F5D8A); color: var(--slate, #2F5D8A); }
    .nnviz-insp-meta-grid {
      display: grid;
      grid-template-columns: auto 1fr;
      gap: 2px 10px;
      font-size: 11px;
    }
    .nnviz-insp-meta-k {
      color: var(--ink-faint, #8A8579);
      font-size: 10px;
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }
    .nnviz-insp-meta-v {
      font-family: var(--font-mono, ui-monospace, monospace);
      font-variant-numeric: tabular-nums;
      color: var(--ink, #1C1B18);
      font-size: 10px;
      word-break: break-word;
    }
    .nnviz-insp-section {
      margin-bottom: 14px;
    }
    .nnviz-insp-sec-head {
      display: flex;
      align-items: baseline;
      justify-content: space-between;
      margin-bottom: 4px;
    }
    .nnviz-insp-sec-title {
      font-size: 10px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.07em;
      color: var(--ink-muted, #5A564D);
    }
    .nnviz-insp-sec-sub {
      font-family: var(--font-mono, ui-monospace, monospace);
      font-size: 9px;
      font-variant-numeric: tabular-nums;
      color: var(--ink-faint, #8A8579);
    }
    .nnviz-insp-plot-box {
      position: relative;
      border: 1px solid var(--rule, #D4CFC3);
      border-radius: 2px;
      background: var(--paper-cell, #FAF8F3);
      padding: 4px;
    }
    .nnviz-insp-canvas {
      display: block;
      width: 100%;
      height: 76px;
    }
    .nnviz-insp-canvas.is-tall {
      height: 98px;
    }
    .nnviz-insp-note {
      padding: 16px 8px;
      text-align: center;
      font-family: var(--font-mono, ui-monospace, monospace);
      font-size: 10px;
      color: var(--ink-faint, #8A8579);
    }
    .nnviz-insp-gauge {
      border: 1px solid var(--rule, #D4CFC3);
      border-radius: 2px;
      background: var(--paper-cell, #FAF8F3);
      height: 12px;
      position: relative;
      overflow: hidden;
    }
    .nnviz-insp-gauge-fill {
      height: 100%;
      background: var(--sage, #3D6B52);
    }
    .nnviz-insp-gauge-fill.is-warn { background: var(--ochre, #B8860B); }
    .nnviz-insp-gauge-fill.is-bad { background: var(--vermilion, #C94A2E); }
    .nnviz-insp-table {
      width: 100%;
      border-collapse: collapse;
      border: 1px solid var(--rule, #D4CFC3);
      background: var(--paper-cell, #FAF8F3);
      font-family: var(--font-mono, ui-monospace, monospace);
      font-size: 10px;
      font-variant-numeric: tabular-nums;
    }
    .nnviz-insp-table th,
    .nnviz-insp-table td {
      padding: 4px 4px;
      border-bottom: 1px solid var(--rule, #D4CFC3);
      border-right: 1px solid var(--rule, #D4CFC3);
      text-align: right;
    }
    .nnviz-insp-table th:first-child,
    .nnviz-insp-table td:first-child {
      text-align: left;
      color: var(--ink-muted, #5A564D);
      font-weight: 500;
    }
    .nnviz-insp-table th:last-child,
    .nnviz-insp-table td:last-child { border-right: none; }
    .nnviz-insp-table tr:last-child td { border-bottom: none; }
    .nnviz-insp-table th {
      font-size: 9px;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--ink-faint, #8A8579);
      background: var(--paper-elevated, #EFECE4);
      font-weight: 500;
    }
    .nnviz-insp-opt-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      border: 1px solid var(--rule, #D4CFC3);
      background: var(--paper-cell, #FAF8F3);
    }
    .nnviz-insp-opt-cell {
      padding: 6px 8px;
      border-right: 1px solid var(--rule, #D4CFC3);
      border-bottom: 1px solid var(--rule, #D4CFC3);
    }
    .nnviz-insp-opt-cell:nth-child(2n) { border-right: none; }
    .nnviz-insp-opt-cell:nth-last-child(-n+2) { border-bottom: none; }
    .nnviz-insp-opt-k {
      font-size: 9px;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--ink-faint, #8A8579);
      margin-bottom: 2px;
    }
    .nnviz-insp-opt-v {
      font-family: var(--font-mono, ui-monospace, monospace);
      font-size: 11px;
      font-variant-numeric: tabular-nums;
      color: var(--ink, #1C1B18);
    }
  `;
  document.head.appendChild(style);
}

function cssVar(name, fallback) {
  const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return v || fallback;
}

function fmtShape(shapes) {
  if (!shapes) return '—';
  if (!Array.isArray(shapes)) return String(shapes);
  if (shapes.length === 0) return '—';
  if (typeof shapes[0] === 'number') return `[${shapes.join('×')}]`;
  return shapes.map((s) => (Array.isArray(s) ? `[${s.join('×')}]` : String(s))).join(', ');
}

function fmtCompact(v) {
  if (v == null || !Number.isFinite(v)) return '—';
  const a = Math.abs(v);
  if (a === 0) return '0';
  if (a < 1e-3 || a >= 1e4) return v.toExponential(1);
  if (a < 1) return v.toFixed(3);
  if (a < 100) return v.toFixed(2);
  return v.toFixed(1);
}

function fmtInt(n) {
  if (n == null || !Number.isFinite(n)) return '0';
  return Number(n).toLocaleString('en-US');
}

function unwrapBlob(blob) {
  if (!blob) return null;
  if (ArrayBuffer.isView(blob)) return blob;
  if (Array.isArray(blob)) return blob;
  if (blob.data && (ArrayBuffer.isView(blob.data) || Array.isArray(blob.data))) return blob.data;
  if (blob.values && (ArrayBuffer.isView(blob.values) || Array.isArray(blob.values))) return blob.values;
  return null;
}

function getHistBins(nodeState, histKeys, rawKeys, stats) {
  const blobs = nodeState?.blobs || {};
  for (const k of histKeys) {
    const arr = unwrapBlob(blobs[k]) || unwrapBlob(nodeState?.[k]);
    if (arr && arr.length > 0) {
      return { counts: arr, min: stats?.min ?? -1, max: stats?.max ?? 1 };
    }
  }
  // Fallback: compute 40-bin histogram from raw sample tensor blob
  for (const k of rawKeys) {
    const raw = unwrapBlob(blobs[k]) || unwrapBlob(nodeState?.[k]);
    if (raw && raw.length > 0) {
      let min = Infinity;
      let max = -Infinity;
      for (let i = 0; i < raw.length; i++) {
        const v = raw[i];
        if (!Number.isFinite(v)) continue;
        if (v < min) min = v;
        if (v > max) max = v;
      }
      if (!Number.isFinite(min) || !Number.isFinite(max)) continue;
      if (max === min) {
        min -= 0.5;
        max += 0.5;
      }
      const bins = 40;
      const counts = new Uint32Array(bins);
      const span = max - min;
      for (let i = 0; i < raw.length; i++) {
        const v = raw[i];
        if (!Number.isFinite(v)) continue;
        const idx = Math.min(bins - 1, Math.max(0, Math.floor(((v - min) / span) * bins)));
        counts[idx]++;
      }
      return { counts, min, max };
    }
  }
  return null;
}

function drawHistogram(canvas, hist, mode) {
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(1, Math.floor(canvas.clientWidth || 240));
  const h = Math.max(1, Math.floor(canvas.clientHeight || 76));
  canvas.width = w * dpr;
  canvas.height = h * dpr;
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const paperCell = cssVar('--paper-cell', '#FAF8F3');
  const rule = cssVar('--rule', '#D4CFC3');
  const inkFaint = cssVar('--ink-faint', '#8A8579');
  const slate = cssVar('--slate', '#2F5D8A');
  const vermilion = cssVar('--vermilion', '#C94A2E');
  const ochre = cssVar('--ochre', '#B8860B');
  const mono = cssVar('--font-mono', 'ui-monospace, monospace');

  ctx.fillStyle = paperCell;
  ctx.fillRect(0, 0, w, h);

  const { counts, min, max } = hist;
  const n = counts.length;
  let maxCount = 0;
  for (let i = 0; i < n; i++) {
    if (counts[i] > maxCount) maxCount = counts[i];
  }
  if (maxCount === 0) return;

  const padL = 4;
  const padR = 4;
  const padT = 6;
  const padB = 14;
  const plotW = Math.max(1, w - padL - padR);
  const plotH = Math.max(1, h - padT - padB);
  const baseY = padT + plotH;

  // Baseline hairline
  ctx.strokeStyle = rule;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(padL, baseY + 0.5);
  ctx.lineTo(padL + plotW, baseY + 0.5);
  ctx.stroke();

  // Zero axis line when range spans 0
  if (min < 0 && max > 0) {
    const zx = Math.round(padL + ((-min) / (max - min)) * plotW) + 0.5;
    ctx.strokeStyle = inkFaint;
    ctx.setLineDash([2, 2]);
    ctx.beginPath();
    ctx.moveTo(zx, padT);
    ctx.lineTo(zx, baseY);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  const barW = plotW / n;
  for (let i = 0; i < n; i++) {
    const c = counts[i];
    if (c <= 0) continue;
    const bh = Math.max(1, (c / maxCount) * plotH);
    const x = padL + i * barW;
    const binMid = min + ((i + 0.5) / n) * (max - min);
    if (mode === 'weights') {
      ctx.fillStyle = binMid < 0 ? vermilion : slate;
    } else if (mode === 'grads') {
      ctx.fillStyle = vermilion;
    } else {
      ctx.fillStyle = ochre;
    }
    ctx.fillRect(x, baseY - bh, Math.max(1, barW - 0.5), bh);
  }

  // Axis min / 0 / max labels
  ctx.fillStyle = inkFaint;
  ctx.font = `9px ${mono}`;
  ctx.textBaseline = 'top';
  ctx.textAlign = 'left';
  ctx.fillText(fmtCompact(min), padL, baseY + 3);
  ctx.textAlign = 'right';
  ctx.fillText(fmtCompact(max), padL + plotW, baseY + 3);
  if (min < 0 && max > 0) {
    const zx = padL + ((-min) / (max - min)) * plotW;
    if (zx > padL + 28 && zx < padL + plotW - 28) {
      ctx.textAlign = 'center';
      ctx.fillText('0', zx, baseY + 3);
    }
  }
}

function detectActivation(nodeIr) {
  const txt = `${nodeIr?.op_kind || ''} ${nodeIr?.module_type || ''} ${nodeIr?.name || ''}`.toLowerCase();
  if (txt.includes('leaky')) return 'leakyrelu';
  if (txt.includes('gelu')) return 'gelu';
  if (txt.includes('sigmoid')) return 'sigmoid';
  if (txt.includes('tanh')) return 'tanh';
  if (txt.includes('silu') || txt.includes('swish')) return 'silu';
  if (txt.includes('elu')) return 'elu';
  if (txt.includes('relu')) return 'relu';
  return null;
}

function evalActivation(kind, x) {
  switch (kind) {
    case 'relu': return Math.max(0, x);
    case 'leakyrelu': return x >= 0 ? x : 0.1 * x;
    case 'gelu': return 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x * x * x)));
    case 'sigmoid': return 1 / (1 + Math.exp(-x));
    case 'tanh': return Math.tanh(x);
    case 'silu': return x / (1 + Math.exp(-x));
    case 'elu': return x >= 0 ? x : Math.exp(x) - 1;
    default: return x;
  }
}

function drawActivationCurve(canvas, kind, aStats) {
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(1, Math.floor(canvas.clientWidth || 240));
  const h = Math.max(1, Math.floor(canvas.clientHeight || 98));
  canvas.width = w * dpr;
  canvas.height = h * dpr;
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const paperCell = cssVar('--paper-cell', '#FAF8F3');
  const rule = cssVar('--rule', '#D4CFC3');
  const ink = cssVar('--ink', '#1C1B18');
  const inkFaint = cssVar('--ink-faint', '#8A8579');
  const ochre = cssVar('--ochre', '#B8860B');
  const mono = cssVar('--font-mono', 'ui-monospace, monospace');

  ctx.fillStyle = paperCell;
  ctx.fillRect(0, 0, w, h);

  const padL = 24;
  const padR = 8;
  const padT = 8;
  const padB = 16;
  const plotW = Math.max(1, w - padL - padR);
  const plotH = Math.max(1, h - padT - padB);

  const xMin = -4;
  const xMax = 4;
  const yMin = kind === 'sigmoid' ? -0.2 : kind === 'tanh' ? -1.3 : -1.2;
  const yMax = kind === 'sigmoid' ? 1.2 : kind === 'tanh' ? 1.3 : 4.2;

  const px = (x) => padL + ((x - xMin) / (xMax - xMin)) * plotW;
  const py = (y) => padT + (1 - (y - yMin) / (yMax - yMin)) * plotH;

  // Operating distribution range band if available
  if (aStats && Number.isFinite(aStats.mean) && Number.isFinite(aStats.std)) {
    const lo = Math.max(xMin, aStats.mean - aStats.std);
    const hi = Math.min(xMax, aStats.mean + aStats.std);
    if (hi > lo) {
      ctx.fillStyle = 'rgba(184, 134, 11, 0.14)';
      ctx.fillRect(px(lo), padT, px(hi) - px(lo), plotH);
      ctx.strokeStyle = ochre;
      ctx.lineWidth = 0.75;
      ctx.beginPath();
      ctx.moveTo(px(aStats.mean), padT);
      ctx.lineTo(px(aStats.mean), padT + plotH);
      ctx.stroke();
    }
  }

  // Zero crosshair axes
  ctx.strokeStyle = rule;
  ctx.lineWidth = 1;
  ctx.beginPath();
  if (0 >= xMin && 0 <= xMax) {
    const x0 = Math.round(px(0)) + 0.5;
    ctx.moveTo(x0, padT);
    ctx.lineTo(x0, padT + plotH);
  }
  if (0 >= yMin && 0 <= yMax) {
    const y0 = Math.round(py(0)) + 0.5;
    ctx.moveTo(padL, y0);
    ctx.lineTo(padL + plotW, y0);
  }
  ctx.stroke();

  // Activation curve
  ctx.strokeStyle = ink;
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  const samples = 120;
  for (let i = 0; i <= samples; i++) {
    const x = xMin + (i / samples) * (xMax - xMin);
    const y = evalActivation(kind, x);
    const cx = px(x);
    const cy = Math.max(padT, Math.min(padT + plotH, py(y)));
    if (i === 0) ctx.moveTo(cx, cy);
    else ctx.lineTo(cx, cy);
  }
  ctx.stroke();

  // Labels
  ctx.fillStyle = inkFaint;
  ctx.font = `9px ${mono}`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  ctx.fillText('-4', px(-4), padT + plotH + 3);
  ctx.fillText('0', px(0), padT + plotH + 3);
  ctx.fillText('4', px(4), padT + plotH + 3);
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  ctx.fillText(fmtCompact(yMax), padL - 4, padT + 2);
  ctx.fillText('0', padL - 4, py(0));
}

export function createInspectorPanel(container, callbacks = {}) {
  const { onJumpToProbe = () => {} } = callbacks;
  injectStyles();
  container.innerHTML = '';

  const root = document.createElement('div');
  root.className = 'nnviz-insp';
  container.appendChild(root);

  let lastArgs = { nodeIr: null, nodeState: null, stepData: null };
  let plotDrawers = [];

  function redrawPlots() {
    for (const fn of plotDrawers) fn();
  }

  function render(nodeIr, nodeState, stepData) {
    lastArgs = { nodeIr, nodeState, stepData };
    plotDrawers = [];

    if (!nodeIr) {
      root.innerHTML = `
        <div class="nnviz-insp-empty">
          <div class="nnviz-insp-empty-title">Layer Inspector</div>
          <div>Select a node on the computation graph to inspect its parameter shapes, weight / gradient / activation histograms, dead-ReLU rate, and optimizer telemetry.</div>
        </div>
      `;
      return;
    }

    const wStats = nodeState?.w_stats || null;
    const gStats = nodeState?.g_stats || null;
    const aStats = nodeState?.a_stats || null;
    const opt = nodeState?.opt_stats || null;

    let deadPct = nodeState?.dead_relu_pct ?? null;
    if (deadPct != null && deadPct > 0 && deadPct <= 1.0 && (nodeIr.is_activation || aStats?.zero_frac != null)) {
      // Heuristic: if backend already emits 0..100, e.g. 0.5 could be 0.5%; only scale if clearly normalized <=1 on dead_relu_frac
      // Keep as-is unless explicitly named dead_relu_frac
    }
    const deadLabel = deadPct != null ? `${Number(deadPct).toFixed(1)}%` : '—';

    const tags = [];
    if (nodeIr.op_kind) tags.push(`<span class="nnviz-insp-tag">${nodeIr.op_kind}</span>`);
    if (nodeIr.module_type && nodeIr.module_type !== nodeIr.op_kind) {
      tags.push(`<span class="nnviz-insp-tag">${nodeIr.module_type}</span>`);
    }
    if (nodeIr.is_head) tags.push(`<span class="nnviz-insp-tag is-head">HEAD</span>`);
    if (nodeIr.branch_group) tags.push(`<span class="nnviz-insp-tag is-branch">BRANCH ${nodeIr.branch_group}</span>`);
    if (nodeIr.is_merge) tags.push(`<span class="nnviz-insp-tag is-skip">MERGE</span>`);

    const actKind = detectActivation(nodeIr);
    const stepLabel = stepData?.step != null ? `Step ${stepData.step}` : '';
    const subtitle = getNodeSubtitle(nodeIr);

    root.innerHTML = `
      <div class="nnviz-insp-header">
        <div class="nnviz-insp-title-row">
          <div class="nnviz-insp-name">${nodeIr.name || nodeIr.id}</div>
          <button type="button" class="nnviz-insp-jump" data-act="probe" data-tip="panel_inspector_probe_btn" title="Open interactive probe">Probe →</button>
        </div>
        ${subtitle ? `<div class="nnviz-insp-subtitle">${subtitle}</div>` : ''}
        <div class="nnviz-insp-tags">${tags.join('')}</div>
        <div class="nnviz-insp-meta-grid">
          <span class="nnviz-insp-meta-k">Params</span>
          <span class="nnviz-insp-meta-v">${fmtInt(nodeIr.params)}</span>
          <span class="nnviz-insp-meta-k">In</span>
          <span class="nnviz-insp-meta-v">${fmtShape(nodeIr.input_shapes)}</span>
          <span class="nnviz-insp-meta-k">Out</span>
          <span class="nnviz-insp-meta-v">${fmtShape(nodeIr.output_shapes)}</span>
        </div>
      </div>
      ${(deadPct != null || nodeIr.is_activation) ? `
        <div class="nnviz-insp-section" data-tip="panel_inspector_dead_relu">
          <div class="nnviz-insp-sec-head">
            <span class="nnviz-insp-sec-title">Asleep Neurons (Dead ReLU)</span>
            <span class="nnviz-insp-sec-sub">${deadLabel}</span>
          </div>
          <div class="nnviz-insp-gauge">
            <div class="nnviz-insp-gauge-fill ${deadPct > 40 ? 'is-bad' : deadPct > 15 ? 'is-warn' : ''}" style="width:${Math.max(0, Math.min(100, deadPct || 0))}%"></div>
          </div>
        </div>
      ` : ''}
      <div data-slot="plots"></div>
      <div class="nnviz-insp-section" data-tip="panel_inspector_stats">
        <div class="nnviz-insp-sec-head">
          <span class="nnviz-insp-sec-title">Summary Statistics</span>
          <span class="nnviz-insp-sec-sub">${stepLabel}</span>
        </div>
        <table class="nnviz-insp-table">
          <thead>
            <tr><th></th><th>min</th><th>max</th><th>mean</th><th>std</th><th>L2</th><th>0%</th></tr>
          </thead>
          <tbody>
            ${renderStatsRow('W', wStats)}
            ${renderStatsRow('G', gStats)}
            ${renderStatsRow('A', aStats)}
          </tbody>
        </table>
      </div>
      ${renderOptimizerSection(opt, stepData)}
    `;

    root.querySelector('[data-act="probe"]')?.addEventListener('click', () => {
      onJumpToProbe(nodeIr);
    });

    const plotsSlot = root.querySelector('[data-slot="plots"]');

    const histSpecs = [
      {
        title: 'Weights',
        tip: 'panel_inspector_hist_w',
        sub: wStats ? `− vermilion / + slate` : '',
        histKeys: ['w_hist', 'weight_hist', 'weights_hist'],
        rawKeys: ['w', 'weight', 'weights'],
        stats: wStats,
        mode: 'weights',
        emptyMsg: nodeIr.params > 0 ? 'Stats-only capture (no weight histogram)' : 'No learnable weights',
      },
      {
        title: 'Gradients',
        tip: 'panel_inspector_hist_g',
        sub: gStats ? `L2 ${fmtCompact(gStats.l2)}` : '',
        histKeys: ['g_hist', 'grad_hist', 'grads_hist'],
        rawKeys: ['g', 'grad', 'grads'],
        stats: gStats,
        mode: 'grads',
        emptyMsg: stepData?.step === 0 ? 'No gradients recorded at step 0' : 'No gradient histogram available',
      },
      {
        title: 'Activations',
        tip: 'panel_inspector_hist_a',
        sub: aStats ? `μ ${fmtCompact(aStats.mean)}` : '',
        histKeys: ['a_hist', 'act_hist', 'acts_hist', 'activation_hist'],
        rawKeys: ['a', 'act', 'acts', 'activation'],
        stats: aStats,
        mode: 'acts',
        emptyMsg: 'No activation histogram available',
      },
    ];

    for (const spec of histSpecs) {
      const sec = document.createElement('div');
      sec.className = 'nnviz-insp-section';
      sec.setAttribute('data-tip', spec.tip);
      const hist = getHistBins(nodeState, spec.histKeys, spec.rawKeys, spec.stats);
      sec.innerHTML = `
        <div class="nnviz-insp-sec-head">
          <span class="nnviz-insp-sec-title">${spec.title}</span>
          <span class="nnviz-insp-sec-sub">${spec.sub}</span>
        </div>
        <div class="nnviz-insp-plot-box"></div>
      `;
      const box = sec.querySelector('.nnviz-insp-plot-box');
      if (hist) {
        const cvs = document.createElement('canvas');
        cvs.className = 'nnviz-insp-canvas';
        box.appendChild(cvs);
        plotDrawers.push(() => drawHistogram(cvs, hist, spec.mode));
      } else {
        const note = document.createElement('div');
        note.className = 'nnviz-insp-note';
        note.textContent = spec.emptyMsg;
        box.appendChild(note);
      }
      plotsSlot.appendChild(sec);
    }

    if (actKind) {
      const sec = document.createElement('div');
      sec.className = 'nnviz-insp-section';
      sec.setAttribute('data-tip', 'panel_inspector_act_curve');
      sec.innerHTML = `
        <div class="nnviz-insp-sec-head">
          <span class="nnviz-insp-sec-title">Activation Curve</span>
          <span class="nnviz-insp-sec-sub">${actKind} · μ ± σ band</span>
        </div>
        <div class="nnviz-insp-plot-box"><canvas class="nnviz-insp-canvas is-tall"></canvas></div>
      `;
      const cvs = sec.querySelector('canvas');
      plotsSlot.appendChild(sec);
      plotDrawers.push(() => drawActivationCurve(cvs, actKind, aStats));
    }

    requestAnimationFrame(redrawPlots);
  }

  function renderStatsRow(label, s) {
    if (!s) {
      return `<tr><td>${label}</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td></tr>`;
    }
    const zeroPct = s.zero_frac != null ? `${(s.zero_frac * 100).toFixed(0)}%` : (s.zero_pct != null ? `${Number(s.zero_pct).toFixed(0)}%` : '—');
    return `<tr>
      <td>${label}</td>
      <td>${fmtCompact(s.min)}</td>
      <td>${fmtCompact(s.max)}</td>
      <td>${fmtCompact(s.mean)}</td>
      <td>${fmtCompact(s.std)}</td>
      <td>${fmtCompact(s.l2)}</td>
      <td>${zeroPct}</td>
    </tr>`;
  }

  function renderOptimizerSection(opt, stepData) {
    const lr = opt?.lr ?? stepData?.lr ?? null;
    const mNorm = opt?.m_norm ?? opt?.m_l2 ?? opt?.m ?? null;
    const vNorm = opt?.v_norm ?? opt?.v_l2 ?? opt?.v ?? null;
    const updRatio = opt?.update_ratio ?? opt?.update_to_weight ?? opt?.dw_over_w ?? null;
    if (lr == null && mNorm == null && vNorm == null && updRatio == null) return '';

    return `
      <div class="nnviz-insp-section" data-tip="panel_inspector_opt">
        <div class="nnviz-insp-sec-head">
          <span class="nnviz-insp-sec-title">Optimizer State</span>
          <span class="nnviz-insp-sec-sub">How nudges are paced</span>
        </div>
        <div class="nnviz-insp-opt-note">Adam m / v: memory of past gradient direction &amp; size</div>
        <div class="nnviz-insp-opt-grid">
          <div class="nnviz-insp-opt-cell">
            <div class="nnviz-insp-opt-k">Step Size (LR)</div>
            <div class="nnviz-insp-opt-v">${fmtCompact(lr)}</div>
          </div>
          <div class="nnviz-insp-opt-cell">
            <div class="nnviz-insp-opt-k">Nudge Size (Δw/w)</div>
            <div class="nnviz-insp-opt-v">${fmtCompact(updRatio)}</div>
          </div>
          <div class="nnviz-insp-opt-cell">
            <div class="nnviz-insp-opt-k">Adam m (direction)</div>
            <div class="nnviz-insp-opt-v">${fmtCompact(mNorm)}</div>
          </div>
          <div class="nnviz-insp-opt-cell">
            <div class="nnviz-insp-opt-k">Adam v (size)</div>
            <div class="nnviz-insp-opt-v">${fmtCompact(vNorm)}</div>
          </div>
        </div>
      </div>
    `;
  }

  const ro = new ResizeObserver(() => redrawPlots());
  ro.observe(root);

  render(null, null, null);

  return {
    update(nodeIr, nodeState, stepData) {
      render(nodeIr, nodeState, stepData);
    },
  };
}
