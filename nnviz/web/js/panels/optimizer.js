// nnviz/web/js/panels/optimizer.js
// Optimizer & training diagnostics dashboard: loss/acc curves, LR schedule, log grad norms, dead-ReLU bars, telemetry table.

function injectStyles() {
  if (document.getElementById('nnviz-style-opt')) return;
  const style = document.createElement('style');
  style.id = 'nnviz-style-opt';
  style.textContent = `
    .nnviz-opt {
      height: 100%;
      width: 100%;
      overflow-y: auto;
      padding: 14px;
      background: var(--paper, #F5F2EB);
      color: var(--ink, #1C1B18);
      font-family: var(--font-sans, "Inter", "Helvetica Neue", system-ui, sans-serif);
      font-size: 12px;
      box-sizing: border-box;
    }
    .nnviz-opt-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 12px;
      max-width: 1320px;
      margin: 0 auto;
    }
    @media (max-width: 860px) {
      .nnviz-opt-grid { grid-template-columns: 1fr; }
    }
    .nnviz-opt-card {
      border: 1px solid var(--rule, #D4CFC3);
      border-radius: 2px;
      background: var(--paper-cell, #FAF8F3);
      display: flex;
      flex-direction: column;
      min-width: 0;
    }
    .nnviz-opt-card.is-wide {
      grid-column: 1 / -1;
    }
    .nnviz-opt-head {
      display: flex;
      align-items: baseline;
      justify-content: space-between;
      padding: 7px 10px;
      border-bottom: 1px solid var(--rule, #D4CFC3);
      background: var(--paper-elevated, #EFECE4);
    }
    .nnviz-opt-title {
      font-size: 10px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--ink, #1C1B18);
    }
    .nnviz-opt-sub {
      font-family: var(--font-mono, ui-monospace, monospace);
      font-size: 10px;
      color: var(--ink-muted, #5A564D);
      font-variant-numeric: tabular-nums;
      display: flex;
      gap: 10px;
    }
    .nnviz-opt-hint {
      padding: 4px 10px 0;
      font-size: 10px;
      color: var(--ink-faint, #8A8579);
      line-height: 1.3;
    }
    .nnviz-opt-body {
      padding: 10px;
    }
    .nnviz-opt-canvas {
      display: block;
      width: 100%;
      height: 180px;
    }
    .nnviz-opt-canvas.is-sm {
      height: 150px;
    }
    .nnviz-opt-bar-list {
      display: flex;
      flex-direction: column;
      gap: 6px;
      max-height: 220px;
      overflow-y: auto;
    }
    .nnviz-opt-bar-row {
      display: grid;
      grid-template-columns: 118px 1fr 56px;
      align-items: center;
      gap: 8px;
      padding: 2px 4px;
      border: 1px solid transparent;
      cursor: pointer;
      font-family: var(--font-mono, ui-monospace, monospace);
      font-size: 10px;
      font-variant-numeric: tabular-nums;
    }
    .nnviz-opt-bar-row:hover {
      border-color: var(--rule, #D4CFC3);
      background: var(--paper, #F5F2EB);
    }
    .nnviz-opt-bar-name {
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
      color: var(--ink, #1C1B18);
    }
    .nnviz-opt-bar-track {
      height: 10px;
      background: var(--paper-elevated, #EFECE4);
      border: 1px solid var(--rule, #D4CFC3);
      position: relative;
    }
    .nnviz-opt-bar-fill {
      height: 100%;
      background: var(--sage, #3D6B52);
    }
    .nnviz-opt-bar-fill.is-weak { background: var(--ink-faint, #8A8579); }
    .nnviz-opt-bar-fill.is-high { background: var(--vermilion, #C94A2E); }
    .nnviz-opt-bar-fill.is-warn { background: var(--ochre, #B8860B); }
    .nnviz-opt-bar-val {
      text-align: right;
      color: var(--ink-muted, #5A564D);
    }
    .nnviz-opt-table-wrap {
      overflow-x: auto;
    }
    .nnviz-opt-table {
      width: 100%;
      border-collapse: collapse;
      font-family: var(--font-mono, ui-monospace, monospace);
      font-size: 10px;
      font-variant-numeric: tabular-nums;
    }
    .nnviz-opt-table th,
    .nnviz-opt-table td {
      padding: 5px 8px;
      border-bottom: 1px solid var(--rule, #D4CFC3);
      text-align: right;
      white-space: nowrap;
    }
    .nnviz-opt-table th:first-child,
    .nnviz-opt-table td:first-child,
    .nnviz-opt-table th:nth-child(2),
    .nnviz-opt-table td:nth-child(2) {
      text-align: left;
    }
    .nnviz-opt-table th {
      font-size: 9px;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--ink-faint, #8A8579);
      background: var(--paper-elevated, #EFECE4);
      font-weight: 500;
    }
    .nnviz-opt-table tbody tr {
      cursor: pointer;
    }
    .nnviz-opt-table tbody tr:hover {
      background: var(--paper, #F5F2EB);
    }
    .nnviz-opt-empty {
      padding: 28px 12px;
      text-align: center;
      font-family: var(--font-mono, ui-monospace, monospace);
      font-size: 10px;
      color: var(--ink-faint, #8A8579);
    }
    .nnviz-opt-leg {
      display: inline-flex;
      align-items: center;
      gap: 4px;
    }
    .nnviz-opt-leg i {
      display: inline-block;
      width: 10px;
      height: 2px;
    }
  `;
  document.head.appendChild(style);
}

function cssVar(name, fallback) {
  const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return v || fallback;
}

function fmtCompact(v) {
  if (v == null || !Number.isFinite(v)) return '—';
  const a = Math.abs(v);
  if (a === 0) return '0';
  if (a < 1e-3 || a >= 1e4) return v.toExponential(1);
  if (a < 1) return v.toFixed(3);
  return v.toFixed(2);
}

function drawDualLineChart(canvas, timeline, curStep) {
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(1, Math.floor(canvas.clientWidth || 500));
  const h = Math.max(1, Math.floor(canvas.clientHeight || 180));
  canvas.width = w * dpr;
  canvas.height = h * dpr;
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const paperCell = cssVar('--paper-cell', '#FAF8F3');
  const rule = cssVar('--rule', '#D4CFC3');
  const inkFaint = cssVar('--ink-faint', '#8A8579');
  const vermilion = cssVar('--vermilion', '#C94A2E');
  const sage = cssVar('--sage', '#3D6B52');
  const slate = cssVar('--slate', '#2F5D8A');
  const ochre = cssVar('--ochre', '#B8860B');
  const mono = cssVar('--font-mono', 'ui-monospace, monospace');

  ctx.fillStyle = paperCell;
  ctx.fillRect(0, 0, w, h);

  if (!timeline || timeline.length === 0) {
    ctx.fillStyle = inkFaint;
    ctx.font = `10px ${mono}`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('No training history recorded yet', w / 2, h / 2);
    return;
  }

  const padL = 42;
  const padR = 40;
  const padT = 12;
  const padB = 24;
  const plotW = Math.max(1, w - padL - padR);
  const plotH = Math.max(1, h - padT - padB);

  // Horizontal hairline grid
  ctx.strokeStyle = rule;
  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const y = Math.round(padT + (i / 4) * plotH) + 0.5;
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(padL + plotW, y);
    ctx.stroke();
  }

  const n = timeline.length;
  const xFor = (i) => (n === 1 ? padL + plotW / 2 : padL + (i / (n - 1)) * plotW);

  // Loss series (left axis)
  const losses = timeline.map((t) => t.loss).filter((v) => v != null && Number.isFinite(v));
  const minL = losses.length ? Math.min(...losses) : 0;
  const maxL = losses.length ? Math.max(...losses) : 1;
  const spanL = Math.max(1e-6, maxL - minL);

  if (losses.length >= 1) {
    ctx.strokeStyle = vermilion;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    let started = false;
    for (let i = 0; i < n; i++) {
      const v = timeline[i].loss;
      if (v == null || !Number.isFinite(v)) continue;
      const x = xFor(i);
      const y = padT + (1 - (v - minL) / spanL) * plotH;
      if (!started) { ctx.moveTo(x, y); started = true; }
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    ctx.fillStyle = vermilion;
    ctx.font = `9px ${mono}`;
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    ctx.fillText(fmtCompact(maxL), padL - 5, padT + 2);
    ctx.fillText(fmtCompact((maxL + minL) / 2), padL - 5, padT + plotH / 2);
    ctx.fillText(fmtCompact(minL), padL - 5, padT + plotH);
  }

  // Accuracy series (right axis 0..100%)
  const drawAcc = (key, color, dashed) => {
    const vals = timeline.map((t) => t[key]).filter((v) => v != null && Number.isFinite(v));
    if (!vals.length) return;
    const isFrac = Math.max(...vals) <= 1.001;
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.4;
    if (dashed) ctx.setLineDash([4, 3]);
    ctx.beginPath();
    let started = false;
    for (let i = 0; i < n; i++) {
      const v = timeline[i][key];
      if (v == null || !Number.isFinite(v)) continue;
      const norm = isFrac ? v : v / 100;
      const x = xFor(i);
      const y = padT + (1 - Math.max(0, Math.min(1, norm))) * plotH;
      if (!started) { ctx.moveTo(x, y); started = true; }
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.setLineDash([]);
  };

  drawAcc('train_acc', slate, true);
  drawAcc('val_acc', sage, false);

  ctx.fillStyle = sage;
  ctx.font = `9px ${mono}`;
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  ctx.fillText('100%', padL + plotW + 5, padT + 2);
  ctx.fillText('50%', padL + plotW + 5, padT + plotH / 2);
  ctx.fillText('0%', padL + plotW + 5, padT + plotH);

  // X ticks
  ctx.fillStyle = inkFaint;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  ctx.fillText(`s${timeline[0].step ?? 0}`, padL, padT + plotH + 6);
  if (n > 1) {
    ctx.fillText(`s${timeline[Math.floor(n / 2)].step ?? Math.floor(n / 2)}`, padL + plotW / 2, padT + plotH + 6);
    ctx.fillText(`s${timeline[n - 1].step ?? n - 1}`, padL + plotW, padT + plotH + 6);
  }

  // Current step cursor
  if (curStep != null) {
    const idx = timeline.findIndex((t) => t.step === curStep);
    if (idx >= 0) {
      const cx = Math.round(xFor(idx)) + 0.5;
      ctx.strokeStyle = ochre;
      ctx.lineWidth = 1.25;
      ctx.beginPath();
      ctx.moveTo(cx, padT);
      ctx.lineTo(cx, padT + plotH);
      ctx.stroke();
    }
  }
}

function drawLRChart(canvas, timeline, curStep) {
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(1, Math.floor(canvas.clientWidth || 320));
  const h = Math.max(1, Math.floor(canvas.clientHeight || 150));
  canvas.width = w * dpr;
  canvas.height = h * dpr;
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const paperCell = cssVar('--paper-cell', '#FAF8F3');
  const rule = cssVar('--rule', '#D4CFC3');
  const inkFaint = cssVar('--ink-faint', '#8A8579');
  const slate = cssVar('--slate', '#2F5D8A');
  const ochre = cssVar('--ochre', '#B8860B');
  const mono = cssVar('--font-mono', 'ui-monospace, monospace');

  ctx.fillStyle = paperCell;
  ctx.fillRect(0, 0, w, h);

  const lrs = (timeline || []).map((t) => t.lr).filter((v) => v != null && Number.isFinite(v));
  if (!lrs.length) {
    ctx.fillStyle = inkFaint;
    ctx.font = `10px ${mono}`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('No LR schedule recorded', w / 2, h / 2);
    return;
  }

  const padL = 48;
  const padR = 10;
  const padT = 10;
  const padB = 22;
  const plotW = Math.max(1, w - padL - padR);
  const plotH = Math.max(1, h - padT - padB);

  const minLR = Math.min(...lrs);
  const maxLR = Math.max(...lrs);
  const span = maxLR === minLR ? Math.max(1e-6, maxLR * 0.2) : maxLR - minLR;
  const lo = maxLR === minLR ? Math.max(0, minLR - span / 2) : minLR;

  ctx.strokeStyle = rule;
  ctx.lineWidth = 1;
  for (let i = 0; i <= 3; i++) {
    const y = Math.round(padT + (i / 3) * plotH) + 0.5;
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(padL + plotW, y);
    ctx.stroke();
  }

  const n = timeline.length;
  const xFor = (i) => (n === 1 ? padL + plotW / 2 : padL + (i / (n - 1)) * plotW);

  ctx.strokeStyle = slate;
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  let started = false;
  for (let i = 0; i < n; i++) {
    const v = timeline[i].lr;
    if (v == null || !Number.isFinite(v)) continue;
    const x = xFor(i);
    const y = padT + (1 - (v - lo) / span) * plotH;
    if (!started) { ctx.moveTo(x, y); started = true; }
    else ctx.lineTo(x, y);
  }
  ctx.stroke();

  ctx.fillStyle = inkFaint;
  ctx.font = `9px ${mono}`;
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  ctx.fillText(fmtCompact(lo + span), padL - 5, padT + 2);
  ctx.fillText(fmtCompact(lo), padL - 5, padT + plotH);

  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  ctx.fillText(`s${timeline[0].step ?? 0}`, padL, padT + plotH + 5);
  if (n > 1) ctx.fillText(`s${timeline[n - 1].step ?? n - 1}`, padL + plotW, padT + plotH + 5);

  if (curStep != null) {
    const idx = timeline.findIndex((t) => t.step === curStep);
    if (idx >= 0) {
      const cx = Math.round(xFor(idx)) + 0.5;
      ctx.strokeStyle = ochre;
      ctx.lineWidth = 1.25;
      ctx.beginPath();
      ctx.moveTo(cx, padT);
      ctx.lineTo(cx, padT + plotH);
      ctx.stroke();
    }
  }
}

export function createOptimizerPanel(container, callbacks = {}) {
  const { onSelectNode = () => {} } = callbacks;
  injectStyles();
  container.innerHTML = '';

  const root = document.createElement('div');
  root.className = 'nnviz-opt';
  container.appendChild(root);

  let state = { meta: null, stepData: null, timeline: [] };
  let plotDrawers = [];

  function redrawPlots() {
    for (const fn of plotDrawers) fn();
  }

  function render() {
    const { meta, stepData, timeline } = state;
    const tl = Array.isArray(timeline) && timeline.length ? timeline : (meta?.timeline || []);
    const nodes = meta?.graph?.nodes || [];
    const nodeStates = stepData?.nodes || {};
    const curStep = stepData?.step ?? null;
    plotDrawers = [];

    const gradRows = [];
    const deadRows = [];
    const telRows = [];

    for (const n of nodes) {
      const ns = nodeStates[n.id];
      const gL2 = ns?.g_stats?.l2;
      if (gL2 != null && Number.isFinite(gL2)) {
        gradRows.push({ node: n, val: gL2 });
      }
      if (ns?.dead_relu_pct != null && Number.isFinite(ns.dead_relu_pct)) {
        deadRows.push({ node: n, val: ns.dead_relu_pct });
      }
      if ((n.params ?? 0) > 0 || ns?.w_stats || ns?.opt_stats) {
        telRows.push({ node: n, ns });
      }
    }

    root.innerHTML = `
      <div class="nnviz-opt-grid">
        <div class="nnviz-opt-card is-wide" data-tip="panel_optimizer_loss">
          <div class="nnviz-opt-head">
            <span class="nnviz-opt-title">Loss &amp; Accuracy Trajectory</span>
            <span class="nnviz-opt-sub">
              <span class="nnviz-opt-leg"><i style="background:#C94A2E"></i>Error (Loss)</span>
              <span class="nnviz-opt-leg"><i style="background:#3D6B52"></i>Val Acc</span>
              <span class="nnviz-opt-leg"><i style="background:#2F5D8A"></i>Train Acc</span>
            </span>
          </div>
          <div class="nnviz-opt-hint">Healthy: error curves smoothly down while accuracy climbs up toward 100%.</div>
          <div class="nnviz-opt-body"><canvas class="nnviz-opt-canvas" data-cvs="loss"></canvas></div>
        </div>

        <div class="nnviz-opt-card" data-tip="panel_optimizer_lr">
          <div class="nnviz-opt-head">
            <span class="nnviz-opt-title">Learning Rate Schedule</span>
            <span class="nnviz-opt-sub">${stepData?.lr != null ? `cur ${fmtCompact(stepData.lr)}` : ''}</span>
          </div>
          <div class="nnviz-opt-hint">Step size for weight nudges. Too big bounces wildly; too small crawls.</div>
          <div class="nnviz-opt-body"><canvas class="nnviz-opt-canvas is-sm" data-cvs="lr"></canvas></div>
        </div>

        <div class="nnviz-opt-card" data-tip="panel_optimizer_dead">
          <div class="nnviz-opt-head">
            <span class="nnviz-opt-title">Asleep Neurons (Dead ReLU %)</span>
            <span class="nnviz-opt-sub">${curStep != null ? `Step ${curStep}` : ''}</span>
          </div>
          <div class="nnviz-opt-hint">Healthy: mostly green (&lt;15%). High amber/red means neurons output 0 and stop learning.</div>
          <div class="nnviz-opt-body" data-slot="dead"></div>
        </div>

        <div class="nnviz-opt-card is-wide" data-tip="panel_optimizer_grad_bars">
          <div class="nnviz-opt-head">
            <span class="nnviz-opt-title">Per-Layer Gradient Norms (log₁₀ ||g||)</span>
            <span class="nnviz-opt-sub">
              <span class="nnviz-opt-leg"><i style="background:#8A8579"></i>&lt;1e−4 weak</span>
              <span class="nnviz-opt-leg"><i style="background:#3D6B52"></i>healthy</span>
              <span class="nnviz-opt-leg"><i style="background:#C94A2E"></i>&gt;1.0 high</span>
            </span>
          </div>
          <div class="nnviz-opt-hint">How strongly each layer learns. Click any bar to inspect that layer.</div>
          <div class="nnviz-opt-body" data-slot="grads"></div>
        </div>

        <div class="nnviz-opt-card is-wide" data-tip="panel_optimizer_table">
          <div class="nnviz-opt-head">
            <span class="nnviz-opt-title">Optimizer Telemetry Table</span>
            <span class="nnviz-opt-sub">${telRows.length} parameterized layers</span>
          </div>
          <div class="nnviz-opt-hint">Per-layer strength (||w||), learning signal (||g||), Adam memory (||m||, ||v||), and nudge ratio (Δw/w).</div>
          <div class="nnviz-opt-table-wrap" data-slot="table"></div>
        </div>
      </div>
    `;

    const lossCvs = root.querySelector('[data-cvs="loss"]');
    const lrCvs = root.querySelector('[data-cvs="lr"]');
    plotDrawers.push(() => drawDualLineChart(lossCvs, tl, curStep));
    plotDrawers.push(() => drawLRChart(lrCvs, tl, curStep));

    // Dead-ReLU bars
    const deadSlot = root.querySelector('[data-slot="dead"]');
    if (!deadRows.length) {
      deadSlot.innerHTML = `<div class="nnviz-opt-empty">No dead-ReLU telemetry at this step.</div>`;
    } else {
      const list = document.createElement('div');
      list.className = 'nnviz-opt-bar-list';
      for (const row of deadRows) {
        const cls = row.val > 40 ? 'is-high' : row.val > 15 ? 'is-warn' : '';
        const el = document.createElement('div');
        el.className = 'nnviz-opt-bar-row';
        el.innerHTML = `
          <span class="nnviz-opt-bar-name" title="${row.node.name}">${row.node.name || row.node.id}</span>
          <div class="nnviz-opt-bar-track"><div class="nnviz-opt-bar-fill ${cls}" style="width:${Math.max(0, Math.min(100, row.val))}%"></div></div>
          <span class="nnviz-opt-bar-val">${row.val.toFixed(1)}%</span>
        `;
        el.addEventListener('click', () => onSelectNode(row.node.id));
        list.appendChild(el);
      }
      deadSlot.appendChild(list);
    }

    // Per-layer gradient norm bars (log10 mapped from -6..+2)
    const gradSlot = root.querySelector('[data-slot="grads"]');
    if (!gradRows.length) {
      gradSlot.innerHTML = `<div class="nnviz-opt-empty">${curStep === 0 ? 'No gradients recorded at step 0.' : 'No gradient norms recorded for this step.'}</div>`;
    } else {
      const list = document.createElement('div');
      list.className = 'nnviz-opt-bar-list';
      for (const row of gradRows) {
        const lg = Math.log10(Math.max(1e-7, row.val));
        const pct = Math.max(2, Math.min(100, ((lg + 6) / 8) * 100));
        const cls = row.val > 1.0 ? 'is-high' : row.val < 1e-4 ? 'is-weak' : '';
        const el = document.createElement('div');
        el.className = 'nnviz-opt-bar-row';
        el.innerHTML = `
          <span class="nnviz-opt-bar-name" title="${row.node.name}">${row.node.name || row.node.id}</span>
          <div class="nnviz-opt-bar-track"><div class="nnviz-opt-bar-fill ${cls}" style="width:${pct}%"></div></div>
          <span class="nnviz-opt-bar-val">${fmtCompact(row.val)}</span>
        `;
        el.addEventListener('click', () => onSelectNode(row.node.id));
        list.appendChild(el);
      }
      gradSlot.appendChild(list);
    }

    // Telemetry table
    const tableSlot = root.querySelector('[data-slot="table"]');
    if (!telRows.length) {
      tableSlot.innerHTML = `<div class="nnviz-opt-empty">No parameterized layers loaded.</div>`;
    } else {
      const table = document.createElement('table');
      table.className = 'nnviz-opt-table';
      table.innerHTML = `
        <thead>
          <tr>
            <th>Layer</th><th>Op</th><th>Params</th><th>||w||</th><th>||g||</th><th>||m||</th><th>||v||</th><th>Δw / w</th><th>Dead%</th>
          </tr>
        </thead>
        <tbody></tbody>
      `;
      const tbody = table.querySelector('tbody');
      for (const { node, ns } of telRows) {
        const opt = ns?.opt_stats || {};
        const tr = document.createElement('tr');
        tr.innerHTML = `
          <td>${node.name || node.id}</td>
          <td style="color:var(--ink-faint,#8A8579)">${node.op_kind || '—'}</td>
          <td>${(node.params ?? 0).toLocaleString('en-US')}</td>
          <td>${fmtCompact(ns?.w_stats?.l2)}</td>
          <td>${fmtCompact(ns?.g_stats?.l2)}</td>
          <td>${fmtCompact(opt.m_norm ?? opt.m_l2 ?? opt.m)}</td>
          <td>${fmtCompact(opt.v_norm ?? opt.v_l2 ?? opt.v)}</td>
          <td>${fmtCompact(opt.update_ratio ?? opt.update_to_weight ?? opt.dw_over_w)}</td>
          <td>${ns?.dead_relu_pct != null ? `${ns.dead_relu_pct.toFixed(1)}%` : '—'}</td>
        `;
        tr.addEventListener('click', () => onSelectNode(node.id));
        tbody.appendChild(tr);
      }
      tableSlot.appendChild(table);
    }

    requestAnimationFrame(redrawPlots);
  }

  const ro = new ResizeObserver(() => redrawPlots());
  ro.observe(root);

  render();

  return {
    update(meta, stepData, timeline) {
      state.meta = meta || null;
      state.stepData = stepData || null;
      state.timeline = timeline || meta?.timeline || [];
      render();
    },
  };
}
