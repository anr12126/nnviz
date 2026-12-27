// nnviz/web/js/panels/probe.js
// Interactive 28x28 digit drawing & image upload probe workbench with Grad-CAM overlay and probability readout.

function injectStyles() {
  if (document.getElementById('nnviz-style-probe')) return;
  const style = document.createElement('style');
  style.id = 'nnviz-style-probe';
  style.textContent = `
    .nnviz-probe {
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
    .nnviz-probe-shell {
      max-width: 1120px;
      margin: 0 auto;
      display: flex;
      flex-direction: column;
      gap: 12px;
    }
    .nnviz-probe-banner {
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 8px 12px;
      border: 1px solid var(--rule, #D4CFC3);
      background: var(--paper-elevated, #EFECE4);
    }
    .nnviz-probe-title {
      font-size: 11px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.08em;
    }
    .nnviz-probe-step {
      font-family: var(--font-mono, ui-monospace, monospace);
      font-size: 10px;
      color: var(--ink-muted, #5A564D);
      font-variant-numeric: tabular-nums;
      padding: 2px 6px;
      border: 1px solid var(--rule, #D4CFC3);
      background: var(--paper-cell, #FAF8F3);
    }
    .nnviz-probe-warn {
      padding: 8px 12px;
      border: 1px solid var(--ochre, #B8860B);
      background: var(--paper-cell, #FAF8F3);
      font-family: var(--font-mono, ui-monospace, monospace);
      font-size: 10px;
      color: var(--ochre, #B8860B);
    }
    .nnviz-probe-grid {
      display: grid;
      grid-template-columns: 330px 1fr;
      gap: 14px;
      align-items: start;
    }
    @media (max-width: 820px) {
      .nnviz-probe-grid { grid-template-columns: 1fr; }
    }
    .nnviz-probe-card {
      border: 1px solid var(--rule, #D4CFC3);
      border-radius: 2px;
      background: var(--paper-cell, #FAF8F3);
      padding: 12px;
    }
    .nnviz-probe-sec-title {
      font-size: 10px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.07em;
      color: var(--ink-muted, #5A564D);
      margin-bottom: 8px;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }
    .nnviz-probe-canvas-wrap {
      position: relative;
      width: 280px;
      height: 280px;
      margin: 0 auto 10px;
      border: 1px solid var(--ink, #1C1B18);
      background: var(--ink, #1C1B18);
      touch-action: none;
      cursor: crosshair;
    }
    .nnviz-probe-canvas-wrap.is-drop {
      outline: 2px dashed var(--ochre, #B8860B);
      outline-offset: 2px;
    }
    .nnviz-probe-draw-cvs {
      display: block;
      width: 280px;
      height: 280px;
      image-rendering: pixelated;
    }
    .nnviz-probe-overlay-cvs {
      position: absolute;
      inset: 0;
      width: 280px;
      height: 280px;
      image-rendering: pixelated;
      pointer-events: none;
    }
    .nnviz-probe-controls {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      align-items: center;
      margin-bottom: 8px;
    }
    .nnviz-probe-btn {
      padding: 4px 8px;
      border: 1px solid var(--rule, #D4CFC3);
      border-radius: 2px;
      background: var(--paper-elevated, #EFECE4);
      color: var(--ink, #1C1B18);
      font-family: var(--font-mono, ui-monospace, monospace);
      font-size: 10px;
      cursor: pointer;
    }
    .nnviz-probe-btn:hover { border-color: var(--ink, #1C1B18); }
    .nnviz-probe-btn.is-primary {
      background: var(--slate, #2F5D8A);
      border-color: var(--slate, #2F5D8A);
      color: #FAF8F3;
      font-weight: 600;
    }
    .nnviz-probe-btn.is-active {
      background: var(--ink, #1C1B18);
      border-color: var(--ink, #1C1B18);
      color: #FAF8F3;
    }
    .nnviz-probe-btn:disabled {
      opacity: 0.45;
      cursor: not-allowed;
    }
    .nnviz-probe-digits {
      display: grid;
      grid-template-columns: repeat(10, 1fr);
      gap: 3px;
      margin-bottom: 10px;
    }
    .nnviz-probe-digit-btn {
      padding: 3px 0;
      border: 1px solid var(--rule, #D4CFC3);
      background: var(--paper, #F5F2EB);
      color: var(--ink, #1C1B18);
      font-family: var(--font-mono, ui-monospace, monospace);
      font-size: 10px;
      cursor: pointer;
    }
    .nnviz-probe-digit-btn:hover {
      border-color: var(--slate, #2F5D8A);
      color: var(--slate, #2F5D8A);
    }
    .nnviz-probe-row {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      font-size: 10px;
      color: var(--ink-muted, #5A564D);
      margin-top: 6px;
    }
    .nnviz-probe-select {
      height: 24px;
      padding: 0 5px;
      border: 1px solid var(--rule, #D4CFC3);
      background: var(--paper, #F5F2EB);
      color: var(--ink, #1C1B18);
      font-family: var(--font-mono, ui-monospace, monospace);
      font-size: 10px;
    }
    .nnviz-probe-pred-box {
      display: flex;
      align-items: baseline;
      justify-content: space-between;
      padding: 8px 10px;
      border: 1px solid var(--rule, #D4CFC3);
      background: var(--paper-elevated, #EFECE4);
      margin-bottom: 10px;
    }
    .nnviz-probe-pred-num {
      font-family: var(--font-mono, ui-monospace, monospace);
      font-size: 28px;
      font-weight: 700;
      color: var(--sage, #3D6B52);
      line-height: 1;
    }
    .nnviz-probe-pred-conf {
      font-family: var(--font-mono, ui-monospace, monospace);
      font-size: 13px;
      font-variant-numeric: tabular-nums;
      color: var(--ink, #1C1B18);
    }
    .nnviz-probe-bars {
      display: flex;
      flex-direction: column;
      gap: 4px;
      margin-bottom: 14px;
    }
    .nnviz-probe-bar-row {
      display: grid;
      grid-template-columns: 18px 1fr 48px;
      align-items: center;
      gap: 8px;
      font-family: var(--font-mono, ui-monospace, monospace);
      font-size: 10px;
      font-variant-numeric: tabular-nums;
    }
    .nnviz-probe-bar-track {
      height: 12px;
      border: 1px solid var(--rule, #D4CFC3);
      background: var(--paper, #F5F2EB);
    }
    .nnviz-probe-bar-fill {
      height: 100%;
      background: var(--slate, #2F5D8A);
    }
    .nnviz-probe-bar-fill.is-top {
      background: var(--sage, #3D6B52);
    }
    .nnviz-probe-bar-pct {
      text-align: right;
      color: var(--ink-muted, #5A564D);
    }
    .nnviz-probe-strips {
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(110px, 1fr));
      gap: 8px;
    }
    .nnviz-probe-strip-card {
      border: 1px solid var(--rule, #D4CFC3);
      background: var(--paper, #F5F2EB);
      padding: 5px;
    }
    .nnviz-probe-strip-lbl {
      font-family: var(--font-mono, ui-monospace, monospace);
      font-size: 9px;
      color: var(--ink-muted, #5A564D);
      margin-bottom: 3px;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .nnviz-probe-strip-card canvas {
      display: block;
      width: 100%;
      height: 44px;
      image-rendering: pixelated;
    }
    .nnviz-probe-empty {
      padding: 18px 10px;
      text-align: center;
      border: 1px dashed var(--rule, #D4CFC3);
      font-family: var(--font-mono, ui-monospace, monospace);
      font-size: 10px;
      color: var(--ink-faint, #8A8579);
    }
    .nnviz-probe-status {
      font-family: var(--font-mono, ui-monospace, monospace);
      font-size: 10px;
      color: var(--ink-muted, #5A564D);
      margin-top: 6px;
      min-height: 14px;
    }
    .nnviz-probe-status.is-err { color: var(--vermilion, #C94A2E); }
    .nnviz-probe-norm-preview {
      display: flex;
      align-items: center;
      gap: 10px;
      margin-top: 8px;
      padding: 6px 8px;
      border: 1px solid var(--rule, #D4CFC3);
      background: var(--paper, #F5F2EB);
    }
    .nnviz-probe-norm-cvs {
      width: 56px;
      height: 56px;
      flex-shrink: 0;
      border: 1px solid var(--ink, #1C1B18);
      background: var(--ink, #1C1B18);
      image-rendering: pixelated;
    }
    .nnviz-probe-norm-meta {
      min-width: 0;
    }
    .nnviz-probe-norm-title {
      font-family: var(--font-mono, ui-monospace, monospace);
      font-size: 10px;
      font-weight: 600;
      color: var(--ink, #1C1B18);
      margin-bottom: 2px;
    }
    .nnviz-probe-norm-sub {
      font-size: 10px;
      color: var(--ink-muted, #5A564D);
      line-height: 1.3;
    }
  `;
  document.head.appendChild(style);
}

const SIZE = 28;

// Clean geometric 28x28 prototype digits for one-click quick testing
function drawSampleDigit(pixels, digit) {
  pixels.fill(0);
  const c = document.createElement('canvas');
  c.width = SIZE;
  c.height = SIZE;
  const ctx = c.getContext('2d');
  ctx.fillStyle = '#000';
  ctx.fillRect(0, 0, SIZE, SIZE);
  ctx.fillStyle = '#fff';
  ctx.font = 'bold 21px "Helvetica Neue", Arial, sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(String(digit), SIZE / 2, SIZE / 2 + 1);
  const img = ctx.getImageData(0, 0, SIZE, SIZE).data;
  for (let i = 0; i < SIZE * SIZE; i++) {
    pixels[i] = img[i * 4] / 255;
  }
}

export function createProbePanel(container, callbacks = {}) {
  const { onProbe = () => {} } = callbacks;
  injectStyles();
  container.innerHTML = '';

  const pixels = new Float32Array(SIZE * SIZE);
  let brushRadius = 1.6;
  let eraseMode = false;
  let autoProbe = true;
  let normalizeMnist = true;
  let showOverlay = true;
  let runAvailable = true;
  let stepInfo = { stepIdx: null, epoch: null };
  let lastResult = null;
  let drawing = false;
  let lastPt = null;
  let debounceTimer = null;

  const root = document.createElement('div');
  root.className = 'nnviz-probe';
  root.innerHTML = `
    <div class="nnviz-probe-shell">
      <div class="nnviz-probe-banner">
        <span class="nnviz-probe-title">Interactive Probe</span>
        <span class="nnviz-probe-step" data-role="step">Step —</span>
      </div>
      <div class="nnviz-probe-warn" data-role="unavail" style="display:none">
        Live server probe is not available for this run (no model builder / checkpoint registered). You can still sketch digits and upload images.
      </div>
      <div class="nnviz-probe-grid">
        <div class="nnviz-probe-card">
          <div class="nnviz-probe-sec-title">
            <span>28×28 Input Canvas</span>
            <label style="font-weight:400;text-transform:none;cursor:pointer" data-tip="panel_probe_cam">
              <input type="checkbox" data-act="overlay" checked> Grad-CAM (where it looked)
            </label>
          </div>
          <div class="nnviz-probe-canvas-wrap" data-role="dropzone" data-tip="panel_probe_canvas">
            <canvas class="nnviz-probe-draw-cvs" width="28" height="28" data-cvs="draw"></canvas>
            <canvas class="nnviz-probe-overlay-cvs" width="28" height="28" data-cvs="cam"></canvas>
          </div>
          <div class="nnviz-probe-digits" data-role="digits"></div>
          <div class="nnviz-probe-controls">
            <button type="button" class="nnviz-probe-btn is-primary" data-act="run" data-tip="panel_probe_run">Run Probe</button>
            <button type="button" class="nnviz-probe-btn" data-act="clear" data-tip="panel_probe_clear">Clear</button>
            <button type="button" class="nnviz-probe-btn" data-act="erase">Eraser</button>
            <label class="nnviz-probe-btn" style="display:inline-flex;align-items:center" data-tip="panel_probe_upload">
              Upload<input type="file" accept="image/*" data-act="file" style="display:none">
            </label>
          </div>
          <div class="nnviz-probe-row">
            <label data-tip="panel_probe_brush">Brush <input type="range" min="0.8" max="3.0" step="0.2" value="1.6" data-act="brush"></label>
            <label style="cursor:pointer" data-tip="panel_probe_auto"><input type="checkbox" data-act="auto" checked> Auto-run</label>
          </div>
          <div class="nnviz-probe-row">
            <label style="cursor:pointer" data-tip="panel_probe_canvas"><input type="checkbox" data-act="normalize" checked> Center &amp; scale (MNIST style)</label>
          </div>
          <div class="nnviz-probe-row">
            <label data-tip="panel_probe_target">Focus heatmap on
              <select class="nnviz-probe-select" data-act="target">
                <option value="">Auto (Predicted)</option>
                ${Array.from({ length: 10 }, (_, i) => `<option value="${i}">Class ${i}</option>`).join('')}
              </select>
            </label>
          </div>
          <div class="nnviz-probe-norm-preview" data-role="norm-wrap" style="display:none">
            <canvas class="nnviz-probe-norm-cvs" width="28" height="28" data-cvs="norm"></canvas>
            <div class="nnviz-probe-norm-meta">
              <div class="nnviz-probe-norm-title">Model Input (28×28)</div>
              <div class="nnviz-probe-norm-sub" data-role="norm-sub">Centered &amp; scaled digit sent to the network.</div>
            </div>
          </div>
          <div class="nnviz-probe-status" data-role="status">Draw a digit or click a preset above.</div>
        </div>

        <div class="nnviz-probe-card" data-tip="panel_probe_probs">
          <div class="nnviz-probe-sec-title">
            <span>Class Probabilities (Network&rsquo;s Guess)</span>
            <span data-role="pred-tag" style="font-family:var(--font-mono,monospace);font-weight:400"></span>
          </div>
          <div data-slot="pred">
            <div class="nnviz-probe-empty">Run a probe to see how confident the network is for each digit (0–9).</div>
          </div>
          <div class="nnviz-probe-sec-title" style="margin-top:12px">
            <span>Intermediate Feature Activations</span>
          </div>
          <div data-slot="strips">
            <div class="nnviz-probe-empty">No intermediate activation maps returned yet.</div>
          </div>
        </div>
      </div>
    </div>
  `;
  container.appendChild(root);

  const stepBadge = root.querySelector('[data-role="step"]');
  const unavailBanner = root.querySelector('[data-role="unavail"]');
  const dropzone = root.querySelector('[data-role="dropzone"]');
  const drawCvs = root.querySelector('[data-cvs="draw"]');
  const drawCtx = drawCvs.getContext('2d');
  const camCvs = root.querySelector('[data-cvs="cam"]');
  const camCtx = camCvs.getContext('2d');
  const digitsRow = root.querySelector('[data-role="digits"]');
  const runBtn = root.querySelector('[data-act="run"]');
  const clearBtn = root.querySelector('[data-act="clear"]');
  const eraseBtn = root.querySelector('[data-act="erase"]');
  const fileInput = root.querySelector('[data-act="file"]');
  const brushInput = root.querySelector('[data-act="brush"]');
  const autoChk = root.querySelector('[data-act="auto"]');
  const normChk = root.querySelector('[data-act="normalize"]');
  const normWrap = root.querySelector('[data-role="norm-wrap"]');
  const normCvs = root.querySelector('[data-cvs="norm"]');
  const normCtx = normCvs.getContext('2d');
  const normSub = root.querySelector('[data-role="norm-sub"]');
  const overlayChk = root.querySelector('[data-act="overlay"]');
  const targetSel = root.querySelector('[data-act="target"]');
  const statusEl = root.querySelector('[data-role="status"]');
  const predSlot = root.querySelector('[data-slot="pred"]');
  const stripsSlot = root.querySelector('[data-slot="strips"]');
  const predTag = root.querySelector('[data-role="pred-tag"]');

  // Build quick-draw digit buttons 0..9
  for (let d = 0; d < 10; d++) {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'nnviz-probe-digit-btn';
    b.textContent = String(d);
    b.title = `Quick-draw digit ${d}`;
    b.addEventListener('click', () => {
      drawSampleDigit(pixels, d);
      renderInput();
      triggerProbeNow();
    });
    digitsRow.appendChild(b);
  }

  function renderInput() {
    const img = drawCtx.createImageData(SIZE, SIZE);
    for (let i = 0; i < SIZE * SIZE; i++) {
      const v = Math.round(Math.max(0, Math.min(1, pixels[i])) * 255);
      const p = i * 4;
      img.data[p] = v;
      img.data[p + 1] = v;
      img.data[p + 2] = v;
      img.data[p + 3] = 255;
    }
    drawCtx.putImageData(img, 0, 0);
  }

  function flatten2D(arr) {
    if (!arr) return null;
    if (ArrayBuffer.isView(arr)) return { data: arr, h: Math.round(Math.sqrt(arr.length)), w: Math.round(Math.sqrt(arr.length)) };
    if (Array.isArray(arr) && Array.isArray(arr[0])) {
      const h = arr.length;
      const w = arr[0].length;
      const out = new Float32Array(h * w);
      for (let r = 0; r < h; r++) {
        for (let c = 0; c < w; c++) out[r * w + c] = Number(arr[r][c]) || 0;
      }
      return { data: out, h, w };
    }
    if (Array.isArray(arr)) {
      const side = Math.max(1, Math.round(Math.sqrt(arr.length)));
      return { data: Float32Array.from(arr), h: side, w: Math.ceil(arr.length / side) };
    }
    return null;
  }

  function renderCamOverlay() {
    camCtx.clearRect(0, 0, SIZE, SIZE);
    if (!showOverlay || !lastResult?.grad_cam) return;
    const flat = flatten2D(lastResult.grad_cam);
    if (!flat || !flat.data.length) return;
    const { data, h, w } = flat;

    let min = Infinity;
    let max = -Infinity;
    for (let i = 0; i < data.length; i++) {
      if (data[i] < min) min = data[i];
      if (data[i] > max) max = data[i];
    }
    const span = Math.max(1e-6, max - min);

    const tmp = document.createElement('canvas');
    tmp.width = w;
    tmp.height = h;
    const tctx = tmp.getContext('2d');
    const img = tctx.createImageData(w, h);
    for (let i = 0; i < w * h; i++) {
      const t = Math.max(0, Math.min(1, (data[i] - min) / span));
      const p = i * 4;
      // Vermilion/ochre drafting heat overlay
      img.data[p] = 201;
      img.data[p + 1] = Math.round(134 * (1 - t) + 74 * t);
      img.data[p + 2] = Math.round(11 * (1 - t) + 46 * t);
      img.data[p + 3] = Math.round(t * 175);
    }
    tctx.putImageData(img, 0, 0);
    camCtx.imageSmoothingEnabled = true;
    camCtx.drawImage(tmp, 0, 0, SIZE, SIZE);
  }

  function pixelsAs2D() {
    const out = [];
    for (let r = 0; r < SIZE; r++) {
      const row = [];
      for (let c = 0; c < SIZE; c++) {
        row.push(Number(pixels[r * SIZE + c].toFixed(4)));
      }
      out.push(row);
    }
    return out;
  }

  function renderNormalizedPreview() {
    const raw = lastResult?.normalized_input;
    const flat = flatten2D(raw);
    if (!flat || !flat.data.length) {
      normWrap.style.display = 'none';
      return;
    }
    normWrap.style.display = 'flex';
    const w = Math.max(1, flat.w);
    const h = Math.max(1, flat.h);
    if (normCvs.width !== w || normCvs.height !== h) {
      normCvs.width = w;
      normCvs.height = h;
    }
    const img = normCtx.createImageData(w, h);
    for (let i = 0; i < w * h; i++) {
      const v = Math.round(Math.max(0, Math.min(1, flat.data[i] ?? 0)) * 255);
      const p = i * 4;
      img.data[p] = v;
      img.data[p + 1] = v;
      img.data[p + 2] = v;
      img.data[p + 3] = 255;
    }
    normCtx.putImageData(img, 0, 0);
    normSub.textContent = normalizeMnist
      ? 'Centered & scaled digit sent to the network.'
      : 'Raw uncentered drawing sent to the network.';
  }

  function triggerProbeNow() {
    if (!runAvailable) return;
    const targetVal = targetSel.value === '' ? null : Number(targetSel.value);
    statusEl.classList.remove('is-err');
    statusEl.textContent = 'Running probe…';
    onProbe({ pixels: pixelsAs2D(), target_class: targetVal, normalize: normalizeMnist });
  }

  function scheduleProbe() {
    if (!autoProbe || !runAvailable) return;
    clearTimeout(debounceTimer);
    debounceTimer = setTimeout(triggerProbeNow, 220);
  }

  function paintAt(cx, cy) {
    const r = brushRadius;
    const r2 = r * r;
    const minX = Math.max(0, Math.floor(cx - r - 1));
    const maxX = Math.min(SIZE - 1, Math.ceil(cx + r + 1));
    const minY = Math.max(0, Math.floor(cy - r - 1));
    const maxY = Math.min(SIZE - 1, Math.ceil(cy + r + 1));
    for (let y = minY; y <= maxY; y++) {
      for (let x = minX; x <= maxX; x++) {
        const d2 = (x - cx) * (x - cx) + (y - cy) * (y - cy);
        if (d2 <= r2) {
          const strength = 1 - Math.sqrt(d2) / (r + 0.35);
          const idx = y * SIZE + x;
          if (eraseMode) pixels[idx] = Math.max(0, pixels[idx] - strength);
          else pixels[idx] = Math.min(1, pixels[idx] + strength * 0.9);
        }
      }
    }
  }

  function ptFromEvent(e) {
    const rect = drawCvs.getBoundingClientRect();
    return [
      ((e.clientX - rect.left) / rect.width) * SIZE,
      ((e.clientY - rect.top) / rect.height) * SIZE,
    ];
  }

  drawCvs.addEventListener('pointerdown', (e) => {
    drawing = true;
    drawCvs.setPointerCapture(e.pointerId);
    const [x, y] = ptFromEvent(e);
    lastPt = [x, y];
    paintAt(x, y);
    renderInput();
  });

  drawCvs.addEventListener('pointermove', (e) => {
    if (!drawing) return;
    const [x, y] = ptFromEvent(e);
    const [lx, ly] = lastPt || [x, y];
    const dist = Math.hypot(x - lx, y - ly);
    const steps = Math.max(1, Math.ceil(dist * 2));
    for (let i = 1; i <= steps; i++) {
      paintAt(lx + ((x - lx) * i) / steps, ly + ((y - ly) * i) / steps);
    }
    lastPt = [x, y];
    renderInput();
  });

  drawCvs.addEventListener('pointerup', (e) => {
    if (!drawing) return;
    drawing = false;
    lastPt = null;
    try { drawCvs.releasePointerCapture(e.pointerId); } catch {}
    scheduleProbe();
  });

  function loadImageFile(file) {
    if (!file) return;
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      const c = document.createElement('canvas');
      c.width = SIZE;
      c.height = SIZE;
      const ctx = c.getContext('2d');
      ctx.fillStyle = '#000';
      ctx.fillRect(0, 0, SIZE, SIZE);
      const scale = Math.min(SIZE / img.width, SIZE / img.height);
      const dw = img.width * scale;
      const dh = img.height * scale;
      ctx.drawImage(img, (SIZE - dw) / 2, (SIZE - dh) / 2, dw, dh);
      const data = ctx.getImageData(0, 0, SIZE, SIZE).data;
      // Estimate border brightness to auto-invert dark-on-white images
      let borderSum = 0;
      let borderCnt = 0;
      for (let i = 0; i < SIZE; i++) {
        const top = i * 4;
        const bot = ((SIZE - 1) * SIZE + i) * 4;
        borderSum += (data[top] + data[top + 1] + data[top + 2]) / 3;
        borderSum += (data[bot] + data[bot + 1] + data[bot + 2]) / 3;
        borderCnt += 2;
      }
      const invert = borderSum / borderCnt > 140;
      for (let i = 0; i < SIZE * SIZE; i++) {
        const p = i * 4;
        const gray = (0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2]) / 255;
        pixels[i] = invert ? 1 - gray : gray;
      }
      URL.revokeObjectURL(url);
      renderInput();
      statusEl.textContent = `Loaded ${file.name} (28×28 grayscale)`;
      triggerProbeNow();
    };
    img.src = url;
  }

  fileInput.addEventListener('change', () => {
    if (fileInput.files?.[0]) loadImageFile(fileInput.files[0]);
    fileInput.value = '';
  });

  dropzone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropzone.classList.add('is-drop');
  });
  dropzone.addEventListener('dragleave', () => dropzone.classList.remove('is-drop'));
  dropzone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropzone.classList.remove('is-drop');
    if (e.dataTransfer?.files?.[0]) loadImageFile(e.dataTransfer.files[0]);
  });

  runBtn.addEventListener('click', triggerProbeNow);
  clearBtn.addEventListener('click', () => {
    pixels.fill(0);
    lastResult = null;
    renderInput();
    renderCamOverlay();
    renderNormalizedPreview();
    statusEl.classList.remove('is-err');
    statusEl.textContent = 'Canvas cleared.';
  });
  eraseBtn.addEventListener('click', () => {
    eraseMode = !eraseMode;
    eraseBtn.classList.toggle('is-active', eraseMode);
  });
  brushInput.addEventListener('input', () => {
    brushRadius = parseFloat(brushInput.value) || 1.6;
  });
  autoChk.addEventListener('change', () => {
    autoProbe = autoChk.checked;
  });
  normChk.addEventListener('change', () => {
    normalizeMnist = normChk.checked;
    if (lastResult || autoProbe) triggerProbeNow();
  });
  overlayChk.addEventListener('change', () => {
    showOverlay = overlayChk.checked;
    renderCamOverlay();
  });
  targetSel.addEventListener('change', () => {
    if (lastResult || autoProbe) triggerProbeNow();
  });

  function renderResult(result) {
    lastResult = result || null;
    renderCamOverlay();
    renderNormalizedPreview();

    if (!result) {
      predTag.textContent = '';
      predSlot.innerHTML = `<div class="nnviz-probe-empty">Run a probe to inspect class probabilities and saliency.</div>`;
      stripsSlot.innerHTML = `<div class="nnviz-probe-empty">No intermediate activation maps returned yet.</div>`;
      return;
    }

    if (result.error || result.status === 'error') {
      statusEl.classList.add('is-err');
      statusEl.textContent = result.error || result.message || 'Probe failed.';
      predSlot.innerHTML = `<div class="nnviz-probe-empty">${result.error || result.message || 'Probe unavailable'}</div>`;
      return;
    }

    statusEl.classList.remove('is-err');
    statusEl.textContent = `Probed step ${stepInfo.stepIdx ?? '—'}.`;

    const probs = Array.isArray(result.probs) ? result.probs : [];
    const pred = result.prediction ?? (probs.length ? probs.indexOf(Math.max(...probs)) : null);
    const conf = result.confidence ?? (pred != null && probs[pred] != null ? probs[pred] : null);

    predTag.textContent = pred != null ? `pred ${pred}` : '';
    predSlot.innerHTML = `
      <div class="nnviz-probe-pred-box">
        <div>
          <div style="font-size:9px;text-transform:uppercase;letter-spacing:0.06em;color:var(--ink-faint,#8A8579)">Predicted Class</div>
          <div class="nnviz-probe-pred-num">${pred != null ? pred : '—'}</div>
        </div>
        <div style="text-align:right">
          <div style="font-size:9px;text-transform:uppercase;letter-spacing:0.06em;color:var(--ink-faint,#8A8579)">Confidence</div>
          <div class="nnviz-probe-pred-conf">${conf != null ? `${(conf * 100).toFixed(1)}%` : '—'}</div>
        </div>
      </div>
      <div class="nnviz-probe-bars">
        ${probs.map((p, i) => `
          <div class="nnviz-probe-bar-row">
            <span>${i}</span>
            <div class="nnviz-probe-bar-track">
              <div class="nnviz-probe-bar-fill ${i === pred ? 'is-top' : ''}" style="width:${Math.max(0, Math.min(100, p * 100))}%"></div>
            </div>
            <span class="nnviz-probe-bar-pct">${(p * 100).toFixed(1)}%</span>
          </div>
        `).join('')}
      </div>
    `;

    // Render intermediate activation strips if present
    stripsSlot.innerHTML = '';
    const fmaps = result.feature_maps;
    const entries = [];
    if (Array.isArray(fmaps)) {
      for (const item of fmaps) {
        if (item && (item.data || item.map || item.maps)) {
          entries.push({ name: item.name || item.layer || 'layer', raw: item.data || item.map || (Array.isArray(item.maps) ? item.maps[0] : null) });
        }
      }
    } else if (fmaps && typeof fmaps === 'object') {
      for (const [k, v] of Object.entries(fmaps)) {
        const raw = Array.isArray(v) && Array.isArray(v[0]) && Array.isArray(v[0][0]) ? v[0] : v;
        entries.push({ name: k, raw });
      }
    }

    if (!entries.length) {
      stripsSlot.innerHTML = `<div class="nnviz-probe-empty">No intermediate activation maps returned.</div>`;
    } else {
      const grid = document.createElement('div');
      grid.className = 'nnviz-probe-strips';
      for (const ent of entries.slice(0, 12)) {
        const flat = flatten2D(ent.raw);
        if (!flat || !flat.data.length) continue;
        const card = document.createElement('div');
        card.className = 'nnviz-probe-strip-card';
        card.innerHTML = `<div class="nnviz-probe-strip-lbl" title="${ent.name}">${ent.name}</div><canvas></canvas>`;
        const cvs = card.querySelector('canvas');
        cvs.width = Math.max(1, flat.w);
        cvs.height = Math.max(1, flat.h);
        const ctx = cvs.getContext('2d');
        const img = ctx.createImageData(cvs.width, cvs.height);
        let min = Infinity;
        let max = -Infinity;
        for (let i = 0; i < flat.data.length; i++) {
          if (flat.data[i] < min) min = flat.data[i];
          if (flat.data[i] > max) max = flat.data[i];
        }
        const span = Math.max(1e-6, max - min);
        for (let i = 0; i < flat.w * flat.h; i++) {
          const t = Math.max(0, Math.min(1, ((flat.data[i] ?? 0) - min) / span));
          const p = i * 4;
          img.data[p] = Math.round(250 + (28 - 250) * t);
          img.data[p + 1] = Math.round(248 + (27 - 248) * t);
          img.data[p + 2] = Math.round(243 + (24 - 243) * t);
          img.data[p + 3] = 255;
        }
        ctx.putImageData(img, 0, 0);
        grid.appendChild(card);
      }
      stripsSlot.appendChild(grid);
    }
  }

  function updateStepLabel() {
    if (stepInfo.stepIdx == null) {
      stepBadge.textContent = 'Step —';
    } else {
      stepBadge.textContent = `Step ${stepInfo.stepIdx}${stepInfo.epoch != null ? ` · Epoch ${stepInfo.epoch}` : ''}`;
    }
  }

  renderInput();
  updateStepLabel();

  return {
    updateResult(result) {
      renderResult(result);
    },
    setStepInfo(stepIdx, epoch) {
      stepInfo = { stepIdx, epoch };
      updateStepLabel();
    },
    setRunAvailable(avail) {
      runAvailable = Boolean(avail);
      unavailBanner.style.display = runAvailable ? 'none' : 'block';
      runBtn.disabled = !runAvailable;
    },
  };
}
