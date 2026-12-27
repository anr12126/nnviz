// nnviz/web/js/panels/feature_film.js
// Horizontal pipeline strip showing stage-by-stage feature maps, conv kernels, and MLP weight slices.

function injectStyles() {
  if (document.getElementById('nnviz-style-film')) return;
  const style = document.createElement('style');
  style.id = 'nnviz-style-film';
  style.textContent = `
    .nnviz-film {
      display: flex;
      flex-direction: column;
      height: 100%;
      width: 100%;
      background: var(--paper, #F5F2EB);
      color: var(--ink, #1C1B18);
      font-family: var(--font-sans, "Inter", "Helvetica Neue", system-ui, sans-serif);
      font-size: 12px;
      position: relative;
      overflow: hidden;
    }
    .nnviz-film-bar {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      padding: 8px 14px;
      border-bottom: 1px solid var(--rule, #D4CFC3);
      background: var(--paper-elevated, #EFECE4);
      flex-shrink: 0;
    }
    .nnviz-film-title-wrap {
      display: flex;
      align-items: baseline;
      gap: 10px;
    }
    .nnviz-film-title {
      font-size: 11px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--ink, #1C1B18);
    }
    .nnviz-film-sub {
      font-family: var(--font-mono, ui-monospace, monospace);
      font-size: 10px;
      color: var(--ink-muted, #5A564D);
      font-variant-numeric: tabular-nums;
    }
    .nnviz-film-controls {
      display: flex;
      align-items: center;
      gap: 8px;
      font-size: 10px;
      color: var(--ink-muted, #5A564D);
    }
    .nnviz-film-select {
      height: 24px;
      padding: 0 6px;
      border: 1px solid var(--rule, #D4CFC3);
      border-radius: 2px;
      background: var(--paper-cell, #FAF8F3);
      color: var(--ink, #1C1B18);
      font-family: var(--font-mono, ui-monospace, monospace);
      font-size: 10px;
    }
    .nnviz-film-legend {
      display: flex;
      align-items: center;
      gap: 10px;
      font-family: var(--font-mono, ui-monospace, monospace);
      font-size: 9px;
      color: var(--ink-faint, #8A8579);
    }
    .nnviz-film-swatch {
      display: inline-block;
      width: 10px;
      height: 8px;
      border: 1px solid var(--rule, #D4CFC3);
      vertical-align: middle;
      margin-right: 3px;
    }
    .nnviz-film-strip {
      flex: 1 1 auto;
      display: flex;
      align-items: flex-start;
      gap: 0;
      padding: 16px;
      overflow-x: auto;
      overflow-y: auto;
    }
    .nnviz-film-arrow {
      display: flex;
      align-items: center;
      justify-content: center;
      width: 24px;
      min-width: 24px;
      padding-top: 28px;
      color: var(--ink-faint, #8A8579);
      font-family: var(--font-mono, ui-monospace, monospace);
      font-size: 14px;
      flex-shrink: 0;
    }
    .nnviz-film-stage {
      width: 224px;
      min-width: 224px;
      border: 1px solid var(--rule, #D4CFC3);
      border-radius: 2px;
      background: var(--paper-cell, #FAF8F3);
      flex-shrink: 0;
      display: flex;
      flex-direction: column;
    }
    .nnviz-film-stage.is-selected {
      border-color: var(--ochre, #B8860B);
      border-top-width: 2px;
    }
    .nnviz-film-stage-head {
      padding: 7px 9px;
      border-bottom: 1px solid var(--rule, #D4CFC3);
      background: var(--paper-elevated, #EFECE4);
      cursor: pointer;
    }
    .nnviz-film-stage-head:hover {
      background: var(--paper, #F5F2EB);
    }
    .nnviz-film-stage-name {
      font-family: var(--font-mono, ui-monospace, monospace);
      font-size: 11px;
      font-weight: 600;
      color: var(--ink, #1C1B18);
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .nnviz-film-stage-meta {
      display: flex;
      justify-content: space-between;
      margin-top: 2px;
      font-family: var(--font-mono, ui-monospace, monospace);
      font-size: 9px;
      color: var(--ink-faint, #8A8579);
      font-variant-numeric: tabular-nums;
    }
    .nnviz-film-stage-body {
      padding: 8px;
      display: flex;
      flex-direction: column;
      gap: 8px;
    }
    .nnviz-film-group-label {
      font-size: 9px;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--ink-faint, #8A8579);
      margin-bottom: 4px;
    }
    .nnviz-film-grid {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 4px;
    }
    .nnviz-film-tile {
      border: 1px solid var(--rule, #D4CFC3);
      background: var(--paper, #F5F2EB);
      padding: 2px;
      cursor: pointer;
      display: flex;
      flex-direction: column;
      align-items: center;
    }
    .nnviz-film-tile:hover {
      border-color: var(--ink, #1C1B18);
    }
    .nnviz-film-tile.is-ch-hi {
      border-color: var(--ochre, #B8860B);
    }
    .nnviz-film-tile canvas {
      display: block;
      width: 100%;
      aspect-ratio: 1 / 1;
      image-rendering: pixelated;
    }
    .nnviz-film-tile-cap {
      font-family: var(--font-mono, ui-monospace, monospace);
      font-size: 8px;
      color: var(--ink-faint, #8A8579);
      line-height: 1.2;
      margin-top: 1px;
    }
    .nnviz-film-wide {
      border: 1px solid var(--rule, #D4CFC3);
      background: var(--paper, #F5F2EB);
      padding: 3px;
      cursor: pointer;
    }
    .nnviz-film-wide:hover {
      border-color: var(--ink, #1C1B18);
    }
    .nnviz-film-wide canvas {
      display: block;
      width: 100%;
      height: 64px;
      image-rendering: pixelated;
    }
    .nnviz-film-empty {
      padding: 24px 12px;
      text-align: center;
      font-family: var(--font-mono, ui-monospace, monospace);
      font-size: 10px;
      color: var(--ink-faint, #8A8579);
      border: 1px dashed var(--rule, #D4CFC3);
    }
    .nnviz-film-banner {
      margin: 12px 16px 0;
      padding: 6px 10px;
      border: 1px solid var(--rule, #D4CFC3);
      background: var(--paper-cell, #FAF8F3);
      font-family: var(--font-mono, ui-monospace, monospace);
      font-size: 10px;
      color: var(--ink-muted, #5A564D);
      flex-shrink: 0;
    }
    .nnviz-film-modal {
      position: absolute;
      inset: 0;
      background: rgba(28, 27, 24, 0.28);
      display: flex;
      align-items: center;
      justify-content: center;
      z-index: 20;
      padding: 20px;
    }
    .nnviz-film-modal-card {
      width: min(460px, 100%);
      border: 1px solid var(--ink, #1C1B18);
      background: var(--paper-cell, #FAF8F3);
      padding: 14px;
    }
    .nnviz-film-modal-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding-bottom: 8px;
      margin-bottom: 10px;
      border-bottom: 1px solid var(--rule, #D4CFC3);
    }
    .nnviz-film-modal-title {
      font-family: var(--font-mono, ui-monospace, monospace);
      font-size: 12px;
      font-weight: 600;
    }
    .nnviz-film-modal-close {
      border: 1px solid var(--rule, #D4CFC3);
      background: var(--paper-elevated, #EFECE4);
      color: var(--ink, #1C1B18);
      font-family: var(--font-mono, ui-monospace, monospace);
      font-size: 10px;
      padding: 2px 7px;
      cursor: pointer;
    }
    .nnviz-film-modal-canvas {
      display: block;
      width: 100%;
      max-height: 300px;
      object-fit: contain;
      image-rendering: pixelated;
      border: 1px solid var(--rule, #D4CFC3);
      background: var(--paper, #F5F2EB);
      margin-bottom: 10px;
    }
    .nnviz-film-modal-stats {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      border: 1px solid var(--rule, #D4CFC3);
      font-family: var(--font-mono, ui-monospace, monospace);
      font-size: 10px;
      font-variant-numeric: tabular-nums;
    }
    .nnviz-film-modal-stat {
      padding: 5px 7px;
      border-right: 1px solid var(--rule, #D4CFC3);
    }
    .nnviz-film-modal-stat:last-child { border-right: none; }
    .nnviz-film-modal-stat span {
      display: block;
      font-size: 8px;
      color: var(--ink-faint, #8A8579);
      text-transform: uppercase;
    }
  `;
  document.head.appendChild(style);
}

// Color ramps in drafting-paper palette
function divergingRGB(t) {
  // t in [-1, 1]: -1 vermilion (#C94A2E), 0 paper (#FAF8F3), +1 slate (#2F5D8A)
  const v = Math.max(-1, Math.min(1, t));
  if (v < 0) {
    const a = -v;
    return [
      Math.round(250 + (201 - 250) * a),
      Math.round(248 + (74 - 248) * a),
      Math.round(243 + (46 - 243) * a),
    ];
  }
  const a = v;
  return [
    Math.round(250 + (47 - 250) * a),
    Math.round(248 + (93 - 248) * a),
    Math.round(243 + (138 - 243) * a),
  ];
}

function activationRGB(t) {
  // t in [0, 1]: paper-cell (#FAF8F3) -> ochre (#B8860B) -> ink (#1C1B18)
  const v = Math.max(0, Math.min(1, t));
  if (v < 0.65) {
    const a = v / 0.65;
    return [
      Math.round(250 + (184 - 250) * a),
      Math.round(248 + (134 - 248) * a),
      Math.round(243 + (11 - 243) * a),
    ];
  }
  const a = (v - 0.65) / 0.35;
  return [
    Math.round(184 + (28 - 184) * a),
    Math.round(134 + (27 - 134) * a),
    Math.round(11 + (24 - 11) * a),
  ];
}

function renderMatrixToCanvas(canvas, data, rows, cols, palette) {
  canvas.width = Math.max(1, cols);
  canvas.height = Math.max(1, rows);
  const ctx = canvas.getContext('2d');
  const img = ctx.createImageData(canvas.width, canvas.height);

  let min = Infinity;
  let max = -Infinity;
  let maxAbs = 0;
  for (let i = 0; i < data.length; i++) {
    const v = data[i];
    if (!Number.isFinite(v)) continue;
    if (v < min) min = v;
    if (v > max) max = v;
    if (Math.abs(v) > maxAbs) maxAbs = Math.abs(v);
  }
  if (!Number.isFinite(min)) { min = 0; max = 1; maxAbs = 1; }
  const span = Math.max(1e-8, max - min);
  const absDenom = Math.max(1e-8, maxAbs);

  const total = rows * cols;
  for (let i = 0; i < total; i++) {
    const v = i < data.length && Number.isFinite(data[i]) ? data[i] : 0;
    const [r, g, b] = palette === 'diverging'
      ? divergingRGB(v / absDenom)
      : activationRGB((v - min) / span);
    const p = i * 4;
    img.data[p] = r;
    img.data[p + 1] = g;
    img.data[p + 2] = b;
    img.data[p + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}

function computeStats(arr) {
  if (!arr || !arr.length) return { min: 0, max: 0, mean: 0, std: 0 };
  let min = Infinity;
  let max = -Infinity;
  let sum = 0;
  let cnt = 0;
  for (let i = 0; i < arr.length; i++) {
    const v = arr[i];
    if (!Number.isFinite(v)) continue;
    if (v < min) min = v;
    if (v > max) max = v;
    sum += v;
    cnt++;
  }
  if (!cnt) return { min: 0, max: 0, mean: 0, std: 0 };
  const mean = sum / cnt;
  let sq = 0;
  for (let i = 0; i < arr.length; i++) {
    const v = arr[i];
    if (!Number.isFinite(v)) continue;
    sq += (v - mean) * (v - mean);
  }
  return { min, max, mean, std: Math.sqrt(sq / cnt) };
}

function fmtCompact(v) {
  if (!Number.isFinite(v)) return '—';
  if (Math.abs(v) < 1e-3 && v !== 0) return v.toExponential(1);
  return v.toFixed(3);
}

function extractBlobInfo(blobs, candidates) {
  if (!blobs) return null;
  for (const key of candidates) {
    const b = blobs[key];
    if (!b) continue;
    if (ArrayBuffer.isView(b)) {
      return { data: b, shape: [b.length], key };
    }
    if (b.data && (ArrayBuffer.isView(b.data) || Array.isArray(b.data))) {
      return { data: b.data, shape: b.shape || [b.data.length], key };
    }
  }
  return null;
}

function extractSlice(blob, chIdx, fallbackDims) {
  const { data, shape } = blob;
  if (shape.length === 4) {
    // [N/OutC, InC, H, W] -> slice [chIdx, 0, :, :] or averaged
    const [, cIn, h, w] = shape;
    const plane = h * w;
    const base = chIdx * cIn * plane;
    const out = new Float32Array(plane);
    for (let i = 0; i < plane; i++) {
      out[i] = data[base + i] ?? 0;
    }
    return { data: out, rows: h, cols: w };
  }
  if (shape.length === 3) {
    const [, h, w] = shape;
    const plane = h * w;
    const base = chIdx * plane;
    const out = data.slice(base, base + plane);
    return { data: out, rows: h, cols: w };
  }
  if (shape.length === 2) {
    const [r, c] = shape;
    return { data, rows: r, cols: c };
  }
  if (fallbackDims) {
    return { data, rows: fallbackDims[0], cols: fallbackDims[1] };
  }
  const side = Math.max(1, Math.floor(Math.sqrt(data.length)));
  return { data, rows: side, cols: Math.ceil(data.length / side) };
}

export function createFeatureFilmPanel(container, callbacks = {}) {
  const { onSelectNode = () => {} } = callbacks;
  injectStyles();
  container.innerHTML = '';

  const root = document.createElement('div');
  root.className = 'nnviz-film';
  container.appendChild(root);

  let state = { meta: null, stepData: null, selectedNodeId: null, channelFilter: 'all', modal: null };

  function closeModal() {
    state.modal = null;
    const existing = root.querySelector('.nnviz-film-modal');
    if (existing) existing.remove();
  }

  function openModal(item) {
    state.modal = item;
    closeModal();
    state.modal = item;
    const overlay = document.createElement('div');
    overlay.className = 'nnviz-film-modal';
    const st = computeStats(item.data);
    overlay.innerHTML = `
      <div class="nnviz-film-modal-card" data-tip="panel_features_modal">
        <div class="nnviz-film-modal-head">
          <div class="nnviz-film-modal-title">${item.title}</div>
          <button type="button" class="nnviz-film-modal-close">Close</button>
        </div>
        <div style="font-size:10px;color:var(--ink-muted,#5A564D);margin-bottom:8px;">Brighter cells mark stronger responses; hover or press Esc to close.</div>
        <canvas class="nnviz-film-modal-canvas"></canvas>
        <div class="nnviz-film-modal-stats">
          <div class="nnviz-film-modal-stat"><span>Shape</span>${item.rows}×${item.cols}</div>
          <div class="nnviz-film-modal-stat"><span>Min</span>${fmtCompact(st.min)}</div>
          <div class="nnviz-film-modal-stat"><span>Max</span>${fmtCompact(st.max)}</div>
          <div class="nnviz-film-modal-stat"><span>Std</span>${fmtCompact(st.std)}</div>
        </div>
      </div>
    `;
    const cvs = overlay.querySelector('canvas');
    renderMatrixToCanvas(cvs, item.data, item.rows, item.cols, item.palette);
    overlay.querySelector('button').addEventListener('click', closeModal);
    overlay.addEventListener('click', (e) => {
      if (e.target === overlay) closeModal();
    });
    root.appendChild(overlay);
  }

  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && state.modal) closeModal();
  });

  function isImageModel(meta) {
    const nodes = meta?.graph?.nodes || [];
    if (nodes.some((n) => n.is_conv)) return true;
    const inp = meta?.graph?.input_shape;
    if (Array.isArray(inp) && inp.length >= 3) return true;
    return false;
  }

  function render() {
    const { meta, stepData, selectedNodeId } = state;
    const nodes = meta?.graph?.nodes || [];
    const hasImage = isImageModel(meta);

    // Pick pipeline stages: sort by depth then keep meaningful nodes
    const stageNodes = [...nodes]
      .sort((a, b) => (a.depth ?? 0) - (b.depth ?? 0))
      .filter((n) => n.is_conv || n.is_pool || n.is_linear || n.is_head || n.is_merge || n.op_kind === 'input' || n.op_kind === 'relu');

    const maxChannels = 16;
    const chOptions = ['all', ...Array.from({ length: maxChannels }, (_, i) => String(i))];
    const stepText = stepData?.step != null ? `Step ${stepData.step} · Epoch ${stepData.epoch ?? 0}` : 'No step loaded';

    root.innerHTML = `
      <div class="nnviz-film-bar">
        <div class="nnviz-film-title-wrap">
          <span class="nnviz-film-title">Feature Film</span>
          <span class="nnviz-film-sub">${meta?.model_name || 'Model'} · ${stepText} · ${stageNodes.length} stages</span>
        </div>
        <div class="nnviz-film-controls">
          <label data-tip="panel_features_channel">Channel
            <select class="nnviz-film-select" data-act="ch">
              ${chOptions.map((c) => `<option value="${c}" ${c === state.channelFilter ? 'selected' : ''}>${c === 'all' ? 'All (grid)' : `Ch ${c}`}</option>`).join('')}
            </select>
          </label>
          <div class="nnviz-film-legend">
            <span><i class="nnviz-film-swatch" style="background:#C94A2E"></i>−W</span>
            <span><i class="nnviz-film-swatch" style="background:#2F5D8A"></i>+W</span>
            <span><i class="nnviz-film-swatch" style="background:#B8860B"></i>Act</span>
          </div>
        </div>
      </div>
      <div class="nnviz-film-banner">${!hasImage && nodes.length > 0 ? 'Dense layer view — showing weight &amp; activation slices across stages. Click any tile to enlarge.' : 'Stage-by-stage view: what patterns each layer noticed in the image. Click any tile to enlarge.'}</div>
      <div class="nnviz-film-strip" data-role="strip" data-tip="panel_features_strip"></div>
    `;

    root.querySelector('[data-act="ch"]')?.addEventListener('change', (e) => {
      state.channelFilter = e.target.value;
      render();
    });

    const strip = root.querySelector('[data-role="strip"]');
    if (!stageNodes.length) {
      strip.innerHTML = `<div class="nnviz-film-empty">No graph stages available yet. Load a recording to inspect layer features.</div>`;
      return;
    }

    stageNodes.forEach((node, idx) => {
      if (idx > 0) {
        const arrow = document.createElement('div');
        arrow.className = 'nnviz-film-arrow';
        arrow.textContent = '→';
        strip.appendChild(arrow);
      }

      const card = document.createElement('div');
      card.className = `nnviz-film-stage ${node.id === selectedNodeId ? 'is-selected' : ''}`;
      const shapeTxt = Array.isArray(node.output_shapes?.[0])
        ? node.output_shapes[0].join('×')
        : Array.isArray(node.output_shapes)
          ? node.output_shapes.join('×')
          : '—';

      card.innerHTML = `
        <div class="nnviz-film-stage-head">
          <div class="nnviz-film-stage-name" title="${node.name || node.id}">${node.name || node.id}</div>
          <div class="nnviz-film-stage-meta"><span>${node.op_kind || 'op'}</span><span>${shapeTxt}</span></div>
        </div>
        <div class="nnviz-film-stage-body" data-role="body"></div>
      `;

      card.querySelector('.nnviz-film-stage-head').addEventListener('click', () => {
        onSelectNode(node.id);
      });

      const body = card.querySelector('[data-role="body"]');
      const ns = stepData?.nodes?.[node.id] || {};
      const blobs = ns.blobs || {};
      const fmaps = extractBlobInfo(blobs, ['feature_maps', 'fmaps', 'activations', 'act', 'a']);
      const weights = extractBlobInfo(blobs, ['w', 'weight', 'weights', 'filters', 'kernels']);
      let renderedAny = false;

      // Render spatial feature maps grid
      if (fmaps && fmaps.shape.length >= 3) {
        const chCount = Math.min(12, fmaps.shape.length === 4 ? fmaps.shape[1] : fmaps.shape[0]);
        const grp = document.createElement('div');
        grp.innerHTML = `<div class="nnviz-film-group-label">Feature Maps (${chCount}) — patterns noticed in image</div><div class="nnviz-film-grid"></div>`;
        const grid = grp.querySelector('.nnviz-film-grid');
        const chList = state.channelFilter === 'all'
          ? Array.from({ length: chCount }, (_, i) => i)
          : [Math.min(chCount - 1, Number(state.channelFilter) || 0)];

        for (const ch of chList) {
          const sl = extractSlice(fmaps, ch);
          const tile = document.createElement('div');
          tile.className = `nnviz-film-tile ${state.channelFilter === String(ch) ? 'is-ch-hi' : ''}`;
          tile.innerHTML = `<canvas></canvas><div class="nnviz-film-tile-cap">c${ch}</div>`;
          renderMatrixToCanvas(tile.querySelector('canvas'), sl.data, sl.rows, sl.cols, 'activation');
          tile.addEventListener('click', () => {
            openModal({ title: `${node.name || node.id} · Feature Map ch${ch}`, data: sl.data, rows: sl.rows, cols: sl.cols, palette: 'activation' });
          });
          grid.appendChild(tile);
        }
        body.appendChild(grp);
        renderedAny = true;
      }

      // Render conv kernel filters
      if (weights && node.is_conv && weights.shape.length >= 3) {
        const kCount = Math.min(8, weights.shape[0]);
        const grp = document.createElement('div');
        grp.innerHTML = `<div class="nnviz-film-group-label">Conv Kernels (${kCount}) — learned pattern detectors</div><div class="nnviz-film-grid"></div>`;
        const grid = grp.querySelector('.nnviz-film-grid');
        const kList = state.channelFilter === 'all'
          ? Array.from({ length: kCount }, (_, i) => i)
          : [Math.min(kCount - 1, Number(state.channelFilter) || 0)];

        for (const k of kList) {
          const sl = extractSlice(weights, k);
          const tile = document.createElement('div');
          tile.className = 'nnviz-film-tile';
          tile.innerHTML = `<canvas></canvas><div class="nnviz-film-tile-cap">k${k}</div>`;
          renderMatrixToCanvas(tile.querySelector('canvas'), sl.data, sl.rows, sl.cols, 'diverging');
          tile.addEventListener('click', () => {
            openModal({ title: `${node.name || node.id} · Kernel k${k}`, data: sl.data, rows: sl.rows, cols: sl.cols, palette: 'diverging' });
          });
          grid.appendChild(tile);
        }
        body.appendChild(grp);
        renderedAny = true;
      }

      // Render 2D weight matrix slice for linear/head or dense MLP
      if (weights && !node.is_conv && weights.data.length > 0) {
        const sl = extractSlice(weights, 0);
        // Downsample/cap for thumbnail speed while keeping crisp look
        const maxSide = 64;
        const rows = Math.min(maxSide, Math.max(1, sl.rows));
        const cols = Math.min(maxSide, Math.max(1, sl.cols));
        const view = new Float32Array(rows * cols);
        for (let r = 0; r < rows; r++) {
          const sr = Math.floor((r / rows) * sl.rows);
          for (let c = 0; c < cols; c++) {
            const sc = Math.floor((c / cols) * sl.cols);
            view[r * cols + c] = sl.data[sr * sl.cols + sc] ?? 0;
          }
        }
        const grp = document.createElement('div');
        grp.innerHTML = `<div class="nnviz-film-group-label">Weight Slice (${sl.rows}×${sl.cols})</div><div class="nnviz-film-wide"><canvas></canvas></div>`;
        renderMatrixToCanvas(grp.querySelector('canvas'), view, rows, cols, 'diverging');
        grp.querySelector('.nnviz-film-wide').addEventListener('click', () => {
          openModal({ title: `${node.name || node.id} · Weight Slice`, data: view, rows, cols, palette: 'diverging' });
        });
        body.appendChild(grp);
        renderedAny = true;
      }

      // Fallback 1D activation strip for linear/head
      if (!renderedAny && fmaps && fmaps.data.length > 0) {
        const len = Math.min(64, fmaps.data.length);
        const stripData = fmaps.data.slice(0, len);
        const grp = document.createElement('div');
        grp.innerHTML = `<div class="nnviz-film-group-label">Activation Slice (1×${len})</div><div class="nnviz-film-wide"><canvas style="height:28px"></canvas></div>`;
        renderMatrixToCanvas(grp.querySelector('canvas'), stripData, 1, len, 'activation');
        grp.querySelector('.nnviz-film-wide').addEventListener('click', () => {
          openModal({ title: `${node.name || node.id} · Activations`, data: stripData, rows: 1, cols: len, palette: 'activation' });
        });
        body.appendChild(grp);
        renderedAny = true;
      }

      if (!renderedAny) {
        const note = document.createElement('div');
        note.className = 'nnviz-film-empty';
        note.textContent = ns.w_stats || ns.a_stats ? 'Stats-only capture (no tensor maps)' : 'No blob data at this step';
        body.appendChild(note);
      }

      strip.appendChild(card);
    });
  }

  render();

  return {
    update(meta, stepData, selectedNodeId) {
      state.meta = meta || null;
      state.stepData = stepData || null;
      state.selectedNodeId = selectedNodeId || null;
      render();
    },
  };
}
