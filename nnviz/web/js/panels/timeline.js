// nnviz/web/js/panels/timeline.js
// Bottom drafting-ruler timeline scrubber with sparklines, epoch ticks, transport controls, and live lock.

const SPEEDS = [0.5, 1, 2, 4, 8];

function injectStyles() {
  if (document.getElementById('nnviz-style-timeline')) return;
  const style = document.createElement('style');
  style.id = 'nnviz-style-timeline';
  style.textContent = `
    .nnviz-tl {
      display: flex;
      align-items: center;
      gap: 12px;
      height: 100%;
      width: 100%;
      padding: 6px 12px;
      background: var(--paper-elevated, #EFECE4);
      border-top: 1px solid var(--rule, #D4CFC3);
      color: var(--ink, #1C1B18);
      font-family: var(--font-sans, "Inter", "Helvetica Neue", system-ui, sans-serif);
      font-size: 11px;
      box-sizing: border-box;
      user-select: none;
    }
    .nnviz-tl-group {
      display: flex;
      align-items: center;
      gap: 4px;
      flex-shrink: 0;
    }
    .nnviz-tl-btn {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      min-width: 26px;
      height: 26px;
      padding: 0 6px;
      border: 1px solid var(--rule, #D4CFC3);
      border-radius: 2px;
      background: var(--paper-cell, #FAF8F3);
      color: var(--ink, #1C1B18);
      font-family: var(--font-mono, "SF Mono", "JetBrains Mono", ui-monospace, monospace);
      font-size: 11px;
      cursor: pointer;
      transition: background 0.1s ease, border-color 0.1s ease;
    }
    .nnviz-tl-btn:hover {
      border-color: var(--ink-muted, #5A564D);
      background: var(--paper, #F5F2EB);
    }
    .nnviz-tl-btn:active {
      background: var(--rule, #D4CFC3);
    }
    .nnviz-tl-btn.is-active {
      border-color: var(--ink, #1C1B18);
      background: var(--ink, #1C1B18);
      color: var(--paper-cell, #FAF8F3);
    }
    .nnviz-tl-btn:disabled {
      opacity: 0.45;
      cursor: not-allowed;
    }
    .nnviz-tl-select {
      height: 26px;
      padding: 0 6px;
      border: 1px solid var(--rule, #D4CFC3);
      border-radius: 2px;
      background: var(--paper-cell, #FAF8F3);
      color: var(--ink, #1C1B18);
      font-family: var(--font-mono, "SF Mono", "JetBrains Mono", ui-monospace, monospace);
      font-size: 11px;
      font-variant-numeric: tabular-nums;
      cursor: pointer;
    }
    .nnviz-tl-track-wrap {
      position: relative;
      flex: 1 1 auto;
      min-width: 140px;
      height: 44px;
      border: 1px solid var(--rule, #D4CFC3);
      border-radius: 2px;
      background: var(--paper-cell, #FAF8F3);
      cursor: ew-resize;
      overflow: hidden;
    }
    .nnviz-tl-canvas {
      display: block;
      width: 100%;
      height: 100%;
    }
    .nnviz-tl-readout {
      display: flex;
      align-items: stretch;
      border: 1px solid var(--rule, #D4CFC3);
      border-radius: 2px;
      background: var(--paper-cell, #FAF8F3);
      flex-shrink: 0;
    }
    .nnviz-tl-metric {
      display: flex;
      flex-direction: column;
      justify-content: center;
      padding: 2px 8px;
      min-width: 56px;
      border-right: 1px solid var(--rule, #D4CFC3);
    }
    .nnviz-tl-metric:last-child {
      border-right: none;
    }
    .nnviz-tl-metric-label {
      font-size: 9px;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--ink-faint, #8A8579);
      line-height: 1.1;
    }
    .nnviz-tl-metric-val {
      font-family: var(--font-mono, "SF Mono", "JetBrains Mono", ui-monospace, monospace);
      font-size: 11px;
      font-variant-numeric: tabular-nums;
      color: var(--ink, #1C1B18);
      line-height: 1.25;
      white-space: nowrap;
    }
    .nnviz-tl-metric-val.is-loss {
      color: var(--vermilion, #C94A2E);
    }
    .nnviz-tl-metric-val.is-acc {
      color: var(--sage, #3D6B52);
    }
    .nnviz-tl-live-btn {
      display: inline-flex;
      align-items: center;
      gap: 5px;
      height: 26px;
      padding: 0 8px;
      border: 1px solid var(--rule, #D4CFC3);
      border-radius: 2px;
      background: var(--paper-cell, #FAF8F3);
      color: var(--ink-muted, #5A564D);
      font-family: var(--font-mono, "SF Mono", "JetBrains Mono", ui-monospace, monospace);
      font-size: 10px;
      letter-spacing: 0.05em;
      text-transform: uppercase;
      cursor: pointer;
      flex-shrink: 0;
    }
    .nnviz-tl-live-btn .dot {
      width: 6px;
      height: 6px;
      border-radius: 50%;
      background: var(--ink-faint, #8A8579);
    }
    .nnviz-tl-live-btn.is-live {
      color: var(--ink, #1C1B18);
    }
    .nnviz-tl-live-btn.is-live .dot {
      background: var(--ochre, #B8860B);
    }
    .nnviz-tl-live-btn.is-live.is-locked {
      border-color: var(--sage, #3D6B52);
      color: var(--sage, #3D6B52);
    }
    .nnviz-tl-live-btn.is-live.is-locked .dot {
      background: var(--sage, #3D6B52);
    }
    .nnviz-tl-legend {
      position: absolute;
      right: 6px;
      top: 2px;
      display: flex;
      gap: 8px;
      font-family: var(--font-mono, "SF Mono", "JetBrains Mono", ui-monospace, monospace);
      font-size: 9px;
      pointer-events: none;
      color: var(--ink-faint, #8A8579);
    }
    .nnviz-tl-legend span::before {
      content: "";
      display: inline-block;
      width: 8px;
      height: 2px;
      vertical-align: middle;
      margin-right: 3px;
    }
    .nnviz-tl-legend .leg-loss::before {
      background: var(--vermilion, #C94A2E);
    }
    .nnviz-tl-legend .leg-acc::before {
      background: var(--sage, #3D6B52);
    }
  `;
  document.head.appendChild(style);
}

function cssVar(name, fallback) {
  const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return v || fallback;
}

function fmtNum(val, digits = 3) {
  if (val == null || Number.isNaN(val) || !Number.isFinite(val)) return '—';
  return Number(val).toFixed(digits);
}

function fmtAcc(val) {
  if (val == null || Number.isNaN(val) || !Number.isFinite(val)) return '—';
  const pct = val <= 1.001 && val >= 0 ? val * 100 : val;
  return `${pct.toFixed(1)}%`;
}

function extractTimeline(meta) {
  if (!meta) return [];
  const raw = meta.timeline || meta.steps || [];
  if (!Array.isArray(raw)) return [];
  return raw.map((item, i) => {
    if (typeof item === 'number') {
      return { step: item, epoch: 0, loss: null, train_acc: null, val_acc: null };
    }
    return {
      step: item.step ?? item.step_index ?? i,
      epoch: item.epoch ?? 0,
      loss: item.loss ?? null,
      train_acc: item.train_acc ?? null,
      val_acc: item.val_acc ?? null,
      lr: item.lr ?? null,
    };
  });
}

export function createTimelinePanel(container, callbacks = {}) {
  const {
    onStepChange = () => {},
    onPlayToggle = () => {},
    onSpeedChange = () => {},
    onLiveLockChange = () => {},
  } = callbacks;

  injectStyles();
  container.innerHTML = '';

  const root = document.createElement('div');
  root.className = 'nnviz-tl';
  root.innerHTML = `
    <div class="nnviz-tl-group">
      <button type="button" class="nnviz-tl-btn" data-act="prev" data-tip="panel_timeline_prev" title="Previous step (←)">
        <svg width="10" height="10" viewBox="0 0 10 10" fill="none"><path d="M7 1.5L3 5L7 8.5" stroke="currentColor" stroke-width="1.3"/></svg>
      </button>
      <button type="button" class="nnviz-tl-btn" data-act="play" data-tip="panel_timeline_play" title="Play / Pause (Space)"></button>
      <button type="button" class="nnviz-tl-btn" data-act="next" data-tip="panel_timeline_next" title="Next step (→)">
        <svg width="10" height="10" viewBox="0 0 10 10" fill="none"><path d="M3 1.5L7 5L3 8.5" stroke="currentColor" stroke-width="1.3"/></svg>
      </button>
      <select class="nnviz-tl-select" data-act="speed" data-tip="panel_timeline_speed" title="Playback speed">
        ${SPEEDS.map((s) => `<option value="${s}" ${s === 1 ? 'selected' : ''}>${s}×</option>`).join('')}
      </select>
    </div>
    <div class="nnviz-tl-track-wrap" data-role="track" data-tip="panel_timeline_scrubber">
      <canvas class="nnviz-tl-canvas"></canvas>
      <div class="nnviz-tl-legend">
        <span class="leg-loss" data-lbl="leg-loss">ERROR (LOSS)</span>
        <span class="leg-acc" data-lbl="leg-acc">ACCURACY</span>
      </div>
    </div>
    <div class="nnviz-tl-readout">
      <div class="nnviz-tl-metric">
        <span class="nnviz-tl-metric-label">Step</span>
        <span class="nnviz-tl-metric-val" data-val="step">—</span>
      </div>
      <div class="nnviz-tl-metric">
        <span class="nnviz-tl-metric-label">Epoch</span>
        <span class="nnviz-tl-metric-val" data-val="epoch">—</span>
      </div>
      <div class="nnviz-tl-metric">
        <span class="nnviz-tl-metric-label" data-lbl="loss">Error (Loss)</span>
        <span class="nnviz-tl-metric-val is-loss" data-val="loss">—</span>
      </div>
      <div class="nnviz-tl-metric" data-role="guess-cell" style="display:none">
        <span class="nnviz-tl-metric-label">Guess</span>
        <span class="nnviz-tl-metric-val" data-val="guess">—</span>
      </div>
      <div class="nnviz-tl-metric">
        <span class="nnviz-tl-metric-label" data-lbl="acc">Accuracy</span>
        <span class="nnviz-tl-metric-val is-acc" data-val="acc">—</span>
      </div>
    </div>
    <button type="button" class="nnviz-tl-live-btn" data-act="live" data-tip="panel_timeline_live" title="Follow latest live step">
      <span class="dot"></span><span data-lbl="live">LIVE</span>
    </button>
  `;
  container.appendChild(root);

  const prevBtn = root.querySelector('[data-act="prev"]');
  const playBtn = root.querySelector('[data-act="play"]');
  const nextBtn = root.querySelector('[data-act="next"]');
  const speedSel = root.querySelector('[data-act="speed"]');
  const liveBtn = root.querySelector('[data-act="live"]');
  const trackWrap = root.querySelector('[data-role="track"]');
  const canvas = root.querySelector('canvas');
  const ctx = canvas.getContext('2d');

  const valStep = root.querySelector('[data-val="step"]');
  const valEpoch = root.querySelector('[data-val="epoch"]');
  const valLoss = root.querySelector('[data-val="loss"]');
  const lblLoss = root.querySelector('[data-lbl="loss"]');
  const legLoss = root.querySelector('[data-lbl="leg-loss"]');
  const legAcc = root.querySelector('[data-lbl="leg-acc"]');
  const guessCell = root.querySelector('[data-role="guess-cell"]');
  const valGuess = root.querySelector('[data-val="guess"]');
  const valAcc = root.querySelector('[data-val="acc"]');
  const lblAcc = root.querySelector('[data-lbl="acc"]');
  const lblLive = root.querySelector('[data-lbl="live"]');

  let timeline = [];
  let exampleCurve = [];
  let exampleByStep = new Map();
  let currentStep = null;
  let currentStepData = null;
  let isPlaying = false;
  let isLive = false;
  let liveLocked = true;
  let isScrubbing = false;
  let hoverIdx = -1;

  function hasExampleCurve() {
    return exampleCurve.length > 0 && exampleCurve.some((p) => p.loss != null && Number.isFinite(p.loss));
  }

  function renderPlayIcon() {
    if (isPlaying) {
      playBtn.innerHTML = `<svg width="10" height="10" viewBox="0 0 10 10" fill="currentColor"><rect x="2" y="1.5" width="2.2" height="7"/><rect x="5.8" y="1.5" width="2.2" height="7"/></svg>`;
      playBtn.classList.add('is-active');
    } else {
      playBtn.innerHTML = `<svg width="10" height="10" viewBox="0 0 10 10" fill="currentColor"><path d="M2.5 1.5L8.5 5L2.5 8.5Z"/></svg>`;
      playBtn.classList.remove('is-active');
    }
  }

  function renderLiveButton() {
    liveBtn.classList.toggle('is-live', isLive);
    liveBtn.classList.toggle('is-locked', isLive && liveLocked);
    liveBtn.style.display = isLive ? 'inline-flex' : 'none';
    lblLive.textContent = liveLocked ? 'LIVE LOCK' : 'LIVE';
  }

  function currentTimelineIndex() {
    if (!timeline.length) return -1;
    if (currentStep == null) return 0;
    const exact = timeline.findIndex((t) => t.step === currentStep);
    if (exact >= 0) return exact;
    // Fallback if caller passed array index
    if (currentStep >= 0 && currentStep < timeline.length) return currentStep;
    // Nearest step
    let best = 0;
    let bestDiff = Infinity;
    for (let i = 0; i < timeline.length; i++) {
      const d = Math.abs(timeline[i].step - currentStep);
      if (d < bestDiff) {
        bestDiff = d;
        best = i;
      }
    }
    return best;
  }

  function updateReadout() {
    const idx = currentTimelineIndex();
    const entry = idx >= 0 ? timeline[idx] : null;
    const d = currentStepData || entry;
    const stepVal = d?.step ?? currentStep;
    const epochVal = d?.epoch ?? entry?.epoch;
    const exPt = stepVal != null ? exampleByStep.get(Number(stepVal)) : null;
    const usingEx = hasExampleCurve();

    const lossVal = (usingEx && exPt?.loss != null) ? exPt.loss : (d?.loss ?? entry?.loss);
    const valAccNum = d?.val_acc ?? entry?.val_acc;
    const trainAccNum = d?.train_acc ?? entry?.train_acc;

    valStep.textContent = stepVal != null ? String(stepVal) : '—';
    valEpoch.textContent = epochVal != null ? String(epochVal) : '—';
    lblLoss.textContent = usingEx ? 'Example Loss' : 'Error (Loss)';
    legLoss.textContent = usingEx ? 'EXAMPLE LOSS' : 'ERROR (LOSS)';
    legAcc.textContent = usingEx ? 'VAL ACC' : 'ACCURACY';
    valLoss.textContent = fmtNum(lossVal, 3);

    if (exPt && exPt.pred != null) {
      guessCell.style.display = 'flex';
      const conf = exPt.confidence != null ? ` (${(exPt.confidence * 100).toFixed(0)}%)` : '';
      valGuess.textContent = `${exPt.pred}${conf}`;
    } else {
      guessCell.style.display = 'none';
    }

    if (valAccNum != null) {
      lblAcc.textContent = usingEx ? 'Val Acc' : 'Accuracy';
      valAcc.textContent = fmtAcc(valAccNum);
    } else if (trainAccNum != null) {
      lblAcc.textContent = 'Train Acc';
      valAcc.textContent = fmtAcc(trainAccNum);
    } else {
      lblAcc.textContent = usingEx ? 'Val Acc' : 'Accuracy';
      valAcc.textContent = '—';
    }

    const hasSteps = timeline.length > 0;
    prevBtn.disabled = !hasSteps || idx <= 0;
    nextBtn.disabled = !hasSteps || idx >= timeline.length - 1;
    playBtn.disabled = !hasSteps;
  }

  function draw() {
    const rect = trackWrap.getBoundingClientRect();
    const w = Math.max(1, Math.floor(rect.width));
    const h = Math.max(1, Math.floor(rect.height));
    const dpr = window.devicePixelRatio || 1;
    if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
      canvas.width = w * dpr;
      canvas.height = h * dpr;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const paperCell = cssVar('--paper-cell', '#FAF8F3');
    const rule = cssVar('--rule', '#D4CFC3');
    const ink = cssVar('--ink', '#1C1B18');
    const inkFaint = cssVar('--ink-faint', '#8A8579');
    const vermilion = cssVar('--vermilion', '#C94A2E');
    const sage = cssVar('--sage', '#3D6B52');
    const ochre = cssVar('--ochre', '#B8860B');
    const mono = cssVar('--font-mono', 'ui-monospace, monospace');

    ctx.fillStyle = paperCell;
    ctx.fillRect(0, 0, w, h);

    const padL = 8;
    const padR = 8;
    const plotW = Math.max(1, w - padL - padR);
    const rulerY = h - 12;

    // Horizontal hairline ruler baseline
    ctx.strokeStyle = rule;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, rulerY + 0.5);
    ctx.lineTo(w, rulerY + 0.5);
    ctx.stroke();

    if (!timeline.length) {
      ctx.fillStyle = inkFaint;
      ctx.font = `10px ${mono}`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('No recorded steps', w / 2, h / 2 - 4);
      return;
    }

    const n = timeline.length;
    const xFor = (i) => (n === 1 ? padL + plotW / 2 : padL + (i / (n - 1)) * plotW);

    // Subtle epoch bands / ticks
    let lastEpoch = null;
    ctx.font = `9px ${mono}`;
    ctx.textBaseline = 'top';
    let lastLabelX = -100;
    for (let i = 0; i < n; i++) {
      const ep = timeline[i].epoch;
      const x = Math.round(xFor(i)) + 0.5;
      if (ep !== lastEpoch) {
        lastEpoch = ep;
        ctx.strokeStyle = rule;
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, rulerY + 5);
        ctx.stroke();
        if (x - lastLabelX >= 26) {
          ctx.fillStyle = inkFaint;
          ctx.textAlign = 'left';
          ctx.fillText(`E${ep}`, x + 3, rulerY + 2);
          lastLabelX = x;
        }
      } else if (n <= 80 || i % Math.ceil(n / 60) === 0) {
        ctx.strokeStyle = rule;
        ctx.beginPath();
        ctx.moveTo(x, rulerY);
        ctx.lineTo(x, rulerY + 3);
        ctx.stroke();
      }
    }

    // Mini sparkline plot area
    const sparkTop = 5;
    const sparkBot = rulerY - 3;
    const sparkH = Math.max(4, sparkBot - sparkTop);

    // Loss sparkline (vermilion): prefers pinned example loss curve when present
    const useEx = hasExampleCurve();
    const lossSeries = timeline.map((t, i) => {
      if (useEx) {
        const pt = exampleByStep.get(Number(t.step)) || (exampleCurve.length === n ? exampleCurve[i] : null);
        return pt?.loss ?? null;
      }
      return t.loss;
    });
    const losses = lossSeries.filter((v) => v != null && Number.isFinite(v));
    if (losses.length >= 2) {
      const minL = Math.min(...losses);
      const maxL = Math.max(...losses);
      const span = Math.max(1e-6, maxL - minL);
      ctx.strokeStyle = vermilion;
      ctx.lineWidth = useEx ? 1.6 : 1.25;
      ctx.beginPath();
      let started = false;
      for (let i = 0; i < n; i++) {
        const v = lossSeries[i];
        if (v == null || !Number.isFinite(v)) continue;
        const x = xFor(i);
        const y = sparkBot - ((v - minL) / span) * sparkH;
        if (!started) {
          ctx.moveTo(x, y);
          started = true;
        } else {
          ctx.lineTo(x, y);
        }
      }
      ctx.stroke();
    }

    // Accuracy sparkline (sage: prefers val_acc, falls back to train_acc)
    const hasVal = timeline.some((t) => t.val_acc != null && Number.isFinite(t.val_acc));
    const accKey = hasVal ? 'val_acc' : 'train_acc';
    const accs = timeline.map((t) => t[accKey]).filter((v) => v != null && Number.isFinite(v));
    if (accs.length >= 2) {
      const isFrac = Math.max(...accs) <= 1.001;
      const minA = 0;
      const maxA = isFrac ? 1 : 100;
      ctx.strokeStyle = sage;
      ctx.lineWidth = 1.25;
      ctx.beginPath();
      let started = false;
      for (let i = 0; i < n; i++) {
        const v = timeline[i][accKey];
        if (v == null || !Number.isFinite(v)) continue;
        const x = xFor(i);
        const y = sparkBot - Math.max(0, Math.min(1, (v - minA) / (maxA - minA))) * sparkH;
        if (!started) {
          ctx.moveTo(x, y);
          started = true;
        } else {
          ctx.lineTo(x, y);
        }
      }
      ctx.stroke();
    }

    // Hover hairline
    if (hoverIdx >= 0 && hoverIdx < n && !isScrubbing) {
      const hx = Math.round(xFor(hoverIdx)) + 0.5;
      ctx.strokeStyle = inkFaint;
      ctx.setLineDash([2, 2]);
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(hx, 0);
      ctx.lineTo(hx, rulerY);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Active step cursor
    const curIdx = currentTimelineIndex();
    if (curIdx >= 0) {
      const cx = Math.round(xFor(curIdx)) + 0.5;
      ctx.strokeStyle = ochre;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(cx, 0);
      ctx.lineTo(cx, h);
      ctx.stroke();

      // Crisp rectangular thumb on baseline
      ctx.fillStyle = ink;
      ctx.fillRect(cx - 3.5, rulerY - 3, 7, 7);
      ctx.fillStyle = ochre;
      ctx.fillRect(cx - 2, rulerY - 1.5, 4, 4);
    }
  }

  function indexFromEvent(e) {
    if (!timeline.length) return -1;
    const rect = trackWrap.getBoundingClientRect();
    const padL = 8;
    const padR = 8;
    const plotW = Math.max(1, rect.width - padL - padR);
    const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left - padL) / plotW));
    return Math.round(ratio * (timeline.length - 1));
  }

  function emitStepByIndex(idx) {
    if (idx < 0 || idx >= timeline.length) return;
    const target = timeline[idx].step;
    if (liveLocked && isLive && idx < timeline.length - 1) {
      liveLocked = false;
      renderLiveButton();
      onLiveLockChange(false);
    }
    currentStep = target;
    updateReadout();
    draw();
    onStepChange(target);
  }

  prevBtn.addEventListener('click', () => {
    const idx = currentTimelineIndex();
    if (idx > 0) emitStepByIndex(idx - 1);
  });
  nextBtn.addEventListener('click', () => {
    const idx = currentTimelineIndex();
    if (idx >= 0 && idx < timeline.length - 1) emitStepByIndex(idx + 1);
  });
  playBtn.addEventListener('click', () => {
    isPlaying = !isPlaying;
    renderPlayIcon();
    onPlayToggle(isPlaying);
  });
  speedSel.addEventListener('change', () => {
    const spd = parseFloat(speedSel.value) || 1;
    onSpeedChange(spd);
  });
  liveBtn.addEventListener('click', () => {
    liveLocked = !liveLocked;
    renderLiveButton();
    onLiveLockChange(liveLocked);
  });

  trackWrap.addEventListener('pointerdown', (e) => {
    if (!timeline.length) return;
    isScrubbing = true;
    trackWrap.setPointerCapture(e.pointerId);
    emitStepByIndex(indexFromEvent(e));
  });
  trackWrap.addEventListener('pointermove', (e) => {
    const idx = indexFromEvent(e);
    if (isScrubbing) {
      emitStepByIndex(idx);
    } else if (idx !== hoverIdx) {
      hoverIdx = idx;
      draw();
    }
  });
  trackWrap.addEventListener('pointerup', (e) => {
    if (isScrubbing) {
      isScrubbing = false;
      try { trackWrap.releasePointerCapture(e.pointerId); } catch {}
      draw();
    }
  });
  trackWrap.addEventListener('pointerleave', () => {
    if (!isScrubbing && hoverIdx !== -1) {
      hoverIdx = -1;
      draw();
    }
  });

  const ro = new ResizeObserver(() => draw());
  ro.observe(trackWrap);

  renderPlayIcon();
  renderLiveButton();
  updateReadout();
  draw();

  return {
    updateMeta(meta) {
      timeline = extractTimeline(meta);
      if (currentStep == null && timeline.length > 0) {
        currentStep = timeline[0].step;
      }
      updateReadout();
      draw();
    },
    updateStep(stepIdx, stepData, meta) {
      if (meta) {
        timeline = extractTimeline(meta);
      }
      currentStep = stepIdx;
      currentStepData = stepData || null;
      // Append live entry if not present in timeline
      if (stepData && stepIdx != null && !timeline.some((t) => t.step === stepIdx)) {
        timeline.push({
          step: stepData.step ?? stepIdx,
          epoch: stepData.epoch ?? 0,
          loss: stepData.loss ?? null,
          train_acc: stepData.train_acc ?? null,
          val_acc: stepData.val_acc ?? null,
          lr: stepData.lr ?? null,
        });
      }
      updateReadout();
      draw();
    },
    setExampleCurve(points) {
      exampleCurve = Array.isArray(points) ? points : [];
      exampleByStep = new Map();
      for (const p of exampleCurve) {
        if (p && p.step != null) {
          exampleByStep.set(Number(p.step), p);
        }
      }
      updateReadout();
      draw();
    },
    setLive(flag) {
      isLive = Boolean(flag);
      renderLiveButton();
    },
    setPlaying(flag) {
      isPlaying = Boolean(flag);
      renderPlayIcon();
    },
  };
}
