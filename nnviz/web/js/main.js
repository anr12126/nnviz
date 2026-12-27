/**
 * nnviz Web Application Controller (v0.5 pure vector infinite-zoom canvas).
 * Zero-build pure ES modules integrating REST/WS transport, WorldScene infinite-zoom
 * renderer, pinned-example loss curve, 3-part & color-coded formula tooltips,
 * and collapsible Inspector/Features/Optimizer drawer.
 */
import { NnvizTransport } from "./transport.js";
import { GraphRenderer } from "./canvas/renderer.js";
import { attachGlobalTooltips } from "./canvas/tooltips.js";
import { createTimelinePanel } from "./panels/timeline.js";
import { createInspectorPanel } from "./panels/inspector.js";
import { createFeatureFilmPanel } from "./panels/feature_film.js";
import { createOptimizerPanel } from "./panels/optimizer.js";
import { createProbePanel } from "./panels/probe.js";

const state = {
  runs: [],
  runId: null,
  meta: null,
  timeline: [],
  currentStepIdx: 0,
  stepData: null,
  selectedNodeId: null,
  activeLayerIdx: 0,
  activeView: "graph", // graph | probe
  activeDrawer: "inspector", // inspector | features | optimizer
  inspectorOpen: true,
  isPlaying: false,
  playSpeed: 1,
  isLive: false,
  liveLock: true,
  detail: "medium", // low | medium | high | full
  colorMode: "layer", // global | layer
  animPlaying: true,
  animSpeed: 4,
  lastProbeResult: null,
  lastProbeInput: null,
  examples: [],
  exampleIndex: 0,
  exampleDigit: null,
  _probeCache: new Map(),
  _curveCache: new Map(),
  _probeSeq: 0,
  _curveSeq: 0,
  _playTimer: null,
  _toastTimer: null,
};

const els = {
  runSelect: document.getElementById("run-select"),
  statusPill: document.getElementById("status-pill"),
  statusText: document.getElementById("status-text"),
  btnExPrev: document.getElementById("btn-ex-prev"),
  btnExShuffle: document.getElementById("btn-ex-shuffle"),
  btnExNext: document.getElementById("btn-ex-next"),
  exDigitSelect: document.getElementById("ex-digit-select"),
  tabBtns: Array.from(document.querySelectorAll(".tab-btn")),
  btnLayerPrev: document.getElementById("btn-layer-prev"),
  layerSelect: document.getElementById("layer-select"),
  btnLayerNext: document.getElementById("btn-layer-next"),
  zoomOut: document.getElementById("btn-zoom-out"),
  zoomIn: document.getElementById("btn-zoom-in"),
  zoomFit: document.getElementById("btn-zoom-fit"),
  fidelityBtns: Array.from(document.querySelectorAll("#fidelity-controls .seg-btn")),
  btnColorScale: document.getElementById("btn-color-scale"),
  btnAnimToggle: document.getElementById("btn-anim-toggle"),
  animSpeedSelect: document.getElementById("anim-speed-select"),
  zoomReadout: document.getElementById("zoom-readout"),
  btnInspector: document.getElementById("btn-toggle-inspector"),
  inspectorDrawer: document.getElementById("inspector-drawer"),
  drawerTabs: Array.from(document.querySelectorAll(".drawer-tab")),
  drawerPanes: {
    inspector: document.getElementById("drawer-inspector"),
    features: document.getElementById("drawer-features"),
    optimizer: document.getElementById("drawer-optimizer"),
  },
  canvasStack: document.getElementById("canvas-stack"),
  dagCanvas: document.getElementById("dag-canvas"),
  tooltip: document.getElementById("dag-tooltip"),
  canvasEmpty: document.getElementById("canvas-empty"),
  hudModel: document.getElementById("hud-model"),
  toast: document.getElementById("toast-banner"),
  views: {
    graph: document.getElementById("view-graph"),
    probe: document.getElementById("view-probe"),
  },
};

function showToast(message, durationMs = 3800) {
  els.toast.textContent = message;
  els.toast.classList.add("is-visible");
  clearTimeout(state._toastTimer);
  state._toastTimer = setTimeout(() => {
    els.toast.classList.remove("is-visible");
  }, durationMs);
}

function setStatus(label, kind = "idle") {
  els.statusText.textContent = label;
  els.statusPill.classList.remove("is-live", "is-error", "is-offline");
  if (kind === "live") els.statusPill.classList.add("is-live");
  else if (kind === "error") els.statusPill.classList.add("is-error");
  else if (kind === "offline") els.statusPill.classList.add("is-offline");
}

function getTimelineSteps() {
  return state.timeline.map((t) => Number(t.step ?? t.step_index ?? 0));
}

function findNodeIr(nodeId) {
  if (!nodeId || !state.meta?.graph?.nodes) return null;
  return state.meta.graph.nodes.find((n) => n.id === nodeId) || null;
}

function matchGraphNodeForLayer(layer) {
  const nodes = state.meta?.graph?.nodes || [];
  if (!layer || !nodes.length) return null;
  const lid = String(layer.id || "").toLowerCase();
  const lname = String(layer.name || "").toLowerCase();
  const normLid = lid.replace(/[^a-z0-9]/g, "");
  const normLname = lname.replace(/[^a-z0-9]/g, "");
  let hit = nodes.find((n) => {
    const nid = String(n.id || "").toLowerCase();
    const nname = String(n.name || "").toLowerCase();
    return nid === lid || nname === lid || nid === lname || nname === lname;
  });
  if (hit) return hit;
  return (
    nodes.find((n) => {
      const nnid = String(n.id || "").toLowerCase().replace(/[^a-z0-9]/g, "");
      const nnname = String(n.name || "").toLowerCase().replace(/[^a-z0-9]/g, "");
      return (normLid && (nnid === normLid || nnname === normLid)) || (normLname && (nnid === normLname || nnname === normLname));
    }) || null
  );
}

function getProbeLayers() {
  return Array.isArray(state.lastProbeResult?.layers) ? state.lastProbeResult.layers : [];
}

function formatShapeTag(shape) {
  if (!Array.isArray(shape) || !shape.length) return "";
  return ` [${shape.join("×")}]`;
}

function populateLayerSelect() {
  const layers = getProbeLayers();
  els.layerSelect.innerHTML = "";
  if (layers.length === 0) {
    const opt = document.createElement("option");
    opt.value = "0";
    opt.textContent = "Loading layers…";
    els.layerSelect.appendChild(opt);
    return;
  }
  state.activeLayerIdx = Math.max(0, Math.min(layers.length - 1, state.activeLayerIdx));
  for (let i = 0; i < layers.length; i++) {
    const l = layers[i];
    const opt = document.createElement("option");
    opt.value = String(i);
    opt.textContent = `${i + 1}/${layers.length} · ${l.name || l.id || l.op_kind}${formatShapeTag(l.output_shape)}`;
    els.layerSelect.appendChild(opt);
  }
  els.layerSelect.value = String(state.activeLayerIdx);
}

function updateDrawerPanels() {
  if (!state.inspectorOpen) return;
  if (state.activeDrawer === "inspector") {
    const nodeIr = findNodeIr(state.selectedNodeId);
    const nodeState = nodeIr ? state.stepData?.nodes?.[nodeIr.id] || null : null;
    inspectorPanel.update(nodeIr, nodeState, state.stepData);
  } else if (state.activeDrawer === "features") {
    featureFilmPanel.update(state.meta, state.stepData, state.selectedNodeId);
  } else if (state.activeDrawer === "optimizer") {
    optimizerPanel.update(state.meta, state.stepData, state.timeline);
  }
}

function setDrawerTab(tab) {
  if (!els.drawerPanes[tab]) return;
  state.activeDrawer = tab;
  for (const btn of els.drawerTabs) {
    const active = btn.dataset.drawer === tab;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-selected", String(active));
  }
  for (const [k, pane] of Object.entries(els.drawerPanes)) {
    pane.classList.toggle("is-active", k === tab);
  }
  updateDrawerPanels();
}

function setInspectorOpen(open) {
  state.inspectorOpen = Boolean(open);
  els.inspectorDrawer.classList.toggle("is-collapsed", !state.inspectorOpen);
  els.btnInspector.classList.toggle("is-active", state.inspectorOpen);
  els.btnInspector.setAttribute("aria-pressed", String(state.inspectorOpen));
  if (state.inspectorOpen) updateDrawerPanels();
  requestAnimationFrame(() => renderer.resize());
}

function setActiveView(view) {
  if (!els.views[view]) return;
  state.activeView = view;
  for (const btn of els.tabBtns) {
    const active = btn.dataset.view === view;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-selected", String(active));
  }
  for (const [k, pane] of Object.entries(els.views)) {
    pane.classList.toggle("is-active", k === view);
  }
  const isGraph = view === "graph";
  renderer.setActive(isGraph);
  if (view === "probe") {
    probePanel.setStepInfo(state.currentStepIdx, state.stepData?.epoch ?? 0);
    probePanel.setRunAvailable(Boolean(state.runId));
  }
}

function selectLayerIndex(idx, { focus = false } = {}) {
  const layers = getProbeLayers();
  if (!layers.length) return;
  state.activeLayerIdx = Math.max(0, Math.min(layers.length - 1, idx));
  els.layerSelect.value = String(state.activeLayerIdx);
  const layer = layers[state.activeLayerIdx];
  const node = matchGraphNodeForLayer(layer);
  if (node) {
    state.selectedNodeId = node.id;
    updateDrawerPanels();
  }
  if (focus) {
    if (state.activeView !== "graph") setActiveView("graph");
    renderer.focusLayer(state.activeLayerIdx, false);
  }
}

function stepLayer(delta) {
  selectLayerIndex(state.activeLayerIdx + delta, { focus: true });
}

function setDetailLevel(detail) {
  state.detail = detail;
  for (const btn of els.fidelityBtns) {
    btn.classList.toggle("is-active", btn.dataset.detail === detail);
  }
  refreshExamplePrediction();
}

function stopPlayback() {
  state.isPlaying = false;
  clearInterval(state._playTimer);
  state._playTimer = null;
  timelinePanel.setPlaying(false);
}

function startPlayback() {
  const steps = getTimelineSteps();
  if (steps.length <= 1) return;
  state.isPlaying = true;
  timelinePanel.setPlaying(true);
  const intervalMs = Math.max(80, Math.round(520 / state.playSpeed));
  clearInterval(state._playTimer);
  state._playTimer = setInterval(() => {
    const list = getTimelineSteps();
    if (!list.length) return stopPlayback();
    const pos = list.indexOf(state.currentStepIdx);
    loadStep(list[pos >= 0 && pos < list.length - 1 ? pos + 1 : 0]);
  }, intervalMs);
}

function togglePlayback() {
  if (state.isPlaying) stopPlayback();
  else startPlayback();
}

function stepRelative(delta) {
  const list = getTimelineSteps();
  if (!list.length) return;
  const pos = list.indexOf(state.currentStepIdx);
  loadStep(list[pos < 0 ? 0 : Math.max(0, Math.min(list.length - 1, pos + delta))]);
}

// ── Pinned Example Probe + Loss Curve ─────────────────────────────────────────

function currentExample() {
  if (!state.examples.length) return null;
  return state.examples[Math.max(0, Math.min(state.examples.length - 1, state.exampleIndex))];
}

function applyProbeResult(res) {
  state.lastProbeResult = res || null;
  const hasLayers = Array.isArray(res?.layers) && res.layers.length > 0;
  els.canvasEmpty.classList.toggle("is-hidden", hasLayers);
  renderer.setSceneData({ probeResult: res, example: currentExample(), detail: state.detail });
  populateLayerSelect();
}

async function refreshExampleCurve() {
  const ex = currentExample();
  if (!ex || !state.runId) {
    timelinePanel.setExampleCurve?.([]);
    return;
  }
  const cacheKey = `${state.runId}::${ex.id}`;
  if (state._curveCache.has(cacheKey)) {
    timelinePanel.setExampleCurve?.(state._curveCache.get(cacheKey));
    return;
  }
  const seq = ++state._curveSeq;
  try {
    const curve = await transport.getExampleCurve(state.runId, {
      pixels: ex.pixels,
      label: ex.label ?? null,
      normalize: false,
    });
    if (seq !== state._curveSeq) return;
    const pts = Array.isArray(curve?.points) ? curve.points : [];
    state._curveCache.set(cacheKey, pts);
    timelinePanel.setExampleCurve?.(pts);
  } catch {
    if (seq === state._curveSeq) timelinePanel.setExampleCurve?.([]);
  }
}

async function refreshExamplePrediction() {
  const ex = currentExample();
  if (!ex || !state.runId) {
    applyProbeResult(null);
    return;
  }
  const cacheKey = `${state.runId}::${state.currentStepIdx}::${ex.id}::${state.detail}`;
  if (state._probeCache.has(cacheKey)) {
    applyProbeResult(state._probeCache.get(cacheKey));
    return;
  }
  const seq = ++state._probeSeq;
  try {
    const res = await transport.probeStep(state.runId, state.currentStepIdx, {
      pixels: ex.pixels,
      detail: state.detail,
    });
    if (seq !== state._probeSeq) return;
    state._probeCache.set(cacheKey, res);
    if (state._probeCache.size > 96) {
      state._probeCache.delete(state._probeCache.keys().next().value);
    }
    applyProbeResult(res);
  } catch (err) {
    if (seq !== state._probeSeq) return;
    showToast(`Probe failed: ${err.message}`);
  }
}

async function loadExamples({ digit = state.exampleDigit, randomStart = true } = {}) {
  state.exampleDigit = digit;
  try {
    const payload = await transport.getExamples({ digit, count: 40 });
    if (!payload?.available || !Array.isArray(payload.examples) || !payload.examples.length) {
      state.examples = [];
      return;
    }
    state.examples = payload.examples;
    state.exampleIndex = randomStart ? Math.floor(Math.random() * state.examples.length) : 0;
    refreshExamplePrediction();
    refreshExampleCurve();
  } catch {
    state.examples = [];
  }
}

async function shuffleExample() {
  try {
    const payload = await transport.getRandomExample({ digit: state.exampleDigit });
    if (payload?.examples?.length > 0) {
      const picked = payload.examples[0];
      const existing = state.examples.findIndex((e) => e.id === picked.id);
      if (existing >= 0) state.exampleIndex = existing;
      else {
        state.examples.unshift(picked);
        state.exampleIndex = 0;
      }
      refreshExamplePrediction();
      refreshExampleCurve();
      return;
    }
  } catch {
    // Fallback to local random pick
  }
  if (state.examples.length > 1) {
    let next = Math.floor(Math.random() * state.examples.length);
    if (next === state.exampleIndex) next = (next + 1) % state.examples.length;
    state.exampleIndex = next;
    refreshExamplePrediction();
    refreshExampleCurve();
  }
}

function stepExample(delta) {
  if (!state.examples.length) return;
  const n = state.examples.length;
  state.exampleIndex = (state.exampleIndex + delta + n) % n;
  refreshExamplePrediction();
  refreshExampleCurve();
}

// ── Instantiate Core Components ───────────────────────────────────────────────

attachGlobalTooltips(els.tooltip, { getShowMath: () => false });

const renderer = new GraphRenderer({
  container: els.canvasStack,
  dagCanvas: els.dagCanvas,
  tooltipEl: els.tooltip,
  colorMode: state.colorMode,
  animPlaying: state.animPlaying,
  animSpeed: state.animSpeed,
  onSelectLayer: (layer, idx) => {
    if (layer && idx >= 0) {
      selectLayerIndex(idx, { focus: false });
      if (!state.inspectorOpen) setInspectorOpen(true);
    }
  },
  onCameraChange: ({ zoom }) => {
    els.zoomReadout.textContent = zoom < 1 ? `${Math.round(zoom * 100)}%` : `${zoom.toFixed(1)}×`;
  },
});

const timelinePanel = createTimelinePanel(document.getElementById("panel-timeline"), {
  onStepChange: (stepIdx) => {
    stopPlayback();
    loadStep(stepIdx);
  },
  onPlayToggle: () => togglePlayback(),
  onSpeedChange: (speed) => {
    state.playSpeed = Number(speed) || 1;
    if (state.isPlaying) {
      stopPlayback();
      startPlayback();
    }
  },
  onLiveLockChange: (locked) => {
    state.liveLock = Boolean(locked);
  },
});

const inspectorPanel = createInspectorPanel(document.getElementById("panel-inspector"), {
  onJumpToProbe: () => setActiveView("probe"),
});

const featureFilmPanel = createFeatureFilmPanel(document.getElementById("panel-features"), {
  onSelectNode: (nodeId) => {
    state.selectedNodeId = nodeId;
    setDrawerTab("inspector");
  },
});

const optimizerPanel = createOptimizerPanel(document.getElementById("panel-optimizer"), {
  onSelectNode: (nodeId) => {
    state.selectedNodeId = nodeId;
    setDrawerTab("inspector");
  },
});

const probePanel = createProbePanel(document.getElementById("panel-probe"), {
  onProbe: async ({ pixels, target_class, normalize }) => {
    state.lastProbeInput = { pixels, target_class: target_class ?? null, normalize: Boolean(normalize) };
    if (!state.runId) {
      showToast("No active run available to probe.");
      return;
    }
    try {
      const result = await transport.probeStep(state.runId, state.currentStepIdx, {
        pixels,
        target_class: target_class ?? null,
        normalize: Boolean(normalize),
        detail: state.detail,
      });
      probePanel.updateResult(result);
    } catch (err) {
      showToast(err.message || "Probe request failed.");
      probePanel.updateResult({ error: err.message || "Probe unavailable" });
    }
  },
});

async function reRunActiveProbe() {
  if (!state.runId || !state.lastProbeInput) return;
  const { pixels, target_class, normalize } = state.lastProbeInput;
  try {
    const result = await transport.probeStep(state.runId, state.currentStepIdx, {
      pixels,
      target_class: target_class ?? null,
      normalize: Boolean(normalize),
      detail: state.detail,
    });
    probePanel.updateResult(result);
  } catch (err) {
    probePanel.updateResult({ error: err.message || "Probe unavailable" });
  }
}

// ── Transport & Data Loading ──────────────────────────────────────────────────

const transport = new NnvizTransport({
  onWsStatus: (wsStatus) => {
    if (wsStatus === "connected") setStatus(state.isLive ? "LIVE" : "READY", state.isLive ? "live" : "idle");
    else if (wsStatus === "error" && state.isLive) setStatus("WS ERR", "error");
    else if (wsStatus === "closed" && state.isLive) setStatus("RECONNECT", "offline");
  },
  onWsMeta: (meta) => {
    state.isLive = true;
    state.meta = meta;
    state.timeline = Array.isArray(meta.timeline) ? [...meta.timeline] : [];
    setStatus("LIVE", "live");
    applyMeta(meta);
    timelinePanel.setLive(true);
  },
  onWsStep: (stepData) => {
    state.isLive = true;
    setStatus("LIVE", "live");
    timelinePanel.setLive(true);
    const stepNum = stepData.step;
    const summary = {
      step: stepNum,
      epoch: stepData.epoch,
      loss: stepData.loss,
      train_acc: stepData.train_acc,
      val_acc: stepData.val_acc,
      lr: stepData.lr,
    };
    const existingIdx = state.timeline.findIndex((t) => Number(t.step ?? t.step_index) === stepNum);
    if (existingIdx >= 0) state.timeline[existingIdx] = summary;
    else state.timeline.push(summary);
    if (state.meta) {
      state.meta.timeline = state.timeline;
      timelinePanel.updateMeta(state.meta);
    }
    if (state.liveLock) applyStepData(stepNum, stepData);
  },
});

function applyMeta(meta) {
  const modelName = meta.model_name || meta.run_name || "MODEL";
  const params = meta.total_params ?? meta.graph?.total_params;
  els.hudModel.innerHTML = `${modelName}${params ? ` · <strong>${params.toLocaleString()}</strong> params` : ""}`;
  timelinePanel.updateMeta(meta);
  probePanel.setRunAvailable(Boolean(state.runId));
  if (!state.selectedNodeId && meta.graph?.nodes?.length) {
    state.selectedNodeId = (meta.graph.nodes.find((n) => n.params > 0) || meta.graph.nodes[0]).id;
  }
  updateDrawerPanels();
}

function applyStepData(stepIdx, stepData) {
  state.currentStepIdx = stepIdx;
  state.stepData = stepData;
  timelinePanel.updateStep(stepIdx, stepData, state.meta);
  probePanel.setStepInfo(stepIdx, stepData?.epoch ?? 0);
  updateDrawerPanels();
  refreshExamplePrediction();
  if (state.activeView === "probe" && state.lastProbeInput) {
    reRunActiveProbe();
  }
}

async function loadStep(stepIdx) {
  if (!state.runId) return;
  try {
    const stepData = await transport.getStep(state.runId, stepIdx);
    applyStepData(stepIdx, stepData);
  } catch (err) {
    showToast(`Failed to load step ${stepIdx}: ${err.message}`);
  }
}

async function selectRun(runId) {
  if (!runId) return;
  stopPlayback();
  state.runId = runId;
  state.selectedNodeId = null;
  state.stepData = null;
  state.lastProbeResult = null;
  state.activeLayerIdx = 0;
  els.runSelect.value = runId;
  transport.clearCache();
  state._probeCache.clear();
  state._curveCache.clear();
  populateLayerSelect();

  try {
    const meta = await transport.getRunMeta(runId);
    state.meta = meta;
    state.timeline = Array.isArray(meta.timeline) ? [...meta.timeline] : [];
    state.isLive = false;
    timelinePanel.setLive(false);
    setStatus("READY", "idle");
    applyMeta(meta);

    const steps = getTimelineSteps();
    if (steps.length > 0) await loadStep(steps[steps.length - 1]);
    refreshExampleCurve();
  } catch (err) {
    showToast(`Could not load run: ${err.message}`);
    setStatus("ERROR", "error");
  }
}

function populateRunSelect(runs) {
  els.runSelect.innerHTML = "";
  if (!runs.length) {
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = "No runs found";
    els.runSelect.appendChild(opt);
    return;
  }
  for (const r of runs) {
    const opt = document.createElement("option");
    opt.value = r.id;
    const steps = r.step_count ? ` (${r.step_count} steps)` : "";
    opt.textContent = `${r.name || r.model_name || r.id}${steps}`;
    els.runSelect.appendChild(opt);
  }
}

// ── Event Wiring ──────────────────────────────────────────────────────────────

els.runSelect.addEventListener("change", (evt) => selectRun(evt.target.value));
els.btnExPrev.addEventListener("click", () => stepExample(-1));
els.btnExShuffle.addEventListener("click", () => shuffleExample());
els.btnExNext.addEventListener("click", () => stepExample(1));
els.exDigitSelect.addEventListener("change", (evt) => {
  loadExamples({ digit: evt.target.value === "all" ? null : Number(evt.target.value), randomStart: true });
});

for (const btn of els.tabBtns) {
  btn.addEventListener("click", () => setActiveView(btn.dataset.view));
}

els.btnLayerPrev.addEventListener("click", () => stepLayer(-1));
els.btnLayerNext.addEventListener("click", () => stepLayer(1));
els.layerSelect.addEventListener("change", (evt) => selectLayerIndex(Number(evt.target.value) || 0, { focus: true }));
els.zoomOut?.addEventListener("click", () => {
  renderer._userMovedCamera = true;
  renderer.zoomStep(0.75);
});
els.zoomIn?.addEventListener("click", () => {
  renderer._userMovedCamera = true;
  renderer.zoomStep(1.35);
});
els.zoomFit.addEventListener("click", () => {
  renderer._userMovedCamera = false;
  renderer.fitAll(false);
});

for (const btn of els.fidelityBtns) {
  btn.addEventListener("click", () => setDetailLevel(btn.dataset.detail));
}

els.btnColorScale.addEventListener("click", () => {
  state.colorMode = state.colorMode === "global" ? "layer" : "global";
  renderer.setColorMode(state.colorMode);
  const isPerLayer = state.colorMode === "layer";
  els.btnColorScale.textContent = isPerLayer ? "Per-Layer" : "Global";
  els.btnColorScale.classList.toggle("is-active", isPerLayer);
  els.btnColorScale.setAttribute("aria-pressed", String(isPerLayer));
});

els.btnAnimToggle.addEventListener("click", () => {
  state.animPlaying = !state.animPlaying;
  renderer.setAnimPlaying(state.animPlaying);
  els.btnAnimToggle.classList.toggle("is-active", state.animPlaying);
  els.btnAnimToggle.setAttribute("aria-pressed", String(state.animPlaying));
});

els.animSpeedSelect?.addEventListener("change", (evt) => {
  state.animSpeed = Number(evt.target.value) || 4;
  renderer.setAnimSpeed(state.animSpeed);
});

els.btnInspector.addEventListener("click", () => setInspectorOpen(!state.inspectorOpen));
for (const btn of els.drawerTabs) {
  btn.addEventListener("click", () => setDrawerTab(btn.dataset.drawer));
}

window.addEventListener("keydown", (evt) => {
  const tag = evt.target?.tagName?.toLowerCase();
  if (tag === "input" || tag === "textarea" || tag === "select") return;

  if (evt.code === "Space") {
    evt.preventDefault();
    togglePlayback();
  } else if (evt.key === "ArrowLeft") {
    evt.preventDefault();
    stepRelative(-1);
  } else if (evt.key === "ArrowRight") {
    evt.preventDefault();
    stepRelative(1);
  } else if (evt.key === "r" || evt.key === "R") {
    renderer.fitAll(false);
  } else if (evt.key === "i" || evt.key === "I") {
    setInspectorOpen(!state.inspectorOpen);
  } else if (evt.key === "1") {
    setActiveView("graph");
  } else if (evt.key === "2") {
    setActiveView("probe");
  } else if (evt.key === "+" || evt.key === "=") {
    renderer.zoomStep(1.25);
  } else if (evt.key === "-") {
    renderer.zoomStep(0.8);
  } else if (evt.key === "Escape") {
    renderer.clearLock();
  }
});

// ── Boot ──────────────────────────────────────────────────────────────────────

async function boot() {
  // Connect live WebSocket immediately so --reload works even while large runs load
  transport.connectLive();
  inspectorPanel.update(null, null, null);
  timelinePanel.updateMeta({ timeline: [] });
  populateLayerSelect();

  try {
    const runs = await transport.listRuns();
    state.runs = runs;
    populateRunSelect(runs);
    if (runs.length > 0) {
      await selectRun(runs[0].id);
      await loadExamples({ randomStart: true });
    } else {
      setStatus("NO RUNS", "offline");
    }
  } catch {
    setStatus("OFFLINE", "offline");
  }
}

boot();
