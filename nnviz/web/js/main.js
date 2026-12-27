/**
 * nnviz Web Application Controller (v0.3 real-data fullscreen layer stage).
 * Zero-build pure ES modules integrating REST/WS transport, hybrid WebGL2/Canvas2D
 * DAG renderer, live Input->Output bookend cards, fullscreen Layer Stage,
 * 3-part plain-English tooltips, and all 5 panels.
 */
import { NnvizTransport } from "./transport.js";
import { GraphRenderer } from "./canvas/renderer.js";
import { attachGlobalTooltips } from "./canvas/tooltips.js";
import { createLayerStage } from "./layer_stage.js";
import { createIOStage } from "./io_stage.js";
import { createTimelinePanel } from "./panels/timeline.js";
import { createInspectorPanel } from "./panels/inspector.js";
import { createFeatureFilmPanel } from "./panels/feature_film.js";
import { createOptimizerPanel } from "./panels/optimizer.js";
import { createProbePanel } from "./panels/probe.js";

const ONBOARDING_KEY = "nnviz_onboarding_dismissed_v3";

const state = {
  runs: [],
  runId: null,
  meta: null,
  timeline: [],
  currentStepIdx: 0,
  stepData: null,
  selectedNodeId: null,
  activeView: "graph", // graph | features | optimizer | probe
  flowMode: "both",
  inspectorOpen: true,
  isPlaying: false,
  playSpeed: 1,
  isLive: false,
  liveLock: true,
  maxNeurons: 12,
  // v0.3 Fullscreen Layer Stage state
  layerStageOpen: false,
  activeLayerIdx: 0,
  detailScale: 10,
  lastProbeResult: null,
  // Live example cards state
  examples: [],
  exampleIndex: 0,
  exampleDigit: null,
  _probeCache: new Map(),
  _probeSeq: 0,
  _playTimer: null,
  _toastTimer: null,
};

// DOM references
const els = {
  runSelect: document.getElementById("run-select"),
  statusPill: document.getElementById("status-pill"),
  statusText: document.getElementById("status-text"),
  tabBtns: Array.from(document.querySelectorAll(".tab-btn")),
  btnLayerPrev: document.getElementById("btn-layer-prev"),
  layerSelect: document.getElementById("layer-select"),
  btnLayerNext: document.getElementById("btn-layer-next"),
  btnLayerOpen: document.getElementById("btn-layer-open"),
  layerStageHost: document.getElementById("layer-stage-host"),
  neuronSliderWrap: document.getElementById("neuron-slider-wrap"),
  neuronSlider: document.getElementById("neuron-slider"),
  neuronSliderVal: document.getElementById("neuron-slider-val"),
  flowBtns: Array.from(document.querySelectorAll("#flow-controls .seg-btn")),
  flowControls: document.getElementById("flow-controls"),
  zoomControls: document.getElementById("zoom-controls"),
  zoomIn: document.getElementById("btn-zoom-in"),
  zoomOut: document.getElementById("btn-zoom-out"),
  zoomFit: document.getElementById("btn-zoom-fit"),
  zoomReadout: document.getElementById("zoom-readout"),
  btnInspector: document.getElementById("btn-toggle-inspector"),
  inspectorDrawer: document.getElementById("inspector-drawer"),
  canvasStack: document.getElementById("canvas-stack"),
  glCanvas: document.getElementById("gl-canvas"),
  dagCanvas: document.getElementById("dag-canvas"),
  tooltip: document.getElementById("dag-tooltip"),
  onboardingBanner: document.getElementById("onboarding-banner"),
  btnDismissOnboarding: document.getElementById("btn-dismiss-onboarding"),
  ioInputHost: document.getElementById("io-input-host"),
  ioOutputHost: document.getElementById("io-output-host"),
  canvasEmpty: document.getElementById("canvas-empty"),
  hudModel: document.getElementById("hud-model"),
  hudLod: document.getElementById("hud-lod"),
  hudRenderMode: document.getElementById("hud-render-mode"),
  toast: document.getElementById("toast-banner"),
  views: {
    graph: document.getElementById("view-graph"),
    features: document.getElementById("view-features"),
    optimizer: document.getElementById("view-optimizer"),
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

function dismissOnboarding() {
  els.onboardingBanner.classList.add("is-hidden");
  try {
    window.localStorage.setItem(ONBOARDING_KEY, "1");
  } catch {
    // Ignore storage restrictions
  }
}

try {
  if (window.localStorage.getItem(ONBOARDING_KEY) === "1") {
    els.onboardingBanner.classList.add("is-hidden");
  }
} catch {
  // Ignore
}

function findNodeIr(nodeId) {
  if (!nodeId || !state.meta?.graph?.nodes) return null;
  return state.meta.graph.nodes.find((n) => n.id === nodeId) || null;
}

function getTimelineSteps() {
  return state.timeline.map((t) => Number(t.step ?? t.step_index ?? 0));
}

function getProbeLayers() {
  const layers = state.lastProbeResult?.layers;
  return Array.isArray(layers) ? layers : [];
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
    opt.textContent = "No layers yet";
    els.layerSelect.appendChild(opt);
    return;
  }
  const total = layers.length;
  state.activeLayerIdx = Math.max(0, Math.min(total - 1, state.activeLayerIdx));
  for (let i = 0; i < total; i++) {
    const layer = layers[i];
    const opt = document.createElement("option");
    opt.value = String(i);
    const label = layer.name || layer.id || layer.module_type || `Layer ${i + 1}`;
    opt.textContent = `${i + 1}/${total} · ${label}${formatShapeTag(layer.output_shape)}`;
    els.layerSelect.appendChild(opt);
  }
  els.layerSelect.value = String(state.activeLayerIdx);
}

function syncLayerStage() {
  const layers = getProbeLayers();
  layerStage.update({
    layers,
    activeIndex: state.activeLayerIdx,
    example: currentExample(),
    probeResult: state.lastProbeResult,
    detailScale: state.detailScale,
    stepIdx: state.currentStepIdx,
    epoch: state.stepData?.epoch ?? 0,
    modelName: state.meta?.model_name || state.meta?.run_name || "nnviz",
  });
}

function focusLayerIndex(layerIdx = state.activeLayerIdx) {
  const nodes = state.meta?.graph?.nodes || [];
  const layers = getProbeLayers();
  if (nodes.length === 0) return;

  if (state.activeView !== "graph") setActiveView("graph");
  dismissOnboarding();
  stopPlayback();

  if (layers.length > 0) {
    state.activeLayerIdx = Math.max(0, Math.min(layers.length - 1, layerIdx));
    els.layerSelect.value = String(state.activeLayerIdx);
    const layer = layers[state.activeLayerIdx];
    const matchNode = findNodeForLayer(layer, nodes);
    if (matchNode) {
      state.selectedNodeId = matchNode.id;
      renderer.setSelectedNode(matchNode.id);
      updateInspector();
      renderer.focusNode(matchNode.id, 3.0);
      return;
    }
  }

  // Fallback directly to graph node index if no probe layer matched
  const idx = Math.max(0, Math.min(nodes.length - 1, layerIdx));
  state.activeLayerIdx = idx;
  const node = nodes[idx];
  state.selectedNodeId = node.id;
  renderer.setSelectedNode(node.id);
  updateInspector();
  renderer.focusNode(node.id, 3.0);
}

function findNodeForLayer(layer, nodes) {
  if (!layer || !nodes?.length) return null;
  const lid = String(layer.id || "").toLowerCase();
  const lname = String(layer.name || "").toLowerCase();
  const normLid = lid.replace(/[^a-z0-9]/g, "");
  const normLname = lname.replace(/[^a-z0-9]/g, "");

  let match = nodes.find((n) => {
    const nid = String(n.id || "").toLowerCase();
    const nname = String(n.name || "").toLowerCase();
    return nid === lid || nname === lid || nid === lname || nname === lname;
  });
  if (match) return match;

  match = nodes.find((n) => {
    const nnid = String(n.id || "").toLowerCase().replace(/[^a-z0-9]/g, "");
    const nnname = String(n.name || "").toLowerCase().replace(/[^a-z0-9]/g, "");
    return (
      (normLid && (nnid === normLid || nnname === normLid || nnid.endsWith(normLid))) ||
      (normLname && (nnid === normLname || nnname === normLname || nnid.endsWith(normLname)))
    );
  });
  return match || null;
}

function openLayerStage(layerIdx = state.activeLayerIdx) {
  // v0.4: unified single zoomable graph — smoothly fly & zoom camera straight to the layer
  focusLayerIndex(layerIdx);
}

function closeLayerStage() {
  state.layerStageOpen = false;
  els.btnLayerOpen.classList.remove("is-active");
  els.layerStageHost.classList.add("is-hidden");
  layerStage.setVisible(false);
  renderer.fitGraph(false);
}

function stepLayer(delta) {
  const layers = getProbeLayers();
  const total = layers.length || (state.meta?.graph?.nodes?.length || 0);
  if (total === 0) return;
  const next = Math.max(0, Math.min(total - 1, state.activeLayerIdx + delta));
  focusLayerIndex(next);
}

function findLayerIndexForNode(nodeId) {
  if (!nodeId) return -1;
  const layers = getProbeLayers();
  if (!layers.length) return -1;
  const node = findNodeIr(nodeId);
  const candidates = [nodeId, node?.name].filter(Boolean).map((s) => String(s).toLowerCase());

  // Exact match on id or name
  let idx = layers.findIndex((l) => {
    const lid = String(l.id || "").toLowerCase();
    const lname = String(l.name || "").toLowerCase();
    return candidates.includes(lid) || candidates.includes(lname);
  });
  if (idx >= 0) return idx;

  // Substring / suffix match (FX names often use dots vs underscores)
  idx = layers.findIndex((l) => {
    const lid = String(l.id || "").toLowerCase().replace(/[^a-z0-9]/g, "");
    const lname = String(l.name || "").toLowerCase().replace(/[^a-z0-9]/g, "");
    return candidates.some((c) => {
      const norm = c.replace(/[^a-z0-9]/g, "");
      return norm && (lid === norm || lname === norm || lid.endsWith(norm) || norm.endsWith(lid));
    });
  });
  return idx;
}

function updateInspector() {
  const nodeIr = findNodeIr(state.selectedNodeId);
  const nodeState = nodeIr ? state.stepData?.nodes?.[nodeIr.id] || null : null;
  inspectorPanel.update(nodeIr, nodeState, state.stepData);
}

function updateActiveViewPanels() {
  if (state.activeView === "features") {
    featureFilmPanel.update(state.meta, state.stepData, state.selectedNodeId);
  } else if (state.activeView === "optimizer") {
    optimizerPanel.update(state.meta, state.stepData, state.timeline);
  } else if (state.activeView === "probe") {
    probePanel.setStepInfo(state.currentStepIdx, state.stepData?.epoch ?? 0);
    probePanel.setRunAvailable(Boolean(state.runId));
  }
}

function selectNode(nodeId, { openStage = false } = {}) {
  state.selectedNodeId = nodeId;
  renderer.setSelectedNode(nodeId);
  updateInspector();
  if (nodeId && !state.inspectorOpen) {
    setInspectorOpen(true);
  }
  if (state.activeView === "features") {
    featureFilmPanel.update(state.meta, state.stepData, state.selectedNodeId);
  }
  if (openStage && nodeId) {
    const layerIdx = findLayerIndexForNode(nodeId);
    if (layerIdx >= 0) {
      state.activeLayerIdx = layerIdx;
      els.layerSelect.value = String(layerIdx);
    }
    renderer.focusNode(nodeId, 3.0);
  }
}

function setInspectorOpen(open) {
  state.inspectorOpen = Boolean(open);
  els.inspectorDrawer.classList.toggle("is-collapsed", !state.inspectorOpen);
  els.btnInspector.classList.toggle("is-active", state.inspectorOpen);
  els.btnInspector.setAttribute("aria-pressed", String(state.inspectorOpen));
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

  for (const [key, pane] of Object.entries(els.views)) {
    pane.classList.toggle("is-active", key === view);
  }

  const isGraph = view === "graph";
  els.flowControls.style.display = isGraph ? "" : "none";
  els.zoomControls.style.display = isGraph ? "" : "none";
  els.neuronSliderWrap.style.display = isGraph ? "" : "none";
  renderer.setActive(isGraph);
  ioStage.setVisible(isGraph && state.examples.length > 0);

  updateActiveViewPanels();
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
    if (list.length === 0) return stopPlayback();
    const pos = list.indexOf(state.currentStepIdx);
    const nextPos = pos >= 0 && pos < list.length - 1 ? pos + 1 : 0;
    loadStep(list[nextPos]);
  }, intervalMs);
}

function togglePlayback() {
  if (state.isPlaying) stopPlayback();
  else startPlayback();
}

function stepRelative(delta) {
  const list = getTimelineSteps();
  if (list.length === 0) return;
  const pos = list.indexOf(state.currentStepIdx);
  const targetPos = pos < 0 ? 0 : Math.max(0, Math.min(list.length - 1, pos + delta));
  loadStep(list[targetPos]);
}

// ── Live Input -> Output Bookend Example Helpers ──────────────────────────────

function currentExample() {
  if (!state.examples.length) return null;
  const idx = Math.max(0, Math.min(state.examples.length - 1, state.exampleIndex));
  return state.examples[idx];
}

function applyProbeResult(res, { stepIdx, epoch, errorMessage } = {}) {
  state.lastProbeResult = res || null;
  renderer.setProbeLayers(Array.isArray(res?.layers) ? res.layers : []);
  ioStage.updatePrediction(res, { stepIdx, epoch, errorMessage });
  populateLayerSelect();
  if (state.layerStageOpen) {
    syncLayerStage();
  }
}

async function refreshExamplePrediction() {
  const ex = currentExample();
  const stepIdx = state.currentStepIdx;
  const epoch = state.stepData?.epoch ?? 0;
  if (!ex || !state.runId) {
    applyProbeResult(null, { stepIdx, epoch });
    return;
  }
  const cacheKey = `${state.runId}::${stepIdx}::${ex.id}`;
  if (state._probeCache.has(cacheKey)) {
    applyProbeResult(state._probeCache.get(cacheKey), { stepIdx, epoch });
    return;
  }

  const seq = ++state._probeSeq;
  ioStage.setLoading(stepIdx);
  try {
    const res = await transport.probeStep(state.runId, stepIdx, { pixels: ex.pixels });
    if (seq !== state._probeSeq) return;
    state._probeCache.set(cacheKey, res);
    if (state._probeCache.size > 120) {
      const oldest = state._probeCache.keys().next().value;
      state._probeCache.delete(oldest);
    }
    applyProbeResult(res, { stepIdx, epoch });
  } catch (err) {
    if (seq !== state._probeSeq) return;
    applyProbeResult(null, { stepIdx, epoch, errorMessage: err.message });
  }
}

async function loadExamples({ digit = state.exampleDigit, randomStart = true } = {}) {
  state.exampleDigit = digit;
  try {
    const payload = await transport.getExamples({ digit, count: 40 });
    if (!payload?.available || !Array.isArray(payload.examples) || payload.examples.length === 0) {
      state.examples = [];
      ioStage.updateExample(null);
      ioStage.setVisible(false);
      return;
    }
    state.examples = payload.examples;
    state.exampleIndex = randomStart ? Math.floor(Math.random() * state.examples.length) : 0;
    ioStage.updateExample(currentExample(), { position: state.exampleIndex, total: state.examples.length });
    ioStage.setVisible(state.activeView === "graph");
    refreshExamplePrediction();
  } catch {
    state.examples = [];
    ioStage.setVisible(false);
  }
}

async function shuffleExample() {
  try {
    const payload = await transport.getRandomExample({ digit: state.exampleDigit });
    if (payload?.examples?.length > 0) {
      const picked = payload.examples[0];
      const existing = state.examples.findIndex((e) => e.id === picked.id);
      if (existing >= 0) {
        state.exampleIndex = existing;
      } else {
        state.examples.unshift(picked);
        state.exampleIndex = 0;
      }
      ioStage.updateExample(currentExample(), { position: state.exampleIndex, total: state.examples.length });
      refreshExamplePrediction();
      return;
    }
  } catch {
    // Fallback to local random pick
  }
  if (state.examples.length > 1) {
    let next = Math.floor(Math.random() * state.examples.length);
    if (next === state.exampleIndex) next = (next + 1) % state.examples.length;
    state.exampleIndex = next;
    ioStage.updateExample(currentExample(), { position: state.exampleIndex, total: state.examples.length });
    refreshExamplePrediction();
  }
}

function stepExample(delta) {
  if (!state.examples.length) return;
  const n = state.examples.length;
  state.exampleIndex = (state.exampleIndex + delta + n) % n;
  ioStage.updateExample(currentExample(), { position: state.exampleIndex, total: n });
  refreshExamplePrediction();
}

// ── Instantiate Core Components ───────────────────────────────────────────────

attachGlobalTooltips(els.tooltip, {
  getShowMath: () => false,
});

const renderer = new GraphRenderer({
  container: els.canvasStack,
  glCanvas: els.glCanvas,
  dagCanvas: els.dagCanvas,
  tooltipEl: els.tooltip,
  maxNeurons: state.maxNeurons,
  showMath: false,
  onSelectNode: (nodeId) => selectNode(nodeId, { openStage: Boolean(nodeId) }),
  onCameraChange: ({ zoom, lod }) => {
    els.zoomReadout.textContent = `${Math.round(zoom * 100)}%`;
    els.hudLod.innerHTML = `LOD <strong>${lod.toUpperCase()}</strong>`;
  },
  onRenderMode: (mode) => {
    els.hudRenderMode.textContent = mode;
  },
});

const layerStage = createLayerStage(els.layerStageHost, {
  onPrev: () => stepLayer(-1),
  onNext: () => stepLayer(1),
  onSelectLayer: (idx) => {
    const layers = getProbeLayers();
    if (!layers.length) return;
    state.activeLayerIdx = Math.max(0, Math.min(layers.length - 1, Number(idx) || 0));
    els.layerSelect.value = String(state.activeLayerIdx);
    syncLayerStage();
  },
  onDetailChange: (val) => {
    const n = Math.max(4, Math.min(32, Math.round(Number(val) || 10)));
    state.detailScale = n;
    syncLayerStage();
  },
  onClose: () => closeLayerStage(),
});
layerStage.setVisible(false);

const ioStage = createIOStage(els.ioInputHost, els.ioOutputHost, {
  onShuffle: () => shuffleExample(),
  onPrev: () => stepExample(-1),
  onNext: () => stepExample(1),
  onDigitChange: (digit) => loadExamples({ digit, randomStart: true }),
  onOpenProbe: () => setActiveView("probe"),
});
ioStage.setVisible(false);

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
  onSelectNode: (nodeId) => selectNode(nodeId),
});

const optimizerPanel = createOptimizerPanel(document.getElementById("panel-optimizer"), {
  onSelectNode: (nodeId) => {
    selectNode(nodeId);
    setActiveView("graph");
    requestAnimationFrame(() => renderer.fitSelectedNode());
  },
});

const probePanel = createProbePanel(document.getElementById("panel-probe"), {
  onProbe: async ({ pixels, target_class }) => {
    if (!state.runId) {
      showToast("No active run available to probe.");
      return;
    }
    try {
      const result = await transport.probeStep(state.runId, state.currentStepIdx, {
        pixels,
        target_class: target_class ?? null,
      });
      probePanel.updateResult(result);
    } catch (err) {
      showToast(err.message || "Probe request failed.");
      probePanel.updateResult({ error: err.message || "Probe unavailable" });
    }
  },
});

// ── Transport & Data Loading ──────────────────────────────────────────────────

const transport = new NnvizTransport({
  onWsStatus: (wsStatus) => {
    if (wsStatus === "connected") {
      if (state.isLive) setStatus("LIVE", "live");
      else setStatus("READY", "idle");
    } else if (wsStatus === "error") {
      if (state.isLive) setStatus("WS ERR", "error");
    } else if (wsStatus === "closed" && state.isLive) {
      setStatus("RECONNECT", "offline");
    }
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

    if (state.liveLock) {
      applyStepData(stepNum, stepData);
    }
  },
});

function applyMeta(meta) {
  const modelName = meta.model_name || meta.run_name || "MODEL";
  const params = meta.total_params ?? meta.graph?.total_params;
  els.hudModel.innerHTML = `${modelName}${params ? ` · <strong>${params.toLocaleString()}</strong> params` : ""}`;
  els.canvasEmpty.classList.toggle("is-hidden", Boolean(meta.graph?.nodes?.length));

  renderer.setGraph(meta.graph || null, { fit: true });
  timelinePanel.updateMeta(meta);
  probePanel.setRunAvailable(Boolean(state.runId));

  if (!state.selectedNodeId && meta.graph?.nodes?.length) {
    const firstParam = meta.graph.nodes.find((n) => n.params > 0) || meta.graph.nodes[0];
    state.selectedNodeId = firstParam.id;
    renderer.setSelectedNode(firstParam.id);
  }
  updateInspector();
  updateActiveViewPanels();
}

function applyStepData(stepIdx, stepData) {
  state.currentStepIdx = stepIdx;
  state.stepData = stepData;
  renderer.setStepData(stepData);
  timelinePanel.updateStep(stepIdx, stepData, state.meta);
  updateInspector();
  updateActiveViewPanels();
  refreshExamplePrediction();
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
    if (steps.length > 0) {
      await loadStep(steps[steps.length - 1]);
    }
  } catch (err) {
    showToast(`Could not load run: ${err.message}`);
    setStatus("ERROR", "error");
  }
}

function populateRunSelect(runs) {
  els.runSelect.innerHTML = "";
  if (runs.length === 0) {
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

// ── UI Event Wiring ───────────────────────────────────────────────────────────

els.runSelect.addEventListener("change", (evt) => {
  selectRun(evt.target.value);
});

els.btnLayerPrev.addEventListener("click", () => {
  stepLayer(-1);
});

els.btnLayerNext.addEventListener("click", () => {
  stepLayer(1);
});

els.layerSelect.addEventListener("change", (evt) => {
  focusLayerIndex(Number(evt.target.value) || 0);
});

els.btnLayerOpen.addEventListener("click", () => {
  focusLayerIndex(state.activeLayerIdx);
});

els.neuronSlider.addEventListener("input", (evt) => {
  const val = Number(evt.target.value) || 12;
  state.maxNeurons = val;
  els.neuronSliderVal.textContent = String(val);
  renderer.setMaxNeurons(val);
});

els.btnDismissOnboarding.addEventListener("click", () => dismissOnboarding());

for (const btn of els.tabBtns) {
  btn.addEventListener("click", () => setActiveView(btn.dataset.view));
}

for (const btn of els.flowBtns) {
  btn.addEventListener("click", () => {
    const mode = btn.dataset.flow;
    state.flowMode = mode;
    renderer.setFlowMode(mode);
    for (const b of els.flowBtns) {
      b.classList.toggle("is-active", b === btn);
    }
  });
}

els.zoomIn.addEventListener("click", () => renderer.zoomStep(1.25));
els.zoomOut.addEventListener("click", () => renderer.zoomStep(0.8));
els.zoomFit.addEventListener("click", () => renderer.fitGraph(false));
els.btnInspector.addEventListener("click", () => setInspectorOpen(!state.inspectorOpen));

// Global keyboard shortcuts
window.addEventListener("keydown", (evt) => {
  const tag = evt.target?.tagName?.toLowerCase();
  if (tag === "input" || tag === "textarea" || tag === "select") return;

  if (state.layerStageOpen) {
    if (evt.key === "Escape") {
      evt.preventDefault();
      closeLayerStage();
      return;
    }
    if (evt.key === "ArrowLeft") {
      evt.preventDefault();
      stepLayer(-1);
      return;
    }
    if (evt.key === "ArrowRight") {
      evt.preventDefault();
      stepLayer(1);
      return;
    }
    return;
  }

  if (evt.key === "Enter" && state.activeView === "graph") {
    evt.preventDefault();
    const layerIdx = findLayerIndexForNode(state.selectedNodeId);
    focusLayerIndex(layerIdx >= 0 ? layerIdx : state.activeLayerIdx);
    return;
  }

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
    renderer.fitGraph(false);
  } else if (evt.key === "f" || evt.key === "F") {
    renderer.fitSelectedNode();
  } else if (evt.key === "i" || evt.key === "I") {
    setInspectorOpen(!state.inspectorOpen);
  } else if (evt.key === "1") {
    setActiveView("graph");
  } else if (evt.key === "2") {
    setActiveView("features");
  } else if (evt.key === "3") {
    setActiveView("optimizer");
  } else if (evt.key === "4") {
    setActiveView("probe");
  } else if (evt.key === "+" || evt.key === "=") {
    renderer.zoomStep(1.2);
  } else if (evt.key === "-") {
    renderer.zoomStep(0.83);
  }
});

// ── Boot ──────────────────────────────────────────────────────────────────────

async function boot() {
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

  transport.connectLive();
}

boot();
