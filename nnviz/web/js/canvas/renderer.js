/**
 * Hybrid WebGL2 + DPR-scaled Canvas2D rendering engine with interactive pan/zoom,
 * semantic zoom LOD callbacks, neuron/weight detail hit-testing, hover crosshair
 * 3-part beginner tooltips, and Guided Pass Tour spotlight support.
 */
import { Camera } from "../camera.js";
import { WeightAtlas } from "./weight_atlas.js";
import { DagLayer, getNodeBox } from "./dag_layer.js";
import { DagTooltip } from "./tooltips.js";

export class GraphRenderer {
  constructor({
    container,
    glCanvas,
    dagCanvas,
    tooltipEl,
    onSelectNode,
    onCameraChange,
    onRenderMode,
    maxNeurons = 12,
    showMath = false,
  }) {
    this.container = container;
    this.glCanvas = glCanvas;
    this.dagCanvas = dagCanvas;
    this.ctx = dagCanvas.getContext("2d");
    this.tooltip = new DagTooltip(tooltipEl);
    this.onSelectNode = onSelectNode || (() => {});
    this.onCameraChange = onCameraChange || (() => {});
    this.onRenderMode = onRenderMode || (() => {});

    this.camera = new Camera();
    this.atlas = new WeightAtlas(glCanvas);
    this.dag = new DagLayer(this.atlas);

    this.graph = null;
    this.stepData = null;
    this.selectedNodeId = null;
    this.hovered = null;
    this.hoveredDetail = null;
    this.flowMode = "both";
    this.maxNeurons = maxNeurons;
    this.showMath = Boolean(showMath);
    this.tourStage = null;
    this.probeLayers = [];

    this.tooltip.setShowMath?.(this.showMath);

    this._dpr = window.devicePixelRatio || 1;
    this._width = 800;
    this._height = 600;
    this._isPanning = false;
    this._dragMoved = false;
    this._lastPointer = { x: 0, y: 0 };
    this._pointerScreen = null;
    this._rafId = null;
    this._lastTs = 0;
    this._timeSec = 0;
    this._active = true;
    this._hasFittedGraph = false;

    this.onRenderMode(this.atlas.mode);
    this._bindEvents();
    this.resize();
    this._startLoop();
  }

  setActive(active) {
    this._active = active;
    if (!active) {
      this.tooltip.hide();
    } else {
      this.resize();
    }
  }

  setGraph(graph, { fit = true } = {}) {
    this.graph = graph;
    this.atlas.clear();
    if (fit && graph?.nodes?.length) {
      this.focusStart(true);
      this._hasFittedGraph = true;
    }
  }

  setStepData(stepData) {
    this.stepData = stepData;
  }

  setSelectedNode(nodeId) {
    this.selectedNodeId = nodeId;
  }

  setFlowMode(mode) {
    this.flowMode = mode;
  }

  setShowMath(bool) {
    this.showMath = Boolean(bool);
    this.tooltip.setShowMath?.(this.showMath);
  }

  setMaxNeurons(n) {
    const val = Math.round(Number(n) || 12);
    this.maxNeurons = Math.max(4, Math.min(32, val));
  }

  setProbeLayers(layers) {
    this.probeLayers = Array.isArray(layers) ? layers : [];
  }

  setTourStage(stage) {
    this.tourStage = stage || null;
    if (this.tourStage) {
      this.hovered = null;
      this.hoveredDetail = null;
      this.tooltip.hide();
      if (this.tourStage.nodeId) {
        this.focusNode(this.tourStage.nodeId, 2.1);
      }
    }
  }

  fitGraph(immediate = false) {
    if (!this.graph?.nodes?.length) return;
    const b = this.dag.computeBounds(this.graph);
    this.camera.fitRect(b.minX, b.minY, b.maxX, b.maxY, 64, immediate, 1.45);
    this._emitCamera();
  }

  /**
   * Frame the opening ~6–7 layers at a large, legible scale (instead of shrinking
   * a 4,000px-wide network down to an unreadable 18% strip).
   */
  focusStart(immediate = false) {
    const nodes = this.graph?.nodes || [];
    if (!nodes.length) return;
    const sorted = [...nodes].sort((a, b) => getNodeBox(a).x - getNodeBox(b).x);
    const slice = sorted.slice(0, Math.min(sorted.length, 7));
    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;
    for (const n of slice) {
      const b = getNodeBox(n);
      minX = Math.min(minX, b.x);
      minY = Math.min(minY, b.y);
      maxX = Math.max(maxX, b.x + b.w);
      maxY = Math.max(maxY, b.y + b.h);
    }
    this.camera.fitRect(minX - 40, minY - 60, maxX + 40, maxY + 60, 88, immediate, 1.15);
    this._emitCamera();
  }

  focusNode(nodeId, maxZoom = 2.4) {
    if (!this.graph || !nodeId) {
      this.fitGraph(false);
      return;
    }
    const node = this.graph.nodes.find((n) => n.id === nodeId);
    if (!node) return;
    const b = getNodeBox(node);
    this.camera.fitRect(b.x, b.y, b.x + b.w, b.y + b.h, 110, false, maxZoom);
    this._emitCamera();
  }

  fitSelectedNode() {
    this.focusNode(this.selectedNodeId, 2.4);
  }

  zoomStep(factor) {
    this.camera.zoomAt(this._width * 0.5, this._height * 0.5, factor, false);
    this._emitCamera();
  }

  resize() {
    const rect = this.container.getBoundingClientRect();
    const w = Math.max(1, Math.floor(rect.width));
    const h = Math.max(1, Math.floor(rect.height));
    const dpr = Math.min(2, window.devicePixelRatio || 1);

    this._width = w;
    this._height = h;
    this._dpr = dpr;

    this.dagCanvas.width = Math.round(w * dpr);
    this.dagCanvas.height = Math.round(h * dpr);
    this.dagCanvas.style.width = `${w}px`;
    this.dagCanvas.style.height = `${h}px`;

    this.glCanvas.style.width = `${w}px`;
    this.glCanvas.style.height = `${h}px`;

    this.camera.setViewport(w, h);
    if (!this._hasFittedGraph && this.graph?.nodes?.length && w > 100 && h > 100) {
      this.focusStart(true);
      this._hasFittedGraph = true;
    }
  }

  _emitCamera() {
    this.onCameraChange({
      zoom: this.camera.targetZoom,
      lod: this.camera.getLod(),
    });
  }

  _getLocalPos(evt) {
    const rect = this.dagCanvas.getBoundingClientRect();
    return {
      x: evt.clientX - rect.left,
      y: evt.clientY - rect.top,
    };
  }

  _bindEvents() {
    this._onResize = () => this.resize();
    window.addEventListener("resize", this._onResize);

    if (typeof ResizeObserver !== "undefined") {
      this._ro = new ResizeObserver(() => this.resize());
      this._ro.observe(this.container);
    }

    this.dagCanvas.addEventListener("pointerdown", (evt) => {
      if (evt.button !== 0 || this.tourStage) return;
      this.dagCanvas.setPointerCapture(evt.pointerId);
      const pos = this._getLocalPos(evt);
      this._isPanning = true;
      this._dragMoved = false;
      this._lastPointer = pos;
      this.container.classList.add("is-panning");
    });

    this.dagCanvas.addEventListener("pointermove", (evt) => {
      if (this.tourStage) {
        this.tooltip.hide();
        return;
      }
      const pos = this._getLocalPos(evt);
      this._pointerScreen = pos;

      if (this._isPanning) {
        const dx = pos.x - this._lastPointer.x;
        const dy = pos.y - this._lastPointer.y;
        if (Math.hypot(dx, dy) > 2) this._dragMoved = true;
        this.camera.panBy(dx, dy, true);
        this._lastPointer = pos;
        this.tooltip.hide();
        return;
      }

      const world = this.camera.screenToWorld(pos.x, pos.y);

      // 1. Check calculated op cells / neuron / weight detail inside zoomed-in layers FIRST
      const detail = this.dag.hitTestDetail(
        world.x,
        world.y,
        this.graph,
        this.stepData,
        this.camera.zoom,
        this.maxNeurons,
        { probeLayers: this.probeLayers, timeSec: this._timeSec }
      );
      this.hoveredDetail = detail;

      if (detail?.type === "formula") {
        this.hovered = null;
        this.container.classList.add("is-hover-node");
        this.tooltip.showFormula?.(detail.formulaInfo, pos.x, pos.y, this._width, this._height);
        return;
      }
      if (detail?.type === "neuron") {
        this.hovered = null;
        this.container.classList.add("is-hover-node");
        this.tooltip.showNeuron?.(detail.node, detail.neuronInfo, pos.x, pos.y, this._width, this._height);
        return;
      }
      if (detail?.type === "weight") {
        this.hovered = null;
        this.container.classList.add("is-hover-node");
        this.tooltip.showWeight?.(detail.weightInfo, pos.x, pos.y, this._width, this._height);
        return;
      }

      // 2. Fallback to node/edge hit-test
      const hit = this.dag.hitTest(this.graph, world.x, world.y, this.camera.zoom);
      this.hovered = hit;

      if (hit?.type === "node") {
        this.container.classList.add("is-hover-node");
        const nodeState = this.stepData?.nodes?.[hit.id] || null;
        this.tooltip.showNode(hit.item, nodeState, pos.x, pos.y, this._width, this._height);
      } else if (hit?.type === "edge") {
        this.container.classList.remove("is-hover-node");
        const gNorm =
          this.stepData?.nodes?.[hit.item.dst]?.g_stats?.l2 ??
          this.stepData?.nodes?.[hit.item.src]?.g_stats?.l2 ??
          null;
        this.tooltip.showEdge(hit.item, hit.srcNode, hit.dstNode, gNorm, pos.x, pos.y, this._width, this._height);
      } else {
        this.container.classList.remove("is-hover-node");
        this.tooltip.hide();
      }
    });

    const endPan = (evt) => {
      if (!this._isPanning) return;
      this._isPanning = false;
      this.container.classList.remove("is-panning");

      if (!this._dragMoved) {
        const pos = this._getLocalPos(evt);
        const world = this.camera.screenToWorld(pos.x, pos.y);
        const hit = this.dag.hitTest(this.graph, world.x, world.y, this.camera.zoom);
        if (hit?.type === "node") {
          this.selectedNodeId = hit.id;
          this.onSelectNode(hit.id);
        } else if (!hit) {
          this.selectedNodeId = null;
          this.onSelectNode(null);
        }
      }
    };

    this.dagCanvas.addEventListener("pointerup", endPan);
    this.dagCanvas.addEventListener("pointercancel", endPan);

    this.dagCanvas.addEventListener("pointerleave", () => {
      this._pointerScreen = null;
      this.hovered = null;
      this.hoveredDetail = null;
      this.container.classList.remove("is-hover-node");
      this.tooltip.hide();
    });

    this.dagCanvas.addEventListener("dblclick", () => {
      if (!this.tourStage) this.fitGraph(false);
    });

    this.dagCanvas.addEventListener(
      "wheel",
      (evt) => {
        if (this.tourStage) return;
        evt.preventDefault();
        const pos = this._getLocalPos(evt);
        const factor = Math.exp(-evt.deltaY * 0.0014);
        this.camera.zoomAt(pos.x, pos.y, factor, false);
        this._emitCamera();
      },
      { passive: false }
    );
  }

  _startLoop() {
    this._lastTs = performance.now();
    const tick = (ts) => {
      const dt = Math.min(0.05, Math.max(0.001, (ts - this._lastTs) / 1000));
      this._lastTs = ts;
      this._timeSec += dt;

      if (this._active) {
        const wasMoving = this.camera.update(dt);
        if (wasMoving) this._emitCamera();

        this.dag.render({
          ctx: this.ctx,
          dpr: this._dpr,
          width: this._width,
          height: this._height,
          camera: this.camera,
          graph: this.graph,
          stepData: this.stepData,
          selectedNodeId: this.selectedNodeId,
          hovered: this.hovered,
          hoveredDetail: this.hoveredDetail,
          flowMode: this.flowMode,
          timeSec: this._timeSec,
          pointerScreen: this._pointerScreen,
          maxNeurons: this.maxNeurons,
          showMath: this.showMath,
          tourStage: this.tourStage,
          probeLayers: this.probeLayers,
        });
      }

      this._rafId = requestAnimationFrame(tick);
    };
    this._rafId = requestAnimationFrame(tick);
  }

  destroy() {
    if (this._rafId !== null) cancelAnimationFrame(this._rafId);
    window.removeEventListener("resize", this._onResize);
    if (this._ro) this._ro.disconnect();
  }
}
