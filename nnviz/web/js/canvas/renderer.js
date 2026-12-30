/**
 * Pure DPR-scaled Canvas2D infinite-zoom renderer driving `WorldScene` exclusively.
 * Zero WebGL hacks, zero animations — renders strictly on demand for silky performance
 * and 0% idle CPU/GPU usage on warm drafting paper.
 */
import { Camera } from "../camera.js";
import { WorldScene } from "./world_scene.js";
import { DagTooltip } from "./tooltips.js";

function sameHit(a, b) {
  if (a === b) return true;
  if (!a || !b) return false;
  return (
    a.nodeIndex === b.nodeIndex &&
    a.kind === b.kind &&
    a.idx === b.idx &&
    a.srcIdx === b.srcIdx &&
    a.dstIdx === b.dstIdx &&
    a.slab === b.slab &&
    a.depth === b.depth &&
    a.ch === b.ch &&
    a.r === b.r &&
    a.c === b.c &&
    a.i === b.i
  );
}

export class GraphRenderer {
  constructor({
    container,
    dagCanvas,
    tooltipEl,
    onSelectLayer,
    onCameraChange,
    colorMode = "layer",
  }) {
    this.container = container;
    this.dagCanvas = dagCanvas;
    this.ctx = dagCanvas.getContext("2d");
    this.tooltip = new DagTooltip(tooltipEl);
    this.onSelectLayer = onSelectLayer || (() => {});
    this.onCameraChange = onCameraChange || (() => {});

    this.camera = new Camera();
    this.world = new WorldScene();
    this.scene = null;
    this.probeResult = null;
    this.example = null;
    this.detail = "full";
    this.colorMode = colorMode;
    this.hoveredHit = null;
    this.lockedHit = null;

    this._dpr = window.devicePixelRatio || 1;
    this._width = 800;
    this._height = 600;
    this._isPanning = false;
    this._dragMoved = false;
    this._lastPointer = { x: 0, y: 0 };
    this._rafId = null;
    this._lastTs = 0;
    this._dirty = true;
    this._active = true;
    this._hasFitted = false;
    this._userMovedCamera = false;

    this._bindEvents();
    this.resize();
  }

  requestRender() {
    this._dirty = true;
    if (!this._active || this._rafId !== null) return;
    this._lastTs = performance.now();
    this._rafId = requestAnimationFrame(this._tick);
  }

  setActive(active) {
    this._active = Boolean(active);
    if (!this._active) {
      this.tooltip.hide();
      if (this._rafId !== null) {
        cancelAnimationFrame(this._rafId);
        this._rafId = null;
      }
    } else {
      this.resize();
      this.requestRender();
    }
  }

  setSceneData({ probeResult, example, detail } = {}, { fit = false } = {}) {
    if (probeResult !== undefined) this.probeResult = probeResult;
    if (example !== undefined) this.example = example;
    const detailChanged = detail !== undefined && detail !== this.detail;
    if (detail !== undefined) this.detail = detail;

    const layers = Array.isArray(this.probeResult?.layers) ? this.probeResult.layers : [];
    const prevCount = this.scene?.items?.length ?? 0;
    this.scene = layers.length ? this.world.buildLayout(layers, { detail: this.detail }) : null;

    // Clear locked cell if layout shape changed
    if (detailChanged || (this.scene?.items?.length ?? 0) !== prevCount) {
      this.lockedHit = null;
      this.hoveredHit = null;
      this.tooltip.hide();
    }

    if ((fit || (!this._hasFitted && prevCount === 0)) && this.scene) {
      this._userMovedCamera = false;
      this.fitAll(true);
      this._hasFitted = true;
      requestAnimationFrame(() => {
        if (!this._userMovedCamera && this.scene) {
          this.resize();
          this.fitAll(true);
        }
      });
    }
    this.requestRender();
  }

  setColorMode(mode) {
    this.colorMode = mode === "layer" ? "layer" : "global";
    this.requestRender();
  }

  clearLock() {
    this.lockedHit = null;
    this.requestRender();
  }

  fitAll(immediate = false) {
    const b = this.scene?.bounds;
    if (!b) return;
    const rect = this.container.getBoundingClientRect();
    if (rect.width > 10 && rect.height > 10) {
      this.camera.setViewport(Math.floor(rect.width), Math.floor(rect.height));
    }
    const minX = b.minX ?? b.x ?? 0;
    const minY = b.minY ?? b.y ?? 0;
    const maxX = b.maxX ?? (minX + (b.w ?? 100));
    const maxY = b.maxY ?? (minY + (b.h ?? 100));
    this.camera.fitRect(minX, minY, maxX, maxY, 48, immediate, 2.2);
    this._emitCamera();
    this.requestRender();
  }

  focusLayer(index, immediate = false) {
    const item = this.scene?.items?.[index];
    if (!item) return;
    // WorldScene items are vertically centered around centerY=0 using [topY, botY]
    const minX = item.x ?? 0;
    const maxX = minX + (item.w ?? 120);
    const minY = (Number.isFinite(item.topY) ? item.topY : -(item.h ?? 120) * 0.5) - 62;
    const maxY = (Number.isFinite(item.botY) ? item.botY : (item.h ?? 120) * 0.5) + 36;
    this.camera.fitRect(minX, minY, maxX, maxY, 64, immediate, 6.0);
    this._emitCamera();
    this.requestRender();
  }

  zoomStep(factor) {
    this.camera.zoomAt(this._width * 0.5, this._height * 0.5, factor, false);
    this._emitCamera();
    this.requestRender();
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

    this.camera.setViewport(w, h);
    if (this.scene && w > 80 && h > 80 && (!this._hasFitted || !this._userMovedCamera)) {
      this.fitAll(true);
      this._hasFitted = true;
    }
    this.requestRender();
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
      if (evt.button !== 0) return;
      evt.preventDefault();
      this._isPanning = true;
      this._dragMoved = false;
      this._lastPointer = { x: evt.clientX, y: evt.clientY };
      this.container.classList.add("is-panning");
    });

    this._onWindowPointerMove = (evt) => {
      if (this._isPanning) {
        const dx = evt.clientX - this._lastPointer.x;
        const dy = evt.clientY - this._lastPointer.y;
        if (Math.hypot(dx, dy) > 1.5) {
          this._dragMoved = true;
          this._userMovedCamera = true;
        }
        this.camera.panBy(dx, dy, true);
        this._lastPointer = { x: evt.clientX, y: evt.clientY };
        this.tooltip.hide();
        this.requestRender();
        return;
      }
    };
    window.addEventListener("pointermove", this._onWindowPointerMove);

    this.dagCanvas.addEventListener("pointermove", (evt) => {
      if (this._isPanning) return;
      const pos = this._getLocalPos(evt);
      if (!this.scene) {
        if (this.hoveredHit !== null) {
          this.hoveredHit = null;
          this.requestRender();
        }
        this.tooltip.hide();
        return;
      }

      const world = this.camera.screenToWorld(pos.x, pos.y);
      const hit = this.world.hitTest(this.scene, world.x, world.y, this.camera.zoom, this.lockedHit);
      if (!sameHit(this.hoveredHit, hit)) {
        this.hoveredHit = hit;
        this.requestRender();
      } else {
        this.hoveredHit = hit;
      }

      if (hit?.formulaInfo) {
        this.container.classList.add("is-hover-node");
        this.tooltip.showFormula(hit.formulaInfo, evt.clientX, evt.clientY, window.innerWidth, window.innerHeight);
      } else if (hit?.layer) {
        this.container.classList.add("is-hover-node");
        this.tooltip.hide();
      } else {
        this.container.classList.remove("is-hover-node");
        this.tooltip.hide();
      }
    });

    const endPan = (evt) => {
      if (!this._isPanning) return;
      this._isPanning = false;
      this.container.classList.remove("is-panning");

      if (!this._dragMoved && this.scene) {
        const pos = this._getLocalPos(evt);
        const world = this.camera.screenToWorld(pos.x, pos.y);
        const hit = this.world.hitTest(this.scene, world.x, world.y, this.camera.zoom, this.lockedHit);
        if (hit) {
          // Toggle lock on clicked cell so user can pan/zoom while tracing upstream path
          this.lockedHit = sameHit(this.lockedHit, hit) ? null : hit;
          this.onSelectLayer(hit.layer, hit.nodeIndex);
        } else {
          this.lockedHit = null;
          this.onSelectLayer(null, -1);
        }
        this.requestRender();
      }
    };

    this._onWindowPointerUp = endPan;
    window.addEventListener("pointerup", this._onWindowPointerUp);
    window.addEventListener("pointercancel", this._onWindowPointerUp);

    this.dagCanvas.addEventListener("pointerleave", () => {
      if (this._isPanning) return;
      if (this.hoveredHit !== null) {
        this.hoveredHit = null;
        this.requestRender();
      }
      this.container.classList.remove("is-hover-node");
      this.tooltip.hide();
    });

    this.dagCanvas.addEventListener("dblclick", () => {
      this._userMovedCamera = false;
      this.fitAll(false);
    });

    this.dagCanvas.addEventListener(
      "wheel",
      (evt) => {
        evt.preventDefault();
        this._userMovedCamera = true;
        const pos = this._getLocalPos(evt);
        const factor = Math.exp(-evt.deltaY * 0.0014);
        this.camera.zoomAt(pos.x, pos.y, factor, false);
        this._emitCamera();
        this.requestRender();
      },
      { passive: false }
    );
  }

  _tick = (ts) => {
    this._rafId = null;
    if (!this._active) return;

    const dt = Math.min(0.05, Math.max(0.001, (ts - this._lastTs) / 1000));
    this._lastTs = ts;

    const wasMoving = this.camera.update(dt);
    if (wasMoving) this._emitCamera();

    if (this._dirty || wasMoving) {
      this._dirty = false;
      this.world.render({
        ctx: this.ctx,
        dpr: this._dpr,
        width: this._width,
        height: this._height,
        camera: this.camera,
        scene: this.scene,
        probeResult: this.probeResult,
        example: this.example,
        colorMode: this.colorMode,
        hoveredCell: this.hoveredHit,
        lockedCell: this.lockedHit,
      });
    }

    if (wasMoving || this._dirty) {
      this._rafId = requestAnimationFrame(this._tick);
    }
  };

  destroy() {
    if (this._rafId !== null) cancelAnimationFrame(this._rafId);
    window.removeEventListener("resize", this._onResize);
    if (this._onWindowPointerMove) window.removeEventListener("pointermove", this._onWindowPointerMove);
    if (this._onWindowPointerUp) {
      window.removeEventListener("pointerup", this._onWindowPointerUp);
      window.removeEventListener("pointercancel", this._onWindowPointerUp);
    }
    if (this._ro) this._ro.disconnect();
  }
}
