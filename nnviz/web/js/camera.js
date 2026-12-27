/**
 * Smooth spring-damped 2D camera with semantic zoom LOD classification.
 */

export const LOD_MACRO_MAX = 0.55;
export const LOD_MICRO_MIN = 1.25;
export const MIN_ZOOM = 0.04;
export const MAX_ZOOM = 64.0;

export class Camera {
  constructor() {
    // Current interpolated state
    this.x = 0; // world-space center x
    this.y = 0; // world-space center y
    this.zoom = 1.0;

    // Target state
    this.targetX = 0;
    this.targetY = 0;
    this.targetZoom = 1.0;

    // Viewport dimensions (CSS pixels)
    this.width = 800;
    this.height = 600;

    // Damping stiffness (1/s)
    this.stiffness = 16.0;
  }

  setViewport(width, height) {
    this.width = Math.max(1, width);
    this.height = Math.max(1, height);
  }

  worldToScreen(wx, wy) {
    return {
      x: (wx - this.x) * this.zoom + this.width * 0.5,
      y: (wy - this.y) * this.zoom + this.height * 0.5,
    };
  }

  screenToWorld(sx, sy) {
    return {
      x: (sx - this.width * 0.5) / this.zoom + this.x,
      y: (sy - this.height * 0.5) / this.zoom + this.y,
    };
  }

  getLod() {
    if (this.zoom < LOD_MACRO_MAX) return "macro";
    if (this.zoom > LOD_MICRO_MIN) return "micro";
    return "meso";
  }

  /**
   * Pan by delta in screen pixels.
   */
  panBy(dx, dy, immediate = false) {
    const dwx = dx / this.zoom;
    const dwy = dy / this.zoom;
    this.targetX -= dwx;
    this.targetY -= dwy;
    if (immediate) {
      this.x = this.targetX;
      this.y = this.targetY;
    }
  }

  /**
   * Zoom around a screen-space cursor position (sx, sy).
   */
  zoomAt(sx, sy, factor, immediate = false) {
    const before = {
      x: (sx - this.width * 0.5) / this.targetZoom + this.targetX,
      y: (sy - this.height * 0.5) / this.targetZoom + this.targetY,
    };
    const nextZoom = Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, this.targetZoom * factor));
    this.targetZoom = nextZoom;
    this.targetX = before.x - (sx - this.width * 0.5) / nextZoom;
    this.targetY = before.y - (sy - this.height * 0.5) / nextZoom;

    if (immediate) {
      this.zoom = this.targetZoom;
      this.x = this.targetX;
      this.y = this.targetY;
    }
  }

  /**
   * Fit a world-space rectangle into the viewport with padding (CSS px).
   */
  fitRect(minX, minY, maxX, maxY, padding = 56, immediate = false, maxFitZoom = 1.8) {
    const rw = Math.max(1, maxX - minX);
    const rh = Math.max(1, maxY - minY);
    const availW = Math.max(80, this.width - padding * 2);
    const availH = Math.max(80, this.height - padding * 2);
    const z = Math.min(maxFitZoom, Math.max(MIN_ZOOM, Math.min(availW / rw, availH / rh)));

    this.targetZoom = z;
    this.targetX = (minX + maxX) * 0.5;
    this.targetY = (minY + maxY) * 0.5;

    if (immediate) {
      this.zoom = this.targetZoom;
      this.x = this.targetX;
      this.y = this.targetY;
    }
  }

  /**
   * Advance spring damping; returns true if still animating.
   */
  update(dt) {
    const clampedDt = Math.min(0.05, Math.max(0.001, dt));
    const t = 1 - Math.exp(-this.stiffness * clampedDt);

    const dx = this.targetX - this.x;
    const dy = this.targetY - this.y;
    const dz = this.targetZoom - this.zoom;

    const moving = Math.abs(dx) > 0.08 || Math.abs(dy) > 0.08 || Math.abs(dz) > 0.0005;
    if (moving) {
      this.x += dx * t;
      this.y += dy * t;
      this.zoom += dz * t;
    } else {
      this.x = this.targetX;
      this.y = this.targetY;
      this.zoom = this.targetZoom;
    }
    return moving;
  }

  isAnimating() {
    return (
      Math.abs(this.targetX - this.x) > 0.08 ||
      Math.abs(this.targetY - this.y) > 0.08 ||
      Math.abs(this.targetZoom - this.zoom) > 0.0005
    );
  }
}
