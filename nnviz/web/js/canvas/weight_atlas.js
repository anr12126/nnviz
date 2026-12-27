/**
 * Weight & activation heatmap atlas.
 *
 * Uses WebGL2 for fast diverging palette texture blitting when available,
 * and falls back seamlessly to crisp offscreen Canvas2D ImageData buffers.
 * Palette follows warm drafting-paper art direction:
 *   diverging (weights/grads): vermilion (#C94A2E) <-> paper-cell (#FAF8F3) <-> slate (#2F5D8A)
 *   sequential (activations):  paper-cell (#FAF8F3) -> ochre (#B8860B) -> ink (#1C1B18)
 */

const PAPER_RGB = [250, 248, 243];
const SLATE_RGB = [47, 93, 138];
const VERMILION_RGB = [201, 74, 46];
const OCHRE_RGB = [184, 134, 11];
const INK_RGB = [28, 27, 24];

function lerpRgb(a, b, t) {
  const c = Math.max(0, Math.min(1, t));
  return [
    Math.round(a[0] + (b[0] - a[0]) * c),
    Math.round(a[1] + (b[1] - a[1]) * c),
    Math.round(a[2] + (b[2] - a[2]) * c),
  ];
}

export class WeightAtlas {
  constructor(glCanvas) {
    this.glCanvas = glCanvas || null;
    this.gl = null;
    this.program = null;
    this.mode = "CANVAS2D";
    this._cache = new Map();
    this._maxCache = 120;
    this._quadVao = null;
    this._tex = null;

    if (this.glCanvas) {
      this._initWebGL2();
    }
  }

  _initWebGL2() {
    try {
      const gl = this.glCanvas.getContext("webgl2", {
        alpha: true,
        antialias: false,
        premultipliedAlpha: false,
        preserveDrawingBuffer: false,
      });
      if (!gl) return;

      const vsSrc = `#version 300 es
        in vec2 a_pos;
        in vec2 a_uv;
        out vec2 v_uv;
        uniform vec4 u_rect; // x, y, w, h in NDC
        void main() {
          vec2 p = u_rect.xy + a_pos * u_rect.zw;
          gl_Position = vec4(p, 0.0, 1.0);
          v_uv = a_uv;
        }
      `;
      const fsSrc = `#version 300 es
        precision mediump float;
        in vec2 v_uv;
        out vec4 outColor;
        uniform sampler2D u_tex;
        uniform int u_palette; // 0 = diverging, 1 = sequential
        void main() {
          float v = texture(u_tex, v_uv).r;
          vec3 paper = vec3(0.980, 0.973, 0.953);
          vec3 slate = vec3(0.184, 0.365, 0.541);
          vec3 verm = vec3(0.788, 0.290, 0.180);
          vec3 ochre = vec3(0.722, 0.525, 0.043);
          vec3 ink = vec3(0.110, 0.106, 0.094);
          vec3 col;
          if (u_palette == 0) {
            float t = clamp(v * 2.0 - 1.0, -1.0, 1.0);
            col = t >= 0.0 ? mix(paper, slate, t) : mix(paper, verm, -t);
          } else {
            float t = clamp(v, 0.0, 1.0);
            col = t < 0.65 ? mix(paper, ochre, t / 0.65) : mix(ochre, ink, (t - 0.65) / 0.35);
          }
          outColor = vec4(col, 1.0);
        }
      `;

      const vs = this._compileShader(gl, gl.VERTEX_SHADER, vsSrc);
      const fs = this._compileShader(gl, gl.FRAGMENT_SHADER, fsSrc);
      const prog = gl.createProgram();
      gl.attachShader(prog, vs);
      gl.attachShader(prog, fs);
      gl.linkProgram(prog);
      if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
        gl.deleteProgram(prog);
        return;
      }

      const vao = gl.createVertexArray();
      gl.bindVertexArray(vao);
      const buf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.bufferData(
        gl.ARRAY_BUFFER,
        new Float32Array([
          // x, y, u, v
          0, 0, 0, 0,
          1, 0, 1, 0,
          0, 1, 0, 1,
          1, 1, 1, 1,
        ]),
        gl.STATIC_DRAW
      );
      const locPos = gl.getAttribLocation(prog, "a_pos");
      const locUv = gl.getAttribLocation(prog, "a_uv");
      gl.enableVertexAttribArray(locPos);
      gl.vertexAttribPointer(locPos, 2, gl.FLOAT, false, 16, 0);
      gl.enableVertexAttribArray(locUv);
      gl.vertexAttribPointer(locUv, 2, gl.FLOAT, false, 16, 8);
      gl.bindVertexArray(null);

      const tex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

      this.gl = gl;
      this.program = prog;
      this._quadVao = vao;
      this._tex = tex;
      this._uRect = gl.getUniformLocation(prog, "u_rect");
      this._uPalette = gl.getUniformLocation(prog, "u_palette");
      this._uTex = gl.getUniformLocation(prog, "u_tex");
      this.mode = "WEBGL2+2D";
    } catch {
      this.gl = null;
      this.mode = "CANVAS2D";
    }
  }

  _compileShader(gl, type, src) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, src);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      const info = gl.getShaderInfoLog(shader);
      gl.deleteShader(shader);
      throw new Error(`Shader compile error: ${info}`);
    }
    return shader;
  }

  clear() {
    this._cache.clear();
  }

  beginGlFrame(dpr, cssWidth, cssHeight) {
    const gl = this.gl;
    if (!gl) return;
    const pw = Math.max(1, Math.round(cssWidth * dpr));
    const ph = Math.max(1, Math.round(cssHeight * dpr));
    if (this.glCanvas.width !== pw || this.glCanvas.height !== ph) {
      this.glCanvas.width = pw;
      this.glCanvas.height = ph;
    }
    gl.viewport(0, 0, pw, ph);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
  }

  /**
   * Draw a crisp normalized matrix/grid tile directly via WebGL2 (when active).
   * Coordinates sx, sy, sw, sh are in CSS pixels relative to canvas top-left.
   */
  drawGlTile(key, values, rows, cols, sx, sy, sw, sh, cssWidth, cssHeight, palette = "diverging") {
    const gl = this.gl;
    if (!gl || !values || values.length === 0 || rows <= 0 || cols <= 0) return false;

    const u8 = this._getNormalizedU8(key, values, rows * cols, palette);
    gl.useProgram(this.program);
    gl.bindVertexArray(this._quadVao);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this._tex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, cols, rows, 0, gl.RED, gl.UNSIGNED_BYTE, u8);
    gl.uniform1i(this._uTex, 0);
    gl.uniform1i(this._uPalette, palette === "diverging" ? 0 : 1);

    const ndcX = (sx / cssWidth) * 2 - 1;
    const ndcY = 1 - ((sy + sh) / cssHeight) * 2;
    const ndcW = (sw / cssWidth) * 2;
    const ndcH = (sh / cssHeight) * 2;
    gl.uniform4f(this._uRect, ndcX, ndcY, ndcW, ndcH);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    gl.bindVertexArray(null);
    return true;
  }

  _getNormalizedU8(key, values, count, palette) {
    const cacheKey = `u8:${palette}:${key}`;
    const existing = this._cache.get(cacheKey);
    if (existing) return existing;

    const u8 = new Uint8Array(count);
    let maxAbs = 1e-6;
    let maxVal = 1e-6;
    const n = Math.min(values.length, count);
    for (let i = 0; i < n; i++) {
      const v = values[i];
      if (!Number.isFinite(v)) continue;
      const a = Math.abs(v);
      if (a > maxAbs) maxAbs = a;
      if (v > maxVal) maxVal = v;
    }

    if (palette === "diverging") {
      const inv = 0.5 / maxAbs;
      for (let i = 0; i < n; i++) {
        const v = Number.isFinite(values[i]) ? values[i] : 0;
        u8[i] = Math.max(0, Math.min(255, Math.round((v * inv + 0.5) * 255)));
      }
    } else {
      const inv = 1 / maxVal;
      for (let i = 0; i < n; i++) {
        const v = Number.isFinite(values[i]) ? Math.max(0, values[i]) : 0;
        u8[i] = Math.max(0, Math.min(255, Math.round(v * inv * 255)));
      }
    }

    this._setCache(cacheKey, u8);
    return u8;
  }

  /**
   * Build or retrieve a crisp cached offscreen Canvas2D heatmap tile.
   */
  getTileCanvas(key, values, rows, cols, palette = "diverging") {
    const cacheKey = `c2d:${palette}:${key}`;
    const existing = this._cache.get(cacheKey);
    if (existing) return existing;

    const canvas = document.createElement("canvas");
    canvas.width = Math.max(1, cols);
    canvas.height = Math.max(1, rows);
    const ctx = canvas.getContext("2d");
    const img = ctx.createImageData(canvas.width, canvas.height);
    const data = img.data;

    const total = canvas.width * canvas.height;
    const n = Math.min(values.length, total);

    let maxAbs = 1e-6;
    let maxVal = 1e-6;
    for (let i = 0; i < n; i++) {
      const v = values[i];
      if (!Number.isFinite(v)) continue;
      const a = Math.abs(v);
      if (a > maxAbs) maxAbs = a;
      if (v > maxVal) maxVal = v;
    }

    for (let i = 0; i < total; i++) {
      const v = i < n && Number.isFinite(values[i]) ? values[i] : 0;
      let rgb;
      if (palette === "diverging") {
        const t = Math.max(-1, Math.min(1, v / maxAbs));
        rgb = t >= 0 ? lerpRgb(PAPER_RGB, SLATE_RGB, t) : lerpRgb(PAPER_RGB, VERMILION_RGB, -t);
      } else {
        const t = Math.max(0, Math.min(1, v / maxVal));
        rgb = t < 0.65 ? lerpRgb(PAPER_RGB, OCHRE_RGB, t / 0.65) : lerpRgb(OCHRE_RGB, INK_RGB, (t - 0.65) / 0.35);
      }
      const p = i * 4;
      data[p] = rgb[0];
      data[p + 1] = rgb[1];
      data[p + 2] = rgb[2];
      data[p + 3] = 255;
    }

    ctx.putImageData(img, 0, 0);
    this._setCache(cacheKey, canvas);
    return canvas;
  }

  _setCache(key, value) {
    this._cache.set(key, value);
    if (this._cache.size > this._maxCache) {
      const oldest = this._cache.keys().next().value;
      this._cache.delete(oldest);
    }
  }
}
