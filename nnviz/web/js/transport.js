/**
 * nnviz REST + WebSocket transport client.
 */
import { decodeStepFrame, decodeWsFrame } from "./protocol.js";

export class NnvizTransport {
  constructor({ baseUrl = "", onWsMeta, onWsStep, onWsStatus } = {}) {
    this.baseUrl = baseUrl.replace(/\/$/, "");
    this.onWsMeta = onWsMeta || (() => {});
    this.onWsStep = onWsStep || (() => {});
    this.onWsStatus = onWsStatus || (() => {});

    this._ws = null;
    this._wsReconnectTimer = null;
    this._wsManualClose = false;
    this._reconnectDelayMs = 800;
    this._stepCache = new Map();
    this._maxCacheSize = 64;
  }

  _api(path) {
    return `${this.baseUrl}${path}`;
  }

  clearCache() {
    this._stepCache.clear();
  }

  async getHealth() {
    const res = await fetch(this._api("/api/health"));
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return res.json();
  }

  async listRuns() {
    const res = await fetch(this._api("/api/runs"));
    if (!res.ok) throw new Error(`Failed to list runs (${res.status})`);
    const data = await res.json();
    return Array.isArray(data) ? data : (data.runs || []);
  }

  async getExamples({ digit = null, count = 20, offset = 0 } = {}) {
    const params = new URLSearchParams();
    params.set("count", String(count));
    if (offset > 0) params.set("offset", String(offset));
    if (digit !== null && digit !== undefined && digit !== "all") {
      params.set("digit", String(digit));
    }
    const res = await fetch(this._api(`/api/examples?${params.toString()}`));
    if (!res.ok) throw new Error(`Failed to load examples (${res.status})`);
    return res.json();
  }

  async getRandomExample({ digit = null } = {}) {
    const params = new URLSearchParams();
    if (digit !== null && digit !== undefined && digit !== "all") {
      params.set("digit", String(digit));
    }
    const qs = params.toString();
    const res = await fetch(this._api(`/api/examples/random${qs ? `?${qs}` : ""}`));
    if (!res.ok) throw new Error(`Failed to load random example (${res.status})`);
    return res.json();
  }

  async getRunMeta(runId) {
    const res = await fetch(this._api(`/api/run/${encodeURIComponent(runId)}/meta`));
    if (!res.ok) throw new Error(`Failed to load meta for "${runId}" (${res.status})`);
    return res.json();
  }

  async getStep(runId, stepIdx, { useCache = true } = {}) {
    const key = `${runId}::${stepIdx}`;
    if (useCache && this._stepCache.has(key)) {
      const cached = this._stepCache.get(key);
      // Refresh LRU order
      this._stepCache.delete(key);
      this._stepCache.set(key, cached);
      return cached;
    }

    const res = await fetch(this._api(`/api/run/${encodeURIComponent(runId)}/step/${encodeURIComponent(stepIdx)}`));
    if (!res.ok) throw new Error(`Failed to load step ${stepIdx} (${res.status})`);
    const buf = await res.arrayBuffer();
    const stepData = decodeStepFrame(buf);

    if (useCache) {
      this._stepCache.set(key, stepData);
      if (this._stepCache.size > this._maxCacheSize) {
        const oldestKey = this._stepCache.keys().next().value;
        this._stepCache.delete(oldestKey);
      }
    }
    return stepData;
  }

  async probeStep(runId, stepIdx, payload) {
    const res = await fetch(
      this._api(`/api/run/${encodeURIComponent(runId)}/step/${encodeURIComponent(stepIdx)}/probe`),
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      }
    );
    const body = await res.json().catch(() => ({}));
    if (!res.ok) {
      const msg = body.error || body.message || `Probe unavailable (${res.status})`;
      const err = new Error(msg);
      err.status = res.status;
      err.body = body;
      throw err;
    }
    return body;
  }

  async getExampleCurve(runId, { pixels, label = null, normalize = false } = {}) {
    const res = await fetch(
      this._api(`/api/run/${encodeURIComponent(runId)}/example_curve`),
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ pixels, label, normalize }),
      }
    );
    const body = await res.json().catch(() => ({}));
    if (!res.ok) {
      const msg = body.error || body.message || `Example curve unavailable (${res.status})`;
      const err = new Error(msg);
      err.status = res.status;
      err.body = body;
      throw err;
    }
    return body;
  }

  connectLive() {
    if (this._ws && (this._ws.readyState === WebSocket.OPEN || this._ws.readyState === WebSocket.CONNECTING)) {
      return;
    }
    this._wsManualClose = false;
    clearTimeout(this._wsReconnectTimer);

    const loc = window.location;
    if (loc.protocol !== "http:" && loc.protocol !== "https:") {
      this.onWsStatus("offline");
      return;
    }
    const wsProto = loc.protocol === "https:" ? "wss:" : "ws:";
    const wsUrl = `${wsProto}//${loc.host}/ws/live`;

    try {
      const ws = new WebSocket(wsUrl);
      ws.binaryType = "arraybuffer";
      this._ws = ws;
      this.onWsStatus("connecting");

      ws.addEventListener("open", async () => {
        this._reconnectDelayMs = 450;
        this.onWsStatus("connected");
        // Detect server restart (e.g. Python file changed under --reload) and auto-refresh
        try {
          const health = await this.getHealth();
          if (health?.boot_id) {
            if (this._bootId && this._bootId !== health.boot_id) {
              window.location.reload();
              return;
            }
            this._bootId = health.boot_id;
          }
        } catch {
          // Ignore transient health check failure
        }
      });

      ws.addEventListener("message", (evt) => {
        if (!(evt.data instanceof ArrayBuffer)) return;
        try {
          const decoded = decodeWsFrame(evt.data);
          if (decoded.type === "META") {
            this.onWsMeta(decoded.meta);
          } else if (decoded.type === "LIVE") {
            this.onWsStep(decoded.stepData);
          } else if (decoded.type === "RLOD") {
            window.location.reload();
          }
        } catch (err) {
          console.warn("[nnviz] Failed to decode WS frame:", err);
        }
      });

      ws.addEventListener("close", () => {
        if (this._ws === ws) this._ws = null;
        this.onWsStatus("closed");
        if (!this._wsManualClose) {
          this._scheduleReconnect();
        }
      });

      ws.addEventListener("error", () => {
        this.onWsStatus("error");
      });
    } catch {
      this.onWsStatus("offline");
      this._scheduleReconnect();
    }
  }

  _scheduleReconnect() {
    clearTimeout(this._wsReconnectTimer);
    this._wsReconnectTimer = setTimeout(() => {
      this._reconnectDelayMs = Math.min(this._reconnectDelayMs * 1.5, 8000);
      this.connectLive();
    }, this._reconnectDelayMs);
  }

  disconnectLive() {
    this._wsManualClose = true;
    clearTimeout(this._wsReconnectTimer);
    if (this._ws) {
      this._ws.close();
      this._ws = null;
    }
  }
}
