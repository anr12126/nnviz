/**
 * Hairline Tufte-style hover tooltip for DAG nodes and edges.
 */
import { formatParamCount, formatSci, formatShape } from "../protocol.js";

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

export class DagTooltip {
  constructor(el) {
    this.el = el;
    this.visible = false;
  }

  hide() {
    if (!this.visible) return;
    this.visible = false;
    this.el.classList.remove("is-visible");
  }

  showNode(node, nodeState, sx, sy, viewportW, viewportH) {
    const outShape = node.output_shapes?.[0] ?? node.output_shape;
    const inShape = node.input_shapes?.[0] ?? node.input_shape;
    const wStats = nodeState?.w_stats;
    const gStats = nodeState?.g_stats;
    const aStats = nodeState?.a_stats;
    const deadPct = nodeState?.dead_relu_pct;

    const rows = [];
    if (node.params > 0) rows.push(["params", formatParamCount(node.params), ""]);
    if (inShape) rows.push(["in", formatShape(inShape), ""]);
    if (outShape) rows.push(["out", formatShape(outShape), ""]);
    if (wStats?.l2 !== undefined) rows.push(["‖w‖₂", formatSci(wStats.l2), "slate"]);
    if (gStats?.l2 !== undefined) rows.push(["‖g‖₂", formatSci(gStats.l2), "vermilion"]);
    if (aStats?.mean !== undefined) rows.push(["act μ", formatSci(aStats.mean), "ochre"]);
    if (deadPct !== undefined && deadPct !== null && Number.isFinite(deadPct)) {
      rows.push(["dead", `${deadPct.toFixed(1)}%`, deadPct > 25 ? "vermilion" : "sage"]);
    }

    const body = rows
      .map(
        ([k, v, cls]) =>
          `<span class="tt-key">${escapeHtml(k)}</span><span class="tt-val ${cls}">${escapeHtml(v)}</span>`
      )
      .join("");

    this.el.innerHTML = `
      <div class="tt-head">
        <span class="tt-title">${escapeHtml(node.name || node.id)}</span>
        <span class="tt-kind">${escapeHtml(node.op_kind || node.module_type || "op")}</span>
      </div>
      <div class="tt-rows">${body || '<span class="tt-key">status</span><span class="tt-val">no telemetry</span>'}</div>
    `;
    this._position(sx, sy, viewportW, viewportH);
  }

  showEdge(edge, srcNode, dstNode, gradNorm, sx, sy, viewportW, viewportH) {
    const kind = edge.kind || "flow";
    const rows = [
      ["from", srcNode?.name || edge.src, ""],
      ["to", dstNode?.name || edge.dst, ""],
    ];
    if (edge.tensor_shape) rows.push(["tensor", formatShape(edge.tensor_shape), ""]);
    if (gradNorm !== null && gradNorm !== undefined && Number.isFinite(gradNorm)) {
      rows.push(["‖g‖₂", formatSci(gradNorm), "vermilion"]);
    }

    const body = rows
      .map(
        ([k, v, cls]) =>
          `<span class="tt-key">${escapeHtml(k)}</span><span class="tt-val ${cls}">${escapeHtml(v)}</span>`
      )
      .join("");

    this.el.innerHTML = `
      <div class="tt-head">
        <span class="tt-title">edge</span>
        <span class="tt-kind">${escapeHtml(kind)}</span>
      </div>
      <div class="tt-rows">${body}</div>
    `;
    this._position(sx, sy, viewportW, viewportH);
  }

  _position(sx, sy, viewportW, viewportH) {
    this.el.classList.add("is-visible");
    this.visible = true;

    const pad = 14;
    const rect = this.el.getBoundingClientRect();
    let left = sx + 14;
    let top = sy + 14;

    if (left + rect.width + pad > viewportW) {
      left = Math.max(pad, sx - rect.width - 14);
    }
    if (top + rect.height + pad > viewportH) {
      top = Math.max(pad, sy - rect.height - 14);
    }

    this.el.style.left = `${Math.round(left)}px`;
    this.el.style.top = `${Math.round(top)}px`;
  }
}
