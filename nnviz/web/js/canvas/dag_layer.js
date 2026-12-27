/**
 * Crisp drafting-paper DAG renderer with 3 semantic zoom LOD levels:
 *   Macro (< 0.65×)    : clean drafting boxes, branch lanes, arched skips, concise labels
 *   Meso  (0.65–1.6×)  : inline mini histograms, dead-ReLU badges, kernel previews, plain-English subtitles
 *   Micro (> 1.6×)     : rich interactive op visuals (neuron webs, sliding conv window, pool, ReLU, norm,
 *                        dropout, merge/skip) with individual neuron & weight hit-testing
 *
 * Also supports Guided Pass Tour spotlight overlay via `drawSpotlightStage`.
 */
import { formatParamCount, formatSci, formatShape } from "../protocol.js";
import { getNodeSubtitle } from "../explainer.js";
import {
  buildNeuronLayout,
  hitTestOpCell,
  drawNeuronWeb,
  drawConvAnimation,
  drawPoolAnimation,
  drawActivationAnimation,
  drawNormAnimation,
  drawDropoutAnimation,
  drawMergeAnimation,
  drawSpotlightStage,
} from "./op_visuals.js";

const COLORS = {
  paper: "#F5F2EB",
  paperElevated: "#EFECE4",
  paperCell: "#FAF8F3",
  paperSunken: "#E8E4DA",
  rule: "#D4CFC3",
  ruleStrong: "#BDB6A6",
  ruleFaint: "#E4E0D6",
  ink: "#1C1B18",
  inkMuted: "#5A564D",
  inkFaint: "#8A8579",
  slate: "#2F5D8A",
  slateSoft: "rgba(47, 93, 138, 0.14)",
  vermilion: "#C94A2E",
  vermilionSoft: "rgba(201, 74, 46, 0.14)",
  ochre: "#B8860B",
  ochreSoft: "rgba(184, 134, 11, 0.15)",
  sage: "#3D6B52",
  sageSoft: "rgba(61, 107, 82, 0.14)",
};

const FONT_MONO = '"SF Mono", "JetBrains Mono", ui-monospace, Menlo, monospace';
const FONT_SANS = '"Inter", "Helvetica Neue", Helvetica, Arial, system-ui, sans-serif';

export function getNodeBox(node) {
  const layout = node?.attrs?.layout || node?.layout;
  if (layout && Number.isFinite(layout.x) && Number.isFinite(layout.y)) {
    return {
      x: Number(layout.x),
      y: Number(layout.y),
      w: Math.max(48, Number(layout.w || 140)),
      h: Math.max(36, Number(layout.h || 72)),
    };
  }
  return { x: 0, y: 0, w: 140, h: 72 };
}

function getMicroInnerBox(box) {
  const pad = 6;
  const top = 36;
  return {
    x: box.x + pad,
    y: box.y + top,
    w: Math.max(24, box.w - pad * 2),
    h: Math.max(20, box.h - top - pad),
  };
}

function classifyOpVisual(node) {
  const kind = String(node?.op_kind || node?.module_type || "").toLowerCase();
  if (node?.is_conv || kind.includes("conv")) return "conv";
  if (node?.is_pool || kind.includes("pool")) return "pool";
  if (node?.is_norm || kind.includes("norm")) return "norm";
  if (kind.includes("dropout")) return "dropout";
  if (node?.is_merge || kind === "add" || kind === "concat" || kind === "cat" || kind.includes("skip")) return "merge";
  if (node?.is_activation || /relu|gelu|sigmoid|tanh|silu|elu|softmax/.test(kind)) return "activation";
  if (node?.is_linear || node?.is_head || kind.includes("linear") || kind.includes("fc") || kind.includes("dense")) {
    return "linear";
  }
  return "generic";
}

function getEdgePoints(edge, nodeMap) {
  const pts = edge.points || edge.attrs?.points;
  if (Array.isArray(pts) && pts.length >= 2) {
    return pts.map((p) => (Array.isArray(p) ? { x: p[0], y: p[1] } : p));
  }
  const src = nodeMap.get(edge.src);
  const dst = nodeMap.get(edge.dst);
  if (!src || !dst) return [];
  const a = getNodeBox(src);
  const b = getNodeBox(dst);
  const sx = a.x + a.w;
  const sy = a.y + a.h * 0.5;
  const ex = b.x;
  const ey = b.y + b.h * 0.5;
  if (edge.kind === "skip") {
    const lift = Math.max(54, Math.abs(ex - sx) * 0.16);
    const cy = Math.min(a.y, b.y) - lift;
    return [
      { x: a.x + a.w * 0.5, y: a.y },
      { x: a.x + a.w * 0.5, y: cy },
      { x: b.x + b.w * 0.5, y: cy },
      { x: b.x + b.w * 0.5, y: b.y },
    ];
  }
  const mx = (sx + ex) * 0.5;
  return [
    { x: sx, y: sy },
    { x: mx, y: sy },
    { x: mx, y: ey },
    { x: ex, y: ey },
  ];
}

function getVirtualVisualTransform(inner, visualKind) {
  // Spacious logical drafting frame so grids, neurons, arrows, and labels never clip or overlap.
  const dims =
    visualKind === "linear"
      ? { w: 300, h: 170 }
      : visualKind === "conv" || visualKind === "pool"
        ? { w: 320, h: 180 }
        : { w: 280, h: 165 };
  const pad = 2;
  const availW = Math.max(16, inner.w - pad * 2);
  const availH = Math.max(16, inner.h - pad * 2);
  const scale = Math.min(availW / dims.w, availH / dims.h);
  const tx = inner.x + (inner.w - dims.w * scale) * 0.5;
  const ty = inner.y + (inner.h - dims.h * scale) * 0.5;
  return { scale, tx, ty, box: { x: 0, y: 0, w: dims.w, h: dims.h } };
}

function getAccentForNode(node) {
  if (node.is_head) return COLORS.sage;
  if (node.is_conv) return COLORS.slate;
  if (node.is_linear) return COLORS.slate;
  if (node.is_activation) return COLORS.ochre;
  if (node.is_merge) return COLORS.sage;
  if (node.is_norm) return COLORS.inkMuted;
  if (node.is_pool) return COLORS.inkMuted;
  return COLORS.ink;
}

function findBlob(nodeState, candidates) {
  if (!nodeState) return null;
  const blobs = nodeState.blobs || {};
  for (const name of candidates) {
    const b = blobs[name];
    if (b && b.data && b.data.length > 0) return { name, ...b };
  }
  return null;
}

function pointToSegmentDist(px, py, ax, ay, bx, by) {
  const dx = bx - ax;
  const dy = by - ay;
  const lenSq = dx * dx + dy * dy;
  if (lenSq < 1e-6) return Math.hypot(px - ax, py - ay);
  const t = Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy) / lenSq));
  return Math.hypot(px - (ax + t * dx), py - (ay + t * dy));
}

function normalizeMatchKey(s) {
  return String(s || "").toLowerCase().replace(/[^a-z0-9]/g, "");
}

function buildProbeLayerMap(graph, probeLayers) {
  const map = new Map();
  if (!graph?.nodes?.length || !Array.isArray(probeLayers) || probeLayers.length === 0) {
    return map;
  }

  const used = new Set();
  const byId = new Map();
  const byNorm = new Map();
  for (let i = 0; i < probeLayers.length; i++) {
    const l = probeLayers[i];
    if (l.id) byId.set(String(l.id).toLowerCase(), i);
    if (l.name) byId.set(String(l.name).toLowerCase(), i);
    const nid = normalizeMatchKey(l.id);
    const nname = normalizeMatchKey(l.name);
    if (nid && !byNorm.has(nid)) byNorm.set(nid, i);
    if (nname && !byNorm.has(nname)) byNorm.set(nname, i);
  }

  // Pass 1: exact / normalized name matches
  for (const node of graph.nodes) {
    const candidates = [node.id, node.name].filter(Boolean);
    let found = -1;
    for (const c of candidates) {
      const lc = String(c).toLowerCase();
      if (byId.has(lc)) {
        found = byId.get(lc);
        break;
      }
      const norm = normalizeMatchKey(c);
      if (norm && byNorm.has(norm)) {
        found = byNorm.get(norm);
        break;
      }
    }
    if (found >= 0) {
      map.set(node.id, probeLayers[found]);
      used.add(found);
    }
  }

  // Pass 2: fallback by op kind sequence (handles FX names like conv_0 / linear_0)
  const bucketMap = new Map();
  for (let i = 0; i < probeLayers.length; i++) {
    if (used.has(i)) continue;
    const l = probeLayers[i];
    const kind = String(l.op_kind || "other").toLowerCase();
    const bucket = kind === "head" ? "linear" : kind;
    if (!bucketMap.has(bucket)) bucketMap.set(bucket, []);
    bucketMap.get(bucket).push(l);
  }
  const cursors = new Map();
  for (const node of graph.nodes) {
    if (map.has(node.id)) continue;
    const vk = classifyOpVisual(node);
    const bucket = vk === "linear" ? "linear" : vk;
    const list = bucketMap.get(bucket);
    if (!list || list.length === 0) continue;
    const idx = cursors.get(bucket) || 0;
    if (idx < list.length) {
      map.set(node.id, list[idx]);
      cursors.set(bucket, idx + 1);
    }
  }

  return map;
}

export class DagLayer {
  constructor(weightAtlas) {
    this.atlas = weightAtlas;
    this._nodeMap = new Map();
  }

  computeBounds(graph) {
    const nodes = graph?.nodes || [];
    if (nodes.length === 0) return { minX: -200, minY: -120, maxX: 200, maxY: 120 };

    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;

    for (const node of nodes) {
      const b = getNodeBox(node);
      if (b.x < minX) minX = b.x;
      if (b.y < minY) minY = b.y;
      if (b.x + b.w > maxX) maxX = b.x + b.w;
      if (b.y + b.h > maxY) maxY = b.y + b.h;
    }

    this._rebuildNodeMap(graph);
    for (const edge of graph.edges || []) {
      const pts = getEdgePoints(edge, this._nodeMap);
      for (const p of pts) {
        if (p.x < minX) minX = p.x;
        if (p.y < minY) minY = p.y;
        if (p.x > maxX) maxX = p.x;
        if (p.y > maxY) maxY = p.y;
      }
    }

    return { minX: minX - 24, minY: minY - 24, maxX: maxX + 24, maxY: maxY + 24 };
  }

  _rebuildNodeMap(graph) {
    this._nodeMap.clear();
    for (const node of graph?.nodes || []) {
      this._nodeMap.set(node.id, node);
    }
  }

  /**
   * Hit-test individual calculated cells (Conv/Pool/ReLU/Linear/Head), neurons, and weight lines
   * inside zoomed-in graph layers. Returns `{ type: "formula"|"neuron"|"weight", ... }` or `null`.
   */
  hitTestDetail(wx, wy, graph, stepData, zoom, maxNeurons = 12, { probeLayers = [], timeSec = 0 } = {}) {
    if (!graph?.nodes?.length || zoom < 1.15) return null;
    const nodesState = stepData?.nodes || {};
    const probeMap = buildProbeLayerMap(graph, probeLayers);

    for (let i = graph.nodes.length - 1; i >= 0; i--) {
      const node = graph.nodes[i];
      const visualKind = classifyOpVisual(node);
      if (visualKind !== "linear" && visualKind !== "conv" && visualKind !== "pool" && visualKind !== "activation") {
        continue;
      }

      const box = getNodeBox(node);
      if (wx < box.x || wx > box.x + box.w || wy < box.y || wy > box.y + box.h) continue;

      const inner = getMicroInnerBox(box);
      if (wx < inner.x || wx > inner.x + inner.w || wy < inner.y || wy > inner.y + inner.h) continue;

      const vt = getVirtualVisualTransform(inner, visualKind);
      const lx = (wx - vt.tx) / vt.scale;
      const ly = (wy - vt.ty) / vt.scale;
      const nodeState = nodesState[node.id] || null;
      const probeLayer = probeMap.get(node.id) || null;

      // 1. Check unified color-coded formula cell hit-tester first
      if (typeof hitTestOpCell === "function") {
        const formulaInfo = hitTestOpCell(node, nodeState, vt.box, lx, ly, {
          probeLayer,
          timeSec,
          maxNeurons,
        });
        if (formulaInfo) {
          return {
            type: "formula",
            id: `${node.id}:cell:${formulaInfo.title || "op"}`,
            node,
            formulaInfo,
          };
        }
      }

      if (visualKind !== "linear") continue;

      const layout = buildNeuronLayout(node, nodeState, vt.box, maxNeurons);
      if (!layout) continue;

      const hitPad = Math.max(2, 5 / (zoom * vt.scale));
      for (const n of layout.outputs || []) {
        if (Math.hypot(lx - n.x, ly - n.y) <= (n.r || 5) + hitPad) {
          return {
            type: "neuron",
            id: `${node.id}:out:${n.index}`,
            node,
            neuronInfo: {
              ...n,
              side: "output",
              role: "output",
              shownIn: layout.shownIn,
              totalIn: layout.totalIn,
            },
          };
        }
      }
      for (const n of layout.inputs || []) {
        if (Math.hypot(lx - n.x, ly - n.y) <= (n.r || 5) + hitPad) {
          return {
            type: "neuron",
            id: `${node.id}:in:${n.index}`,
            node,
            neuronInfo: {
              ...n,
              side: "input",
              role: "input",
              shownOut: layout.shownOut,
              totalOut: layout.totalOut,
            },
          };
        }
      }

      const edgeTol = Math.max(2.5, 5 / (zoom * vt.scale));
      let bestEdge = null;
      let bestDist = edgeTol;
      for (const e of layout.edges || []) {
        const d = pointToSegmentDist(lx, ly, e.x1, e.y1, e.x2, e.y2);
        if (d <= bestDist) {
          bestDist = d;
          bestEdge = e;
        }
      }
      if (bestEdge) {
        return {
          type: "weight",
          id: `${node.id}:w:${bestEdge.srcIdx}->${bestEdge.dstIdx}`,
          node,
          weightInfo: {
            ...bestEdge,
            srcLabel: bestEdge.srcLabel || `in[${bestEdge.srcIdx}]`,
            dstLabel: bestEdge.dstLabel || `out[${bestEdge.dstIdx}]`,
          },
        };
      }
    }

    return null;
  }

  hitTest(graph, worldX, worldY, zoom) {
    if (!graph?.nodes?.length) return null;
    this._rebuildNodeMap(graph);

    for (let i = graph.nodes.length - 1; i >= 0; i--) {
      const node = graph.nodes[i];
      const b = getNodeBox(node);
      if (worldX >= b.x && worldX <= b.x + b.w && worldY >= b.y && worldY <= b.y + b.h) {
        return { type: "node", item: node, id: node.id };
      }
    }

    const tol = Math.max(4, 8 / Math.max(0.2, zoom));
    for (const edge of graph.edges || []) {
      const pts = getEdgePoints(edge, this._nodeMap);
      for (let i = 0; i < pts.length - 1; i++) {
        const d = pointToSegmentDist(worldX, worldY, pts[i].x, pts[i].y, pts[i + 1].x, pts[i + 1].y);
        if (d <= tol) {
          return {
            type: "edge",
            item: edge,
            id: `${edge.src}->${edge.dst}`,
            srcNode: this._nodeMap.get(edge.src),
            dstNode: this._nodeMap.get(edge.dst),
          };
        }
      }
    }

    return null;
  }

  render({
    ctx,
    dpr,
    width,
    height,
    camera,
    graph,
    stepData,
    selectedNodeId,
    hovered,
    hoveredDetail,
    flowMode,
    timeSec,
    pointerScreen,
    maxNeurons = 12,
    showMath = false,
    tourStage = null,
    probeLayers = [],
  }) {
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    if (this.atlas?.gl) {
      this.atlas.beginGlFrame(dpr, width, height);
    }

    // 1. Subtle drafting-paper grid background
    this._drawDraftingGrid(ctx, width, height, camera);

    if (!graph?.nodes?.length) return;
    this._rebuildNodeMap(graph);

    const lod = camera.getLod();
    const nodesState = stepData?.nodes || {};
    const stepKey = stepData?.step ?? 0;
    const tourNodeId = tourStage?.nodeId || null;
    const probeMap = buildProbeLayerMap(graph, probeLayers);

    let maxGrad = 1e-6;
    for (const ns of Object.values(nodesState)) {
      const g = ns?.g_stats?.l2;
      if (Number.isFinite(g) && g > maxGrad) maxGrad = g;
    }

    ctx.save();
    ctx.translate(width * 0.5, height * 0.5);
    ctx.scale(camera.zoom, camera.zoom);
    ctx.translate(-camera.x, -camera.y);

    // 2. Branch lane hairlines
    this._drawBranchLanes(ctx, graph, lod);

    // 3. Edges
    for (const edge of graph.edges || []) {
      const isHovered = hovered?.type === "edge" && hovered.id === `${edge.src}->${edge.dst}`;
      const isRelated =
        selectedNodeId && (edge.src === selectedNodeId || edge.dst === selectedNodeId);
      const dstState = nodesState[edge.dst];
      const srcState = nodesState[edge.src];
      const gNorm = dstState?.g_stats?.l2 ?? srcState?.g_stats?.l2 ?? null;
      this._drawEdge(ctx, edge, gNorm, maxGrad, flowMode, timeSec, isHovered, isRelated, lod);
    }

    // 4. Nodes
    for (const node of graph.nodes) {
      const box = getNodeBox(node);
      const tl = camera.worldToScreen(box.x, box.y);
      const br = camera.worldToScreen(box.x + box.w, box.y + box.h);
      if (br.x < -40 || tl.x > width + 40 || br.y < -40 || tl.y > height + 40) continue;

      const nodeState = nodesState[node.id] || null;
      const isSelected = node.id === selectedNodeId || node.id === tourNodeId;
      const isHovered =
        (hovered?.type === "node" && hovered.id === node.id) ||
        (hoveredDetail?.node?.id === node.id);
      const forceMicro = node.id === tourNodeId;
      const activeDetail = hoveredDetail?.node?.id === node.id ? hoveredDetail : null;

      this._drawNode(
        ctx,
        node,
        box,
        nodeState,
        stepKey,
        forceMicro ? "micro" : lod,
        isSelected,
        isHovered,
        camera,
        width,
        height,
        {
          maxNeurons,
          hoveredDetail: activeDetail,
          timeSec,
          flowMode,
          showMath,
          probeLayer: probeMap.get(node.id) || null,
        }
      );
    }

    ctx.restore();

    // 5. Guided Pass Tour dimmed drafting veil + crisp animated spotlight stage
    if (tourStage) {
      ctx.save();
      ctx.fillStyle = "rgba(245, 242, 235, 0.72)";
      ctx.fillRect(0, 0, width, height);
      ctx.restore();

      const focusNode = tourStage.nodeId ? this._nodeMap.get(tourStage.nodeId) || null : null;
      const focusState = focusNode ? nodesState[focusNode.id] || null : null;
      drawSpotlightStage(ctx, width, height, tourStage, focusNode, focusState, stepData, {
        timeSec,
        showMath,
      });
      return;
    }

    // 6. Crisp hairline crosshair when hovering
    if ((hovered || hoveredDetail) && pointerScreen) {
      this._drawCrosshair(ctx, pointerScreen.x, pointerScreen.y, width, height);
    }
  }

  _drawDraftingGrid(ctx, width, height, camera) {
    const baseStep = 40;
    const screenStep = baseStep * camera.zoom;
    const minorStep = screenStep < 14 ? baseStep * 4 : baseStep;
    const pxMinor = minorStep * camera.zoom;
    if (pxMinor < 8) return;

    const topLeft = camera.screenToWorld(0, 0);
    const bottomRight = camera.screenToWorld(width, height);
    const startX = Math.floor(topLeft.x / minorStep) * minorStep;
    const startY = Math.floor(topLeft.y / minorStep) * minorStep;

    ctx.save();
    ctx.strokeStyle = COLORS.ruleFaint;
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let x = startX; x <= bottomRight.x; x += minorStep) {
      const sx = Math.round((x - camera.x) * camera.zoom + width * 0.5) + 0.5;
      ctx.moveTo(sx, 0);
      ctx.lineTo(sx, height);
    }
    for (let y = startY; y <= bottomRight.y; y += minorStep) {
      const sy = Math.round((y - camera.y) * camera.zoom + height * 0.5) + 0.5;
      ctx.moveTo(0, sy);
      ctx.lineTo(width, sy);
    }
    ctx.stroke();
    ctx.restore();
  }

  _drawBranchLanes(ctx, graph, lod) {
    const groups = new Map();
    for (const node of graph.nodes) {
      const g = node.branch_group;
      if (!g || g === "main" || g === "trunk") continue;
      const box = getNodeBox(node);
      if (!groups.has(g)) {
        groups.set(g, { minX: box.x, minY: box.y, maxX: box.x + box.w, maxY: box.y + box.h });
      } else {
        const r = groups.get(g);
        r.minX = Math.min(r.minX, box.x);
        r.minY = Math.min(r.minY, box.y);
        r.maxX = Math.max(r.maxX, box.x + box.w);
        r.maxY = Math.max(r.maxY, box.y + box.h);
      }
    }
    if (groups.size === 0) return;

    ctx.save();
    for (const [name, r] of groups.entries()) {
      const pad = 12;
      ctx.fillStyle = "rgba(232, 228, 218, 0.35)";
      ctx.strokeStyle = COLORS.rule;
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 3]);
      ctx.fillRect(r.minX - pad, r.minY - pad, r.maxX - r.minX + pad * 2, r.maxY - r.minY + pad * 2);
      ctx.strokeRect(r.minX - pad, r.minY - pad, r.maxX - r.minX + pad * 2, r.maxY - r.minY + pad * 2);
      ctx.setLineDash([]);

      if (lod !== "macro") {
        ctx.fillStyle = COLORS.inkFaint;
        ctx.font = `600 9px ${FONT_MONO}`;
        ctx.textAlign = "left";
        ctx.textBaseline = "bottom";
        ctx.fillText(String(name).toUpperCase(), r.minX - pad + 4, r.minY - pad - 2);
      }
    }
    ctx.restore();
  }

  _tracePolyline(ctx, pts, isSkip) {
    if (pts.length < 2) return;
    ctx.beginPath();
    ctx.moveTo(pts[0].x, pts[0].y);
    if (pts.length === 4) {
      ctx.bezierCurveTo(pts[1].x, pts[1].y, pts[2].x, pts[2].y, pts[3].x, pts[3].y);
      return;
    }
    for (let i = 1; i < pts.length; i++) {
      ctx.lineTo(pts[i].x, pts[i].y);
    }
    void isSkip;
  }

  _drawArrowHead(ctx, pts, color, size) {
    const end = pts[pts.length - 1];
    const prev = pts[pts.length - 2];
    const angle = Math.atan2(end.y - prev.y, end.x - prev.x);
    ctx.save();
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.moveTo(end.x, end.y);
    ctx.lineTo(end.x - size * Math.cos(angle - 0.42), end.y - size * Math.sin(angle - 0.42));
    ctx.lineTo(end.x - size * Math.cos(angle + 0.42), end.y - size * Math.sin(angle + 0.42));
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  _drawEdge(ctx, edge, gNorm, maxGrad, flowMode, timeSec, isHovered, isRelated, lod) {
    const pts = getEdgePoints(edge, this._nodeMap);
    if (pts.length < 2) return;

    const kind = edge.kind || "flow";
    const isSkip = kind === "skip";
    const gradRatio = Number.isFinite(gNorm) && maxGrad > 0 ? Math.min(1, Math.log10(1 + (gNorm / maxGrad) * 9)) : 0.2;
    const baseW = isHovered ? 2.6 : isRelated ? 2.0 : 1.0 + gradRatio * 1.4;

    ctx.save();
    ctx.lineCap = "butt";
    ctx.lineJoin = "round";

    if (flowMode === "forward" || flowMode === "both") {
      const fwdColor = isSkip ? COLORS.sage : COLORS.slate;
      ctx.strokeStyle = isHovered || isRelated ? fwdColor : isSkip ? "rgba(61,107,82,0.75)" : "rgba(47,93,138,0.62)";
      ctx.lineWidth = flowMode === "both" ? baseW * 0.9 : baseW;
      if (isSkip) ctx.setLineDash([5, 3]);
      this._tracePolyline(ctx, pts, isSkip);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.strokeStyle = fwdColor;
      ctx.lineWidth = Math.max(1.0, baseW * 0.65);
      ctx.setLineDash([6, 18]);
      ctx.lineDashOffset = -(timeSec * 22);
      this._tracePolyline(ctx, pts, isSkip);
      ctx.stroke();
      ctx.setLineDash([]);

      this._drawArrowHead(ctx, pts, fwdColor, lod === "macro" ? 7 : 6);
    }

    if (flowMode === "gradients" || flowMode === "both") {
      const gradAlpha = isHovered || isRelated ? 0.95 : flowMode === "gradients" ? 0.85 : 0.45 + gradRatio * 0.4;
      ctx.strokeStyle = `rgba(201, 74, 46, ${gradAlpha.toFixed(2)})`;
      ctx.lineWidth = flowMode === "gradients" ? baseW * 1.05 : Math.max(0.9, baseW * 0.6);
      ctx.setLineDash(flowMode === "gradients" ? [] : [4, 14]);
      ctx.lineDashOffset = flowMode === "gradients" ? 0 : timeSec * 18;
      this._tracePolyline(ctx, pts, isSkip);
      ctx.stroke();

      if (flowMode === "gradients") {
        ctx.setLineDash([5, 16]);
        ctx.lineDashOffset = timeSec * 24;
        ctx.strokeStyle = COLORS.vermilion;
        ctx.lineWidth = Math.max(1.1, baseW * 0.7);
        this._tracePolyline(ctx, pts, isSkip);
        ctx.stroke();
      }
      ctx.setLineDash([]);
    }

    if ((isSkip || kind === "concat" || isHovered) && lod !== "macro" && pts.length >= 2) {
      const mid = pts[Math.floor(pts.length / 2)];
      const label = isSkip ? "SKIP +" : kind === "concat" ? "CONCAT" : "";
      if (label) {
        ctx.font = `600 9px ${FONT_MONO}`;
        const tw = ctx.measureText(label).width;
        ctx.fillStyle = COLORS.paper;
        ctx.fillRect(mid.x - tw * 0.5 - 3, mid.y - 7, tw + 6, 12);
        ctx.fillStyle = isSkip ? COLORS.sage : COLORS.inkMuted;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(label, mid.x, mid.y - 1);
      }
    }

    ctx.restore();
  }

  _drawNode(ctx, node, box, nodeState, stepKey, lod, isSelected, isHovered, camera, viewW, viewH, opts) {
    const { x, y, w, h } = box;
    const { maxNeurons = 12, timeSec = 0 } = opts || {};

    ctx.save();

    // Draw organic, box-free drafting-table neural network geometry directly on the paper!
    const kind = classifyOpVisual(node);
    const isInput = String(node.op_kind || "").toLowerCase() === "input" || node.id === "input" || node.name === "input";
    const cx = x + w * 0.5;
    const cy = y + h * 0.5;

    if (isSelected || isHovered) {
      // Subtle corner drafting brackets only — no heavy enclosing rectangle
      const tk = 9;
      const p = 6;
      ctx.strokeStyle = isSelected ? COLORS.ochre : COLORS.ink;
      ctx.lineWidth = isSelected ? 2.0 : 1.3;
      ctx.beginPath();
      ctx.moveTo(x - p, y - p + tk); ctx.lineTo(x - p, y - p); ctx.lineTo(x - p + tk, y - p);
      ctx.moveTo(x + w + p - tk, y - p); ctx.lineTo(x + w + p, y - p); ctx.lineTo(x + w + p, y - p + tk);
      ctx.moveTo(x - p, y + h + p - tk); ctx.lineTo(x - p, y + h + p); ctx.lineTo(x - p + tk, y + h + p);
      ctx.moveTo(x + w + p - tk, y + h + p); ctx.lineTo(x + w + p, y + h + p); ctx.lineTo(x + w + p, y + h + p - tk);
      ctx.stroke();
    }

    if (lod === "micro") {
      // Full interactive detail inside spacious virtual frame (still box-free outer look)
      this._drawNodeMicro(ctx, node, box, nodeState, stepKey, camera, viewW, viewH, opts);
      ctx.restore();
      return;
    }

    // 1. Floating layer visual directly on the warm drafting paper
    if (isInput) {
      this._drawFloatingInput(ctx, cx, cy, Math.min(w, h) * 0.86, nodeState, stepKey);
    } else if (kind === "conv") {
      this._drawFloatingConvStack(ctx, cx, cy, w, h, node, nodeState, stepKey, timeSec);
    } else if (kind === "pool") {
      this._drawFloatingPoolGlyph(ctx, cx, cy, w, h, node, timeSec);
    } else if (kind === "linear" || node.is_head) {
      this._drawFloatingNeuronColumn(ctx, cx, cy, w, h, node, nodeState, maxNeurons);
    } else if (kind === "activation") {
      this._drawFloatingActivationGlyph(ctx, cx, cy, Math.min(w, h), node, nodeState);
    } else if (kind === "merge") {
      this._drawFloatingMergeCircle(ctx, cx, cy, Math.min(w, h) * 0.42, node);
    } else if (kind === "norm") {
      this._drawFloatingNormGlyph(ctx, cx, cy, Math.min(w, h));
    } else if (kind === "dropout") {
      this._drawFloatingDropoutGlyph(ctx, cx, cy, Math.min(w, h));
    } else {
      // Clean minimal dot / pill glyph for flatten, standardize, reshape
      ctx.fillStyle = COLORS.paperCell;
      ctx.strokeStyle = COLORS.ruleStrong;
      ctx.lineWidth = 1.25;
      ctx.beginPath();
      ctx.arc(cx, cy, Math.min(18, Math.min(w, h) * 0.34), 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = COLORS.inkMuted;
      ctx.font = `600 9px ${FONT_MONO}`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      const glyph = String(node.op_kind || node.name || "op").slice(0, 4).toUpperCase();
      ctx.fillText(glyph, cx, cy);
    }

    // 2. Clean floating label above & plain-English caption below (no box!)
    ctx.fillStyle = COLORS.ink;
    ctx.font = `700 ${lod === "macro" ? 11 : 10.5}px ${FONT_MONO}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "bottom";
    const label = node.name || node.op_kind || node.id;
    ctx.fillText(label.length > 18 ? `${label.slice(0, 17)}…` : label, cx, y - 5);

    if (lod !== "macro") {
      const sub = getNodeSubtitle(node);
      if (sub) {
        ctx.fillStyle = COLORS.inkMuted;
        ctx.font = `500 9px ${FONT_SANS}`;
        ctx.textBaseline = "top";
        ctx.fillText(sub.length > 26 ? `${sub.slice(0, 25)}…` : sub, cx, y + h + 5);
      }
      const outShape = node.output_shapes?.[0] ?? node.output_shape;
      if (outShape) {
        ctx.fillStyle = COLORS.inkFaint;
        ctx.font = `500 8px ${FONT_MONO}`;
        ctx.textBaseline = "top";
        ctx.fillText(formatShape(outShape), cx, y + h + 17);
      }
    }

    // Dead-ReLU indicator dot
    const dead = nodeState?.dead_relu_pct;
    if (Number.isFinite(dead) && dead > 25) {
      ctx.fillStyle = COLORS.vermilion;
      ctx.beginPath();
      ctx.arc(cx + Math.min(26, w * 0.3), y + 4, 4, 0, Math.PI * 2);
      ctx.fill();
    }

    ctx.restore();
  }

  _drawFloatingInput(ctx, cx, cy, size, nodeState, stepKey) {
    const s = Math.max(36, Math.min(68, size));
    const aBlob = findBlob(nodeState, ["act", "feature_maps", "act_sample"]);
    if (aBlob) {
      this._drawWeightPreview(ctx, `in:${stepKey}`, aBlob, cx - s * 0.5, cy - s * 0.5, s, s, "sequential");
    } else {
      ctx.fillStyle = COLORS.paperCell;
      ctx.strokeStyle = COLORS.ink;
      ctx.lineWidth = 1.4;
      ctx.fillRect(cx - s * 0.5, cy - s * 0.5, s, s);
      ctx.strokeRect(cx - s * 0.5, cy - s * 0.5, s, s);
      // Clean pixel grid hint
      const step = s / 6;
      ctx.strokeStyle = COLORS.ruleFaint;
      ctx.lineWidth = 0.7;
      for (let i = 1; i < 6; i++) {
        ctx.beginPath();
        ctx.moveTo(cx - s * 0.5 + i * step, cy - s * 0.5);
        ctx.lineTo(cx - s * 0.5 + i * step, cy + s * 0.5);
        ctx.moveTo(cx - s * 0.5, cy - s * 0.5 + i * step);
        ctx.lineTo(cx + s * 0.5, cy - s * 0.5 + i * step);
        ctx.stroke();
      }
      ctx.fillStyle = COLORS.slate;
      ctx.font = `700 10px ${FONT_MONO}`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText("IMG", cx, cy);
    }
  }

  _drawFloatingConvStack(ctx, cx, cy, w, h, node, nodeState, stepKey, timeSec) {
    const size = Math.max(34, Math.min(60, Math.min(w * 0.55, h * 0.78)));
    const layers = 3;
    const ox = 7;
    const oy = -6;
    const wData = findBlob(nodeState, ["weight", "weight_sample", "kernel"]);
    const aData = findBlob(nodeState, ["act", "feature_maps", "fmaps", "act_sample"]);

    for (let i = layers - 1; i >= 0; i--) {
      const lx = cx - size * 0.5 + (i - 1) * ox;
      const ly = cy - size * 0.5 + (i - 1) * oy;
      ctx.fillStyle = COLORS.paperCell;
      ctx.fillRect(lx, ly, size, size);
      if (i === 0 && (aData || wData)) {
        this._drawWeightPreview(
          ctx,
          `${node.id}:fstack:${stepKey}`,
          aData || wData,
          lx,
          ly,
          size,
          size,
          aData ? "sequential" : "diverging"
        );
      } else {
        ctx.fillStyle = i === 1 ? "rgba(47,93,138,0.12)" : "rgba(47,93,138,0.06)";
        ctx.fillRect(lx, ly, size, size);
      }
      ctx.strokeStyle = i === 0 ? COLORS.slate : COLORS.inkMuted;
      ctx.lineWidth = i === 0 ? 1.5 : 1;
      ctx.strokeRect(lx, ly, size, size);
    }

    // Animated tiny sliding kernel window on the front slice
    const flx = cx - size * 0.5 - ox;
    const fly = cy - size * 0.5 - oy;
    const kw = size * 0.34;
    const pos = Math.floor(timeSec * 2.2) % 9;
    const kx = flx + (pos % 3) * ((size - kw) / 2);
    const ky = fly + Math.floor(pos / 3) * ((size - kw) / 2);
    ctx.strokeStyle = COLORS.vermilion;
    ctx.lineWidth = 1.6;
    ctx.strokeRect(kx, ky, kw, kw);
  }

  _drawFloatingPoolGlyph(ctx, cx, cy, w, h, node, timeSec) {
    const big = Math.max(26, Math.min(36, h * 0.62));
    const small = big * 0.52;
    const gx = cx - big * 0.78;
    const gy = cy - big * 0.5;
    const cell = big * 0.5;
    const active = Math.floor(timeSec * 1.8) % 4;
    const ar = Math.floor(active / 2);
    const ac = active % 2;

    for (let r = 0; r < 2; r++) {
      for (let c = 0; c < 2; c++) {
        const isWin = r === ar && c === ac;
        ctx.fillStyle = isWin ? COLORS.ochreSoft : COLORS.paperCell;
        ctx.fillRect(gx + c * cell, gy + r * cell, cell, cell);
        ctx.strokeStyle = isWin ? COLORS.ochre : COLORS.inkMuted;
        ctx.lineWidth = isWin ? 1.6 : 0.9;
        ctx.strokeRect(gx + c * cell, gy + r * cell, cell, cell);
      }
    }

    // Arrow shrinking 2x2 -> 1 cell
    const ax1 = gx + big + 4;
    const ax2 = cx + big * 0.48;
    ctx.strokeStyle = COLORS.inkMuted;
    ctx.lineWidth = 1.3;
    ctx.beginPath();
    ctx.moveTo(ax1, cy);
    ctx.lineTo(ax2, cy);
    ctx.lineTo(ax2 - 4, cy - 3);
    ctx.moveTo(ax2, cy);
    ctx.lineTo(ax2 - 4, cy + 3);
    ctx.stroke();

    const sx = ax2 + 4;
    const sy = cy - small * 0.5;
    ctx.fillStyle = COLORS.ochreSoft;
    ctx.fillRect(sx, sy, small, small);
    ctx.strokeStyle = COLORS.ochre;
    ctx.lineWidth = 1.5;
    ctx.strokeRect(sx, sy, small, small);
    void node;
  }

  _drawFloatingNeuronColumn(ctx, cx, cy, w, h, node, nodeState, maxNeurons) {
    const outShape = node.output_shapes?.[0] ?? node.output_shape;
    const total = Array.isArray(outShape) && outShape.length ? Number(outShape[outShape.length - 1]) || 8 : 8;
    const shown = node.is_head ? Math.min(10, total) : Math.max(4, Math.min(Math.min(9, maxNeurons), total));
    const colH = Math.max(44, Math.min(96, h * 1.15));
    const step = shown > 1 ? colH / (shown - 1) : 0;
    const startY = shown > 1 ? cy - colH * 0.5 : cy;
    const r = Math.max(4.5, Math.min(8.5, step * 0.36 || 8));
    const aData = findBlob(nodeState, ["act", "act_sample"])?.data;

    // Draw subtle vertical spine connecting neuron column
    ctx.strokeStyle = COLORS.rule;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(cx, startY);
    ctx.lineTo(cx, startY + (shown - 1) * step);
    ctx.stroke();

    for (let i = 0; i < shown; i++) {
      const ny = startY + i * step;
      const val = aData && aData.length ? Number(aData[i % aData.length]) : 0.35;
      const norm = Math.max(0, Math.min(1, Math.abs(val) / 2.0));
      ctx.fillStyle = node.is_head
        ? `rgba(61, 107, 82, ${(0.18 + norm * 0.72).toFixed(2)})`
        : val >= 0
          ? `rgba(47, 93, 138, ${(0.15 + norm * 0.75).toFixed(2)})`
          : `rgba(201, 74, 46, ${(0.15 + norm * 0.75).toFixed(2)})`;
      ctx.strokeStyle = node.is_head ? COLORS.sage : COLORS.ink;
      ctx.lineWidth = 1.25;
      ctx.beginPath();
      ctx.arc(cx, ny, r, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      if (node.is_head) {
        ctx.fillStyle = COLORS.ink;
        ctx.font = `700 8px ${FONT_MONO}`;
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText(String(i), cx + r + 5, ny);
      }
    }

    if (total > shown) {
      ctx.fillStyle = COLORS.inkFaint;
      ctx.font = `500 8px ${FONT_MONO}`;
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.fillText(`+${total - shown}`, cx, startY + colH + r + 3);
    }
  }

  _drawFloatingActivationGlyph(ctx, cx, cy, size, node, nodeState) {
    const r = Math.max(15, Math.min(24, size * 0.4));
    const kind = `${node.op_kind || ""} ${node.module_type || ""}`.toLowerCase();
    const dead = nodeState?.dead_relu_pct;

    ctx.strokeStyle = COLORS.ruleStrong;
    ctx.lineWidth = 1;
    // Axes
    ctx.beginPath();
    ctx.moveTo(cx - r, cy + r * 0.35);
    ctx.lineTo(cx + r, cy + r * 0.35);
    ctx.moveTo(cx, cy - r * 0.85);
    ctx.lineTo(cx, cy + r * 0.85);
    ctx.stroke();

    // Activation curve
    ctx.strokeStyle = COLORS.ochre;
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    if (kind.includes("sigmoid") || kind.includes("tanh")) {
      for (let i = -10; i <= 10; i++) {
        const t = i / 10;
        const px = cx + t * r * 0.9;
        const py = cy + r * 0.35 - (1 / (1 + Math.exp(-t * 4.2)) - 0.15) * r * 1.1;
        if (i === -10) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
    } else if (kind.includes("gelu")) {
      for (let i = -10; i <= 10; i++) {
        const t = i / 10;
        const x = t * 2.5;
        const g = 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x * x * x)));
        const px = cx + t * r * 0.9;
        const py = cy + r * 0.35 - g * r * 0.45;
        if (i === -10) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
    } else {
      // Crisp ReLU kink
      ctx.moveTo(cx - r * 0.9, cy + r * 0.35);
      ctx.lineTo(cx, cy + r * 0.35);
      ctx.lineTo(cx + r * 0.85, cy - r * 0.72);
    }
    ctx.stroke();

    if (Number.isFinite(dead) && dead > 0) {
      ctx.fillStyle = dead > 25 ? COLORS.vermilion : COLORS.sage;
      ctx.font = `600 8px ${FONT_MONO}`;
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.fillText(`${dead.toFixed(0)}% off`, cx, cy + r * 0.9);
    }
  }

  _drawFloatingMergeCircle(ctx, cx, cy, r, node) {
    const rad = Math.max(13, Math.min(20, r));
    const isCat = `${node.op_kind || ""} ${node.module_type || ""}`.toLowerCase().includes("cat");
    ctx.fillStyle = COLORS.paperCell;
    ctx.strokeStyle = COLORS.sage;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(cx, cy, rad, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = COLORS.sage;
    ctx.font = `700 15px ${FONT_MONO}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(isCat ? "‖" : "+", cx, cy + 0.5);
  }

  _drawFloatingNormGlyph(ctx, cx, cy, size) {
    const r = Math.max(14, Math.min(22, size * 0.36));
    ctx.strokeStyle = COLORS.inkMuted;
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    for (let i = -10; i <= 10; i++) {
      const t = i / 10;
      const px = cx + t * r;
      const py = cy + r * 0.45 - Math.exp(-t * t * 3.8) * r * 1.1;
      if (i === -10) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
  }

  _drawFloatingDropoutGlyph(ctx, cx, cy, size) {
    const r = Math.max(14, Math.min(22, size * 0.38));
    const pts = [
      [-1, -1, true], [0, -1, false], [1, -1, true],
      [-1, 0, true], [0, 0, true], [1, 0, false],
      [-1, 1, false], [0, 1, true], [1, 1, true],
    ];
    for (const [dx, dy, on] of pts) {
      const px = cx + dx * r * 0.65;
      const py = cy + dy * r * 0.65;
      ctx.beginPath();
      ctx.arc(px, py, 3.2, 0, Math.PI * 2);
      if (on) {
        ctx.fillStyle = COLORS.slate;
        ctx.fill();
      } else {
        ctx.strokeStyle = COLORS.inkFaint;
        ctx.setLineDash([2, 2]);
        ctx.lineWidth = 1;
        ctx.stroke();
        ctx.setLineDash([]);
      }
    }
  }

  _drawNodeMacro(ctx, node, box, nodeState) {
    const { x, y, w, h } = box;
    ctx.fillStyle = COLORS.ink;
    ctx.font = `600 12px ${FONT_MONO}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    const label = node.name || node.op_kind || node.id;
    ctx.fillText(label.length > 16 ? `${label.slice(0, 15)}…` : label, x + w * 0.5, y + h * 0.42);

    ctx.fillStyle = COLORS.inkMuted;
    ctx.font = `500 9.5px ${FONT_SANS}`;
    const sub = getNodeSubtitle(node) || (node.op_kind ? node.op_kind.toUpperCase() : "");
    ctx.fillText(sub.length > 26 ? `${sub.slice(0, 25)}…` : sub, x + w * 0.5, y + h * 0.72);

    const dead = nodeState?.dead_relu_pct;
    if (Number.isFinite(dead) && dead > 25) {
      ctx.fillStyle = COLORS.vermilion;
      ctx.beginPath();
      ctx.arc(x + w - 9, y + 10, 4, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  _drawNodeMeso(ctx, node, box, nodeState, stepKey) {
    const { x, y, w, h } = box;
    const pad = 7;

    // Header row
    ctx.fillStyle = COLORS.ink;
    ctx.font = `600 10.5px ${FONT_MONO}`;
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    const title = node.name || node.id;
    ctx.fillText(title.length > 18 ? `${title.slice(0, 17)}…` : title, x + pad, y + 5);

    ctx.fillStyle = COLORS.inkFaint;
    ctx.font = `500 9px ${FONT_MONO}`;
    ctx.textAlign = "right";
    const rightTag = node.params > 0 ? formatParamCount(node.params) : (node.op_kind || "").toUpperCase();
    ctx.fillText(rightTag, x + w - pad, y + 6);

    // Plain-English subtitle right under layer name
    const subtitle = getNodeSubtitle(node);
    if (subtitle) {
      ctx.fillStyle = COLORS.inkMuted;
      ctx.font = `400 8px ${FONT_SANS}`;
      ctx.textAlign = "left";
      ctx.textBaseline = "top";
      ctx.fillText(subtitle.length > 29 ? `${subtitle.slice(0, 28)}…` : subtitle, x + pad, y + 18);
    }

    // Hairline divider
    ctx.strokeStyle = COLORS.ruleFaint;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x + pad, y + 29);
    ctx.lineTo(x + w - pad, y + 29);
    ctx.stroke();

    // Shape callout
    const outShape = node.output_shapes?.[0] ?? node.output_shape;
    ctx.fillStyle = COLORS.inkMuted;
    ctx.font = `500 8.5px ${FONT_MONO}`;
    ctx.textAlign = "left";
    if (outShape && h >= 68) {
      ctx.fillText(formatShape(outShape), x + pad, y + 32);
    }

    // Dead-ReLU badge
    const dead = nodeState?.dead_relu_pct;
    if (Number.isFinite(dead) && (node.is_activation || dead > 0)) {
      const bad = dead > 25;
      const badgeText = `${dead.toFixed(0)}% asleep`;
      const bw = Math.min(w - pad * 2, ctx.measureText(badgeText).width + 8);
      ctx.fillStyle = bad ? COLORS.vermilionSoft : COLORS.sageSoft;
      ctx.fillRect(x + w - pad - bw, y + 31, bw, 11);
      ctx.fillStyle = bad ? COLORS.vermilion : COLORS.sage;
      ctx.textAlign = "right";
      ctx.fillText(badgeText, x + w - pad - 4, y + 32);
    }

    // Inline mini histogram or kernel preview
    const plotY = y + 45;
    const plotH = Math.max(12, h - 52);
    const plotW = w - pad * 2;
    if (plotH >= 14 && plotW >= 32) {
      const wHist = findBlob(nodeState, ["w_hist", "weight_hist"]);
      const gHist = findBlob(nodeState, ["g_hist", "grad_hist"]);
      const aHist = findBlob(nodeState, ["a_hist", "act_hist"]);
      const wData = findBlob(nodeState, ["weight", "weight_sample", "w", "weights", "w_sample", "kernel"]);

      if (wData && (node.is_conv || node.is_linear) && plotH >= 20) {
        const thumbW = Math.min(plotW * 0.42, plotH * 1.4);
        this._drawWeightPreview(ctx, `${node.id}:w:${stepKey}`, wData, x + pad, plotY, thumbW, plotH, "diverging");
        const histX = x + pad + thumbW + 5;
        const histW = plotW - thumbW - 5;
        if (histW > 20) {
          this._drawMiniHistogram(ctx, wHist?.data || gHist?.data || aHist?.data, histX, plotY, histW, plotH, wHist ? COLORS.slate : gHist ? COLORS.vermilion : COLORS.ochre);
        }
      } else if (aHist?.data || wHist?.data || gHist?.data) {
        const chosen = aHist?.data ? [aHist.data, COLORS.ochre] : wHist?.data ? [wHist.data, COLORS.slate] : [gHist.data, COLORS.vermilion];
        this._drawMiniHistogram(ctx, chosen[0], x + pad, plotY, plotW, plotH, chosen[1]);
      } else {
        ctx.strokeStyle = COLORS.rule;
        ctx.strokeRect(x + pad, plotY, plotW, plotH);
        ctx.fillStyle = COLORS.inkFaint;
        ctx.font = `500 8px ${FONT_MONO}`;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(node.op_kind || "layer", x + w * 0.5, plotY + plotH * 0.5);
      }
    }
  }

  _drawNodeMicro(ctx, node, box, nodeState, stepKey, camera, viewW, viewH, opts = {}) {
    const { x, y, w, h } = box;
    const pad = 6;
    const {
      maxNeurons = 12,
      hoveredDetail = null,
      timeSec = 0,
      flowMode = "both",
      showMath = false,
      probeLayer = null,
    } = opts;

    // Header
    ctx.fillStyle = COLORS.ink;
    ctx.font = `700 9px ${FONT_MONO}`;
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.fillText(node.name || node.id, x + pad, y + 4);

    ctx.fillStyle = COLORS.inkMuted;
    ctx.font = `500 7.5px ${FONT_MONO}`;
    ctx.textAlign = "right";
    const meta = [node.op_kind, node.params > 0 ? formatParamCount(node.params) : ""].filter(Boolean).join(" · ");
    ctx.fillText(meta, x + w - pad, y + 5);

    // Plain-English subtitle
    const subtitle = getNodeSubtitle(node);
    ctx.fillStyle = COLORS.inkMuted;
    ctx.font = `400 7px ${FONT_SANS}`;
    ctx.textAlign = "left";
    if (subtitle) {
      ctx.fillText(subtitle.length > 34 ? `${subtitle.slice(0, 33)}…` : subtitle, x + pad, y + 15);
    }

    ctx.strokeStyle = COLORS.rule;
    ctx.lineWidth = 0.75;
    ctx.beginPath();
    ctx.moveTo(x + pad, y + 25);
    ctx.lineTo(x + w - pad, y + 25);
    ctx.stroke();

    // Compact numeric strip (shown concisely in micro mode)
    const wL2 = nodeState?.w_stats?.l2;
    const gL2 = nodeState?.g_stats?.l2;
    const dead = nodeState?.dead_relu_pct;
    ctx.font = `500 6.8px ${FONT_MONO}`;
    ctx.textAlign = "left";
    let statX = x + pad;
    const statY = y + 27;
    if (Number.isFinite(wL2)) {
      ctx.fillStyle = COLORS.slate;
      ctx.fillText(showMath ? `‖w‖${formatSci(wL2, 1)}` : `w:${formatSci(wL2, 1)}`, statX, statY);
      statX += 46;
    }
    if (Number.isFinite(gL2)) {
      ctx.fillStyle = COLORS.vermilion;
      ctx.fillText(showMath ? `‖g‖${formatSci(gL2, 1)}` : `g:${formatSci(gL2, 1)}`, statX, statY);
      statX += 46;
    }
    if (Number.isFinite(dead)) {
      ctx.fillStyle = dead > 25 ? COLORS.vermilion : COLORS.sage;
      ctx.fillText(`${dead.toFixed(0)}% asleep`, statX, statY);
    }

    // Inner animated beginner visual well
    const inner = getMicroInnerBox(box);
    ctx.fillStyle = COLORS.paper;
    ctx.fillRect(inner.x, inner.y, inner.w, inner.h);
    ctx.strokeStyle = COLORS.rule;
    ctx.lineWidth = 0.75;
    ctx.strokeRect(inner.x, inner.y, inner.w, inner.h);

    const visualKind = classifyOpVisual(node);
    const visualOpts = { maxNeurons, hoveredDetail, timeSec, flowMode, showMath, probeLayer };

    ctx.save();
    ctx.beginPath();
    ctx.rect(inner.x + 1, inner.y + 1, Math.max(1, inner.w - 2), Math.max(1, inner.h - 2));
    ctx.clip();

    if (visualKind === "linear" || visualKind === "conv" || visualKind === "pool" || visualKind === "activation" || visualKind === "norm" || visualKind === "dropout" || visualKind === "merge") {
      // Render inside a spacious virtual drafting frame uniformly scaled into `inner`
      // so grids, neurons, arrows, and text never collide or clip inside compact node boxes.
      const vt = getVirtualVisualTransform(inner, visualKind);
      ctx.save();
      ctx.translate(vt.tx, vt.ty);
      ctx.scale(vt.scale, vt.scale);

      if (visualKind === "linear") {
        drawNeuronWeb(ctx, node, nodeState, vt.box, visualOpts);
      } else if (visualKind === "conv") {
        drawConvAnimation(ctx, node, nodeState, vt.box, visualOpts);
      } else if (visualKind === "pool") {
        drawPoolAnimation(ctx, node, nodeState, vt.box, visualOpts);
      } else if (visualKind === "activation") {
        drawActivationAnimation(ctx, node, nodeState, vt.box, visualOpts);
      } else if (visualKind === "norm") {
        drawNormAnimation(ctx, node, nodeState, vt.box, visualOpts);
      } else if (visualKind === "dropout") {
        drawDropoutAnimation(ctx, node, nodeState, vt.box, visualOpts);
      } else if (visualKind === "merge") {
        drawMergeAnimation(ctx, node, nodeState, vt.box, visualOpts);
      }
      ctx.restore();
    } else {
      // Fallback: WebGL2 or Canvas2D weight/activation heatmap or histogram
      const wBlob = findBlob(nodeState, ["weight", "weight_sample", "w", "weights", "w_sample", "kernel"]);
      const aBlob = findBlob(nodeState, ["act", "act_sample", "feature_maps", "fmaps", "a", "acts", "a_sample"]);
      const aHist = findBlob(nodeState, ["a_hist", "act_hist"]);
      const wHist = findBlob(nodeState, ["w_hist", "weight_hist"]);

      if (wBlob) {
        const dims = inferMatrixDims(wBlob.data.length, wBlob.shape);
        const tl = camera.worldToScreen(inner.x, inner.y);
        const drewGl = this.atlas?.gl
          ? this.atlas.drawGlTile(
              `${node.id}:micro-w:${stepKey}`,
              wBlob.data,
              dims.rows,
              dims.cols,
              tl.x,
              tl.y,
              inner.w * camera.zoom,
              inner.h * camera.zoom,
              viewW,
              viewH,
              "diverging"
            )
          : false;
        if (drewGl) ctx.clearRect(inner.x, inner.y, inner.w, inner.h);
        else this._drawWeightPreview(ctx, `${node.id}:micro-w:${stepKey}`, wBlob, inner.x, inner.y, inner.w, inner.h, "diverging");
      } else if (aBlob) {
        this._drawWeightPreview(ctx, `${node.id}:micro-a:${stepKey}`, aBlob, inner.x, inner.y, inner.w, inner.h, "sequential");
      } else if (aHist?.data || wHist?.data) {
        this._drawMiniHistogram(ctx, aHist?.data || wHist?.data, inner.x, inner.y, inner.w, inner.h, aHist?.data ? COLORS.ochre : COLORS.slate);
      } else {
        ctx.fillStyle = COLORS.inkFaint;
        ctx.font = `500 8px ${FONT_MONO}`;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(formatShape(node.output_shapes?.[0]) || subtitle, inner.x + inner.w * 0.5, inner.y + inner.h * 0.5);
      }
    }

    ctx.restore();
  }

  _drawWeightPreview(ctx, cacheKey, blob, x, y, w, h, palette) {
    const dims = inferMatrixDims(blob.data.length, blob.shape);
    const tile = this.atlas.getTileCanvas(cacheKey, blob.data, dims.rows, dims.cols, palette);
    ctx.save();
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(tile, x, y, w, h);
    ctx.strokeStyle = COLORS.rule;
    ctx.lineWidth = 0.75;
    ctx.strokeRect(x, y, w, h);
    ctx.restore();
  }

  _drawMiniHistogram(ctx, bins, x, y, w, h, color) {
    if (!bins || bins.length === 0) return;
    let maxCount = 1;
    for (let i = 0; i < bins.length; i++) {
      if (bins[i] > maxCount) maxCount = bins[i];
    }

    ctx.save();
    ctx.fillStyle = COLORS.paper;
    ctx.fillRect(x, y, w, h);
    ctx.strokeStyle = COLORS.rule;
    ctx.lineWidth = 0.75;
    ctx.strokeRect(x, y, w, h);

    const n = bins.length;
    const barW = Math.max(1, (w - 2) / n);
    ctx.fillStyle = color;
    for (let i = 0; i < n; i++) {
      const ratio = bins[i] / maxCount;
      if (ratio <= 0) continue;
      const bh = Math.max(1, ratio * (h - 3));
      ctx.fillRect(x + 1 + i * barW, y + h - 1 - bh, Math.max(0.75, barW - 0.25), bh);
    }
    ctx.restore();
  }

  _drawCrosshair(ctx, sx, sy, width, height) {
    ctx.save();
    ctx.strokeStyle = "rgba(28, 27, 24, 0.14)";
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 4]);
    ctx.beginPath();
    ctx.moveTo(Math.round(sx) + 0.5, 0);
    ctx.lineTo(Math.round(sx) + 0.5, height);
    ctx.moveTo(0, Math.round(sy) + 0.5);
    ctx.lineTo(width, Math.round(sy) + 0.5);
    ctx.stroke();
    ctx.restore();
  }
}

function inferMatrixDims(len, shape) {
  if (Array.isArray(shape) && shape.length >= 2) {
    const last = Math.max(1, shape[shape.length - 1]);
    const prev = Math.max(1, shape[shape.length - 2]);
    if (shape.length === 2 && last * prev === len) {
      if (last <= 256 && prev <= 256) return { rows: prev, cols: last };
    }
    if (shape.length === 3) {
      const c = Math.max(1, shape[0]);
      const fh = Math.max(1, shape[1]);
      const fw = Math.max(1, shape[2]);
      if (c * fh * fw === len) {
        const gridCols = Math.ceil(Math.sqrt(c));
        const gridRows = Math.ceil(c / gridCols);
        return { rows: Math.max(1, gridRows * fh), cols: Math.max(1, gridCols * fw) };
      }
    }
    if (shape.length === 4) {
      const kh = shape[2];
      const kw = shape[3];
      const count = Math.max(1, Math.floor(len / (kh * kw)));
      const gridCols = Math.ceil(Math.sqrt(count));
      const gridRows = Math.ceil(count / gridCols);
      return { rows: Math.max(1, gridRows * kh), cols: Math.max(1, gridCols * kw) };
    }
  }
  const cols = Math.max(1, Math.min(64, Math.ceil(Math.sqrt(len))));
  const rows = Math.max(1, Math.min(64, Math.ceil(len / cols)));
  return { rows, cols };
}
