/**
 * nnviz — Warm Drafting-Paper 3-Part Beginner Tooltip & Delegated Global Tooltips
 *
 * Every tooltip follows a crisp 3-part structure:
 *   1. Title + Category pill
 *   2. "What it does" (plain English)
 *   3. "Why it matters" / Live readings
 *   (+ compact formula row shown ONLY when `showMath` is true)
 */

import {
  getEdgeExplainer,
  getExplainer,
  getNeuronExplainer,
  getNodeExplainer,
  getWeightExplainer,
} from "../explainer.js";

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function buildCardHtml(card, showMath) {
  const title = card?.title || "Info";
  const category = card?.category || "";
  const subtitle = card?.subtitle || "";
  const what = card?.what || "";
  const why = card?.why || "";
  const formula = showMath ? card?.formula : null;
  const rows = Array.isArray(card?.rows) ? card.rows : [];

  const subtitleHtml = subtitle
    ? `<div class="tt-subtitle" style="font-size:11px;color:var(--ink-muted,#5A564D);margin:-2px 0 6px;">${escapeHtml(subtitle)}</div>`
    : "";

  const whatHtml = what
    ? `<div class="tt-section" style="margin-bottom:5px;">
        <div class="tt-label" style="font-family:var(--font-mono,monospace);font-size:9px;letter-spacing:0.06em;text-transform:uppercase;color:var(--ink-faint,#8A8579);margin-bottom:1px;">What it does</div>
        <div class="tt-text" style="font-size:11.5px;line-height:1.38;color:var(--ink,#1C1B18);">${escapeHtml(what)}</div>
      </div>`
    : "";

  const whyHtml = why
    ? `<div class="tt-section" style="margin-bottom:${rows.length || formula ? "6px" : "0"};">
        <div class="tt-label" style="font-family:var(--font-mono,monospace);font-size:9px;letter-spacing:0.06em;text-transform:uppercase;color:var(--ink-faint,#8A8579);margin-bottom:1px;">Why it matters</div>
        <div class="tt-text" style="font-size:11.5px;line-height:1.38;color:var(--ink-muted,#5A564D);">${escapeHtml(why)}</div>
      </div>`
    : "";

  const rowsHtml = rows.length
    ? `<div class="tt-rows tt-live" style="padding-top:5px;border-top:1px solid var(--rule,#D4CFC3);">
        ${rows
          .map(
            ([k, v, cls]) =>
              `<span class="tt-key">${escapeHtml(k)}</span><span class="tt-val ${escapeHtml(cls || "")}">${escapeHtml(v)}</span>`
          )
          .join("")}
      </div>`
    : "";

  const formulaHtml = formula
    ? `<div class="tt-formula" style="margin-top:5px;padding:3px 6px;background:var(--paper-elevated,#EFECE4);border:1px solid var(--rule,#D4CFC3);font-family:var(--font-mono,monospace);font-size:10px;color:var(--slate,#2F5D8A);word-break:break-word;">${escapeHtml(formula)}</div>`
    : "";

  const catHtml = category
    ? `<span class="tt-kind" style="padding:1px 5px;border:1px solid var(--rule,#D4CFC3);background:var(--paper-elevated,#EFECE4);">${escapeHtml(category)}</span>`
    : "";

  return `
    <div class="tt-head">
      <span class="tt-title">${escapeHtml(title)}</span>
      ${catHtml}
    </div>
    ${subtitleHtml}
    ${whatHtml}
    ${whyHtml}
    ${rowsHtml}
    ${formulaHtml}
  `;
}

export class DagTooltip {
  constructor(el, options = {}) {
    this.el = el;
    this.visible = false;
    this.showMath = Boolean(options.showMath);
    this._lastCard = null;
    this._lastPos = null;
  }

  setShowMath(bool) {
    this.showMath = Boolean(bool);
    if (this.visible && this._lastCard && this._lastPos) {
      this.el.innerHTML = buildCardHtml(this._lastCard, this.showMath);
      this._position(
        this._lastPos.sx,
        this._lastPos.sy,
        this._lastPos.viewportW,
        this._lastPos.viewportH
      );
    }
  }

  hide() {
    if (!this.visible) return;
    this.visible = false;
    this._lastCard = null;
    this._lastPos = null;
    this.el.classList.remove("is-visible");
  }

  showCard(card, sx, sy, viewportW, viewportH) {
    if (!this.el || !card) return;
    this._lastCard = card;
    const vw = viewportW ?? window.innerWidth;
    const vh = viewportH ?? window.innerHeight;
    this._lastPos = { sx, sy, viewportW: vw, viewportH: vh };
    this.el.innerHTML = buildCardHtml(card, this.showMath);
    this._position(sx, sy, vw, vh);
  }

  showNode(node, nodeState, sx, sy, viewportW, viewportH) {
    this.showCard(getNodeExplainer(node, nodeState), sx, sy, viewportW, viewportH);
  }

  showEdge(edge, srcNode, dstNode, gradNorm, sx, sy, viewportW, viewportH) {
    this.showCard(getEdgeExplainer(edge, srcNode, dstNode, gradNorm), sx, sy, viewportW, viewportH);
  }

  showNeuron(node, info, sx, sy, viewportW, viewportH) {
    this.showCard(getNeuronExplainer(node, info), sx, sy, viewportW, viewportH);
  }

  showWeight(info, sx, sy, viewportW, viewportH) {
    this.showCard(getWeightExplainer(info), sx, sy, viewportW, viewportH);
  }

  _position(sx, sy, viewportW, viewportH) {
    this.el.classList.add("is-visible");
    this.visible = true;

    const pad = 12;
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

/**
 * Resolve a tooltip card from a DOM element's `data-tip*` attributes.
 * @param {Element} el
 * @returns {object|null}
 */
function cardFromElement(el) {
  const key = el.getAttribute("data-tip");
  const customTitle = el.getAttribute("data-tip-title");
  const customWhat = el.getAttribute("data-tip-what");
  const customWhy = el.getAttribute("data-tip-why");
  const customCat = el.getAttribute("data-tip-category");
  const customFormula = el.getAttribute("data-tip-formula");

  if (!key && !customTitle && !customWhat) return null;

  const base = key ? getExplainer(key) : null;
  return {
    title: customTitle || base?.title || "Info",
    category: customCat || base?.category || "Control",
    subtitle: el.getAttribute("data-tip-subtitle") || null,
    what: customWhat || base?.what || "",
    why: customWhy || base?.why || "",
    formula: customFormula || base?.formula || null,
    rows: [],
  };
}

/**
 * Attach delegated hover & keyboard-focus tooltips for any element on the page
 * bearing `data-tip="<key>"` or `data-tip-title` / `data-tip-what`.
 *
 * @param {HTMLElement} tooltipEl
 * @param {{getShowMath?: () => boolean}} [options]
 * @returns {{setShowMath: (bool: boolean) => void, destroy: () => void}}
 */
export function attachGlobalTooltips(tooltipEl, { getShowMath } = {}) {
  const tip = new DagTooltip(tooltipEl, {
    showMath: typeof getShowMath === "function" ? Boolean(getShowMath()) : false,
  });

  if (tooltipEl) {
    tooltipEl.style.position = "fixed";
    tooltipEl.style.pointerEvents = "none";
    tooltipEl.style.maxWidth = "300px";
  }

  let activeTarget = null;
  let lastPointer = { x: 0, y: 0 };

  const syncShowMath = () => {
    if (typeof getShowMath === "function") {
      tip.showMath = Boolean(getShowMath());
    }
  };

  const findTipTarget = (node) => {
    if (!(node instanceof Element)) return null;
    return node.closest("[data-tip], [data-tip-title], [data-tip-what]");
  };

  const showForTarget = (target, x, y) => {
    const card = cardFromElement(target);
    if (!card) return;
    syncShowMath();
    tip.showCard(card, x, y, window.innerWidth, window.innerHeight);
  };

  const onPointerOver = (e) => {
    const target = findTipTarget(e.target);
    if (!target) {
      if (activeTarget) {
        activeTarget = null;
        tip.hide();
      }
      return;
    }
    if (target === activeTarget) return;
    activeTarget = target;
    lastPointer = { x: e.clientX, y: e.clientY };
    showForTarget(target, e.clientX, e.clientY);
  };

  const onPointerMove = (e) => {
    lastPointer = { x: e.clientX, y: e.clientY };
    if (!activeTarget || !tip.visible) return;
    tip._position(e.clientX, e.clientY, window.innerWidth, window.innerHeight);
  };

  const onPointerOut = (e) => {
    if (!activeTarget) return;
    const related = e.relatedTarget;
    if (related instanceof Element && activeTarget.contains(related)) return;
    const next = findTipTarget(related);
    if (next === activeTarget) return;
    activeTarget = null;
    tip.hide();
  };

  const onFocusIn = (e) => {
    const target = findTipTarget(e.target);
    if (!target) return;
    activeTarget = target;
    const rect = target.getBoundingClientRect();
    showForTarget(target, rect.left + rect.width * 0.5, rect.bottom + 4);
  };

  const onFocusOut = () => {
    if (!activeTarget) return;
    activeTarget = null;
    tip.hide();
  };

  const onKeyDown = (e) => {
    if (e.key === "Escape" && tip.visible) {
      activeTarget = null;
      tip.hide();
    }
  };

  document.addEventListener("pointerover", onPointerOver, true);
  document.addEventListener("pointermove", onPointerMove, true);
  document.addEventListener("pointerout", onPointerOut, true);
  document.addEventListener("focusin", onFocusIn, true);
  document.addEventListener("focusout", onFocusOut, true);
  document.addEventListener("keydown", onKeyDown, true);

  return {
    setShowMath(bool) {
      tip.setShowMath(bool);
      if (activeTarget && tip.visible) {
        showForTarget(activeTarget, lastPointer.x, lastPointer.y);
      }
    },
    destroy() {
      document.removeEventListener("pointerover", onPointerOver, true);
      document.removeEventListener("pointermove", onPointerMove, true);
      document.removeEventListener("pointerout", onPointerOut, true);
      document.removeEventListener("focusin", onFocusIn, true);
      document.removeEventListener("focusout", onFocusOut, true);
      document.removeEventListener("keydown", onKeyDown, true);
      tip.hide();
    },
  };
}
