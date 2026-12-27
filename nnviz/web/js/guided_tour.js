/**
 * Guided Pass Tour controller & drafting-paper Story Card UI.
 * Pure modern ES module, zero build step.
 */

const SPEEDS = {
  slow: { label: "Slow", ms: 5200 },
  normal: { label: "Normal", ms: 3400 },
  fast: { label: "Fast", ms: 2000 },
};

function fmtShapeShort(shape) {
  if (!Array.isArray(shape) || shape.length === 0) return "";
  return `[${shape.join("×")}]`;
}

function classifyOpType(node) {
  if (!node) return "generic";
  const op = String(node.op_kind || "").toLowerCase();
  const name = String(node.name || "").toLowerCase();
  if (op === "input" || name === "input" || node.is_input) return "input";
  if (node.is_head) return "head";
  if (node.is_conv || op.includes("conv")) return "conv";
  if (node.is_pool || op.includes("pool")) return "pool";
  if (node.is_norm || op.includes("norm")) return "norm";
  if (op.includes("dropout")) return "dropout";
  if (node.is_merge || op === "add" || op === "concat" || op === "cat") return "merge";
  if (node.is_activation || ["relu", "leakyrelu", "gelu", "sigmoid", "tanh"].some((k) => op.includes(k))) {
    return "activation";
  }
  if (node.is_linear || op.includes("linear")) return "linear";
  return "generic";
}

function captionForLayer(node, opType) {
  const name = node?.name || node?.id || "This layer";
  const outShape = fmtShapeShort(node?.output_shapes?.[0] ?? node?.out_shape);
  const shapeNote = outShape ? ` → outputs ${outShape}` : "";

  switch (opType) {
    case "input":
      return `Raw data enters at "${name}" as plain numbers (like pixel brightness)${shapeNote}.`;
    case "conv":
      return `"${name}" slides tiny pattern-detectors across the image to spot edges, corners, and shapes${shapeNote}.`;
    case "norm":
      return `"${name}" re-centers the numbers around zero so training stays calm and balanced${shapeNote}.`;
    case "activation":
      return `"${name}" decides which signals pass through (ReLU simply turns negative numbers into 0)${shapeNote}.`;
    case "pool":
      return `"${name}" zooms out by summarizing each small patch into one stronger number${shapeNote}.`;
    case "dropout":
      return `"${name}" temporarily switches off random neurons so the network cannot just memorize examples${shapeNote}.`;
    case "merge":
      return `"${name}" combines parallel paths so earlier details stay connected to deeper layers${shapeNote}.`;
    case "linear":
      return `"${name}" connects every incoming clue with learned weights (+ amplifies, − suppresses)${shapeNote}.`;
    case "head":
      return `"${name}" produces the final score for each possible answer — highest score wins${shapeNote}.`;
    default:
      return `"${name}" transforms the incoming numbers before handing them forward${shapeNote}.`;
  }
}

function mathNoteForOp(opType, node) {
  switch (opType) {
    case "input": return "x ∈ ℝ^{shape}";
    case "conv": return "y[c,i,j] = Σ (patch × kernel) + bias";
    case "norm": return "x̂ = (x − μ) / √(σ² + ε)";
    case "activation": return String(node?.op_kind || "").toLowerCase().includes("relu") ? "ReLU(x) = max(0, x)" : "y = f(x)";
    case "pool": return String(node?.op_kind || "").toLowerCase().includes("avg") ? "y = mean(2×2 patch)" : "y = max(2×2 patch)";
    case "dropout": return "y = x ⊙ mask / (1 − p)";
    case "merge": return String(node?.op_kind || "").toLowerCase().includes("cat") ? "y = concat(A, B)" : "y = F(x) + x";
    case "linear": return "y = xWᵀ + b";
    case "head": return "logits = xWᵀ + b  →  p = softmax(logits)";
    default: return "";
  }
}

/**
 * Build an ordered beginner story directly from the real loaded graph.
 * Every stage: { id, index, total, phase, nodeId, title, badge, caption, mathNote, opType }.
 */
export function buildTourStages(graph, stepData = null) {
  const nodes = Array.isArray(graph?.nodes) ? graph.nodes : [];
  const picked = [];
  const seenTypes = new Set();

  // Order nodes left-to-right by layout X if available
  const sorted = [...nodes].sort((a, b) => {
    const ax = Number(a?.attrs?.layout?.x ?? a?.layout?.x ?? 0);
    const bx = Number(b?.attrs?.layout?.x ?? b?.layout?.x ?? 0);
    return ax - bx;
  });

  // Always include first input node if present
  const inputNode = sorted.find((n) => classifyOpType(n) === "input") || sorted[0] || null;
  if (inputNode) {
    const t = classifyOpType(inputNode);
    picked.push({ node: inputNode, opType: t === "generic" ? "input" : t });
    seenTypes.add("input");
    seenTypes.add(t);
  }

  // Pick one representative node per major op family in forward order
  const representativeOrder = ["conv", "norm", "activation", "pool", "dropout", "merge", "linear"];
  for (const node of sorted) {
    if (node === inputNode) continue;
    const t = classifyOpType(node);
    if (representativeOrder.includes(t) && !seenTypes.has(t)) {
      picked.push({ node, opType: t });
      seenTypes.add(t);
    }
  }

  // Include head (or last node) if not already picked
  const headNode = sorted.find((n) => classifyOpType(n) === "head") || (sorted.length > 1 ? sorted[sorted.length - 1] : null);
  if (headNode && !picked.some((p) => p.node.id === headNode.id)) {
    const t = classifyOpType(headNode);
    picked.push({ node: headNode, opType: t === "generic" ? "head" : t });
  }

  const rawStages = [];
  for (const { node, opType } of picked) {
    rawStages.push({
      id: `fwd-${node.id}`,
      phase: "FORWARD",
      nodeId: node.id,
      title: node.name || node.id,
      badge: "FORWARD PASS",
      caption: captionForLayer(node, opType),
      mathNote: mathNoteForOp(opType, node),
      opType,
    });
  }

  // Training loop finale: Loss → Backward → Update
  const lossVal = Number.isFinite(stepData?.loss) ? Number(stepData.loss) : null;
  const lrVal = Number.isFinite(stepData?.lr) ? Number(stepData.lr) : null;
  const lastNodeId = headNode?.id || picked[picked.length - 1]?.node?.id || null;

  rawStages.push({
    id: "loss-check",
    phase: "LOSS",
    nodeId: lastNodeId,
    title: "Loss (Check the Guess)",
    badge: "CHECK THE GUESS",
    caption:
      lossVal !== null
        ? `Compare the network's guess to the true answer. Right now the error score (Loss) is ${lossVal.toFixed(3)} — lower is better.`
        : "Compare the network's guess to the true answer. The gap becomes a single error score called Loss.",
    mathNote: "L = CrossEntropy(prediction, truth)",
    opType: "loss",
  });

  rawStages.push({
    id: "backward-pass",
    phase: "BACKWARD",
    nodeId: picked.length > 1 ? picked[Math.floor(picked.length / 2)].node.id : lastNodeId,
    title: "Backward Pass (Blame the Error)",
    badge: "BACKWARD PASS",
    caption:
      "Now the error travels backward from output to input, measuring how much each weight contributed to the mistake.",
    mathNote: "∂L/∂w  computed backward via the chain rule",
    opType: "backward",
  });

  rawStages.push({
    id: "weight-update",
    phase: "UPDATE",
    nodeId: picked.find((p) => p.opType === "linear" || p.opType === "conv")?.node?.id || lastNodeId,
    title: "Weight Update (Nudge to Improve)",
    badge: "NUDGE WEIGHTS",
    caption:
      lrVal !== null
        ? `Every weight takes a tiny step to reduce the error (learning rate = ${lrVal < 0.001 ? lrVal.toExponential(1) : lrVal}). Repeat thousands of times and the network learns!`
        : "Every weight takes a tiny step opposite its blame signal. Repeat thousands of times and the network learns!",
    mathNote: "w ← w − lr × (∂L/∂w)",
    opType: "update",
  });

  const total = rawStages.length;
  return rawStages.map((s, index) => ({ ...s, index, total }));
}

/**
 * Stateful controller for stepping and auto-playing the Guided Pass Tour.
 */
export function createGuidedTourController({ onStageChange, onExit } = {}) {
  let active = false;
  let stages = [];
  let index = 0;
  let playing = false;
  let speed = "normal";
  let timer = null;

  function clearTimer() {
    if (timer !== null) {
      clearInterval(timer);
      timer = null;
    }
  }

  function getState() {
    return {
      active,
      index,
      total: stages.length,
      playing,
      speed,
      stage: stages[index] || null,
    };
  }

  function emit() {
    if (typeof onStageChange === "function") {
      onStageChange(getState(), stages[index] || null);
    }
  }

  function scheduleTimer() {
    clearTimer();
    if (!active || !playing || stages.length <= 1) return;
    const ms = SPEEDS[speed]?.ms ?? SPEEDS.normal.ms;
    timer = setInterval(() => {
      if (index < stages.length - 1) {
        index += 1;
      } else {
        index = 0;
      }
      emit();
    }, ms);
  }

  return {
    start(graph, stepData) {
      stages = buildTourStages(graph, stepData);
      active = true;
      index = 0;
      playing = false;
      clearTimer();
      emit();
    },

    stop() {
      if (!active && !playing) return;
      active = false;
      playing = false;
      clearTimer();
      emit();
      if (typeof onExit === "function") onExit();
    },

    isActive() {
      return active;
    },

    next() {
      if (!active || stages.length === 0) return;
      index = (index + 1) % stages.length;
      emit();
    },

    prev() {
      if (!active || stages.length === 0) return;
      index = (index - 1 + stages.length) % stages.length;
      emit();
    },

    goTo(idx) {
      if (!active || stages.length === 0) return;
      const n = Math.max(0, Math.min(stages.length - 1, Math.round(Number(idx) || 0)));
      index = n;
      emit();
    },

    togglePlay() {
      if (!active) return;
      playing = !playing;
      scheduleTimer();
      emit();
    },

    setSpeed(s) {
      if (!SPEEDS[s]) return;
      speed = s;
      if (playing) scheduleTimer();
      emit();
    },

    getState,

    updateData(graph, stepData) {
      const prevId = stages[index]?.id;
      stages = buildTourStages(graph, stepData);
      if (stages.length === 0) {
        index = 0;
      } else if (prevId) {
        const found = stages.findIndex((s) => s.id === prevId);
        index = found >= 0 ? found : Math.min(index, stages.length - 1);
      } else {
        index = Math.min(index, stages.length - 1);
      }
      if (active) emit();
    },

    destroy() {
      clearTimer();
      active = false;
      playing = false;
    },
  };
}

/**
 * Crisp warm drafting-paper Story Card UI component for the Guided Pass Tour.
 */
export function createTourCard(container, { onPrev, onNext, onTogglePlay, onSpeedChange, onExit } = {}) {
  const card = document.createElement("div");
  card.className = "tour-story-card";
  card.setAttribute("role", "region");
  card.setAttribute("aria-label", "Guided Pass Tour");
  card.style.cssText = [
    "display:none",
    "position:absolute",
    "left:50%",
    "bottom:16px",
    "transform:translateX(-50%)",
    "width:min(580px, calc(100% - 28px))",
    "background:#FAF8F3",
    "border:1px solid #BDB6A6",
    "border-radius:2px",
    "padding:12px 14px",
    "color:#1C1B18",
    "font-family:'Inter','Helvetica Neue',Helvetica,Arial,system-ui,sans-serif",
    "z-index:35",
  ].join(";");

  card.innerHTML = `
    <div style="display:flex;align-items:center;justify-content:space-between;gap:10px;margin-bottom:6px;">
      <div style="display:flex;align-items:center;gap:8px;min-width:0;">
        <span data-tour="badge" style="font-family:'SF Mono',ui-monospace,Menlo,monospace;font-size:10px;font-weight:700;letter-spacing:0.05em;padding:2px 6px;border:1px solid #D4CFC3;background:#EFECE4;color:#2F5D8A;white-space:nowrap;">FORWARD PASS</span>
        <span data-tour="title" style="font-size:13px;font-weight:700;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">Layer</span>
      </div>
      <div style="display:flex;align-items:center;gap:8px;flex-shrink:0;">
        <span data-tour="counter" style="font-family:'SF Mono',ui-monospace,Menlo,monospace;font-size:10.5px;color:#5A564D;font-variant-numeric:tabular-nums;">1 / 1</span>
        <button data-tour="exit" type="button" style="border:1px solid #D4CFC3;background:#EFECE4;color:#5A564D;font-size:11px;padding:2px 7px;cursor:pointer;border-radius:1px;">Exit Tour</button>
      </div>
    </div>
    <p data-tour="caption" style="margin:0 0 8px 0;font-size:12.5px;line-height:1.45;color:#1C1B18;"></p>
    <div data-tour="math" style="display:none;margin:0 0 8px 0;padding:4px 8px;background:#EFECE4;border-left:2px solid #2F5D8A;font-family:'SF Mono',ui-monospace,Menlo,monospace;font-size:11px;color:#5A564D;"></div>
    <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;border-top:1px solid #E4E0D6;padding-top:8px;">
      <div style="display:flex;align-items:center;gap:6px;">
        <button data-tour="prev" type="button" style="border:1px solid #D4CFC3;background:#F5F2EB;color:#1C1B18;font-size:11.5px;padding:3px 9px;cursor:pointer;border-radius:1px;">← Prev</button>
        <button data-tour="play" type="button" style="border:1px solid #2F5D8A;background:#2F5D8A;color:#FAF8F3;font-size:11.5px;font-weight:600;padding:3px 11px;cursor:pointer;border-radius:1px;min-width:68px;">Play</button>
        <button data-tour="next" type="button" style="border:1px solid #D4CFC3;background:#F5F2EB;color:#1C1B18;font-size:11.5px;padding:3px 9px;cursor:pointer;border-radius:1px;">Next →</button>
      </div>
      <div style="display:flex;align-items:center;gap:4px;" role="group" aria-label="Tour speed">
        ${Object.entries(SPEEDS).map(([k, v]) => (
          `<button data-tour-speed="${k}" type="button" style="border:1px solid #D4CFC3;background:#F5F2EB;color:#5A564D;font-size:10.5px;padding:2px 7px;cursor:pointer;border-radius:1px;">${v.label}</button>`
        )).join("")}
      </div>
    </div>
  `;

  if (container) container.appendChild(card);

  const elBadge = card.querySelector('[data-tour="badge"]');
  const elTitle = card.querySelector('[data-tour="title"]');
  const elCounter = card.querySelector('[data-tour="counter"]');
  const elCaption = card.querySelector('[data-tour="caption"]');
  const elMath = card.querySelector('[data-tour="math"]');
  const btnPrev = card.querySelector('[data-tour="prev"]');
  const btnPlay = card.querySelector('[data-tour="play"]');
  const btnNext = card.querySelector('[data-tour="next"]');
  const btnExit = card.querySelector('[data-tour="exit"]');
  const speedBtns = Array.from(card.querySelectorAll("[data-tour-speed]"));

  const handlePrev = () => onPrev?.();
  const handleNext = () => onNext?.();
  const handlePlay = () => onTogglePlay?.();
  const handleExit = () => onExit?.();

  btnPrev.addEventListener("click", handlePrev);
  btnNext.addEventListener("click", handleNext);
  btnPlay.addEventListener("click", handlePlay);
  btnExit.addEventListener("click", handleExit);
  const speedHandlers = speedBtns.map((btn) => {
    const fn = () => onSpeedChange?.(btn.getAttribute("data-tour-speed"));
    btn.addEventListener("click", fn);
    return [btn, fn];
  });

  return {
    setVisible(bool) {
      card.style.display = bool ? "block" : "none";
    },

    update(state, stage, showMath = false) {
      if (!state || !state.active || !stage) {
        card.style.display = "none";
        return;
      }
      card.style.display = "block";
      const phase = String(stage.phase || "FORWARD").toUpperCase();
      const badgeColor =
        phase === "LOSS" || phase === "BACKWARD"
          ? "#C94A2E"
          : phase === "UPDATE"
            ? "#3D6B52"
            : "#2F5D8A";

      elBadge.textContent = stage.badge || phase;
      elBadge.style.color = badgeColor;
      elBadge.style.borderColor = badgeColor;
      elTitle.textContent = stage.title || "Layer";
      elCounter.textContent = `${(stage.index ?? 0) + 1} / ${stage.total ?? state.total ?? 1}`;
      elCaption.textContent = stage.caption || "";

      if (showMath && stage.mathNote) {
        elMath.style.display = "block";
        elMath.textContent = stage.mathNote;
      } else {
        elMath.style.display = "none";
      }

      btnPlay.textContent = state.playing ? "Pause" : "Play";
      for (const btn of speedBtns) {
        const activeSpeed = btn.getAttribute("data-tour-speed") === state.speed;
        btn.style.background = activeSpeed ? "#EFECE4" : "#F5F2EB";
        btn.style.color = activeSpeed ? "#1C1B18" : "#5A564D";
        btn.style.borderColor = activeSpeed ? "#BDB6A6" : "#D4CFC3";
        btn.style.fontWeight = activeSpeed ? "700" : "400";
      }
    },

    destroy() {
      btnPrev.removeEventListener("click", handlePrev);
      btnNext.removeEventListener("click", handleNext);
      btnPlay.removeEventListener("click", handlePlay);
      btnExit.removeEventListener("click", handleExit);
      for (const [btn, fn] of speedHandlers) {
        btn.removeEventListener("click", fn);
      }
      card.remove();
    },
  };
}
