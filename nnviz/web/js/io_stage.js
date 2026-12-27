/**
 * Large, calm drafting-paper Input -> Output bookend cards for the main Graph stage.
 * Displays a real randomized example entering the network on the left and its live
 * class predictions on the right, updating as you shuffle examples or scrub the timeline.
 */

function renderPixelsToCanvas(canvas, pixels) {
  if (!canvas || !Array.isArray(pixels) || pixels.length === 0) return;
  const h = pixels.length;
  const w = Array.isArray(pixels[0]) ? pixels[0].length : h;
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  const img = ctx.createImageData(w, h);
  for (let y = 0; y < h; y++) {
    const row = pixels[y] || [];
    for (let x = 0; x < w; x++) {
      const v = Math.max(0, Math.min(1, Number(row[x] ?? 0)));
      const idx = (y * w + x) * 4;
      // Warm drafting-paper ink scale: paper (#FAF8F3) -> dark charcoal (#1C1B18)
      const r = Math.round(250 - v * (250 - 28));
      const g = Math.round(248 - v * (248 - 27));
      const b = Math.round(243 - v * (243 - 24));
      img.data[idx] = r;
      img.data[idx + 1] = g;
      img.data[idx + 2] = b;
      img.data[idx + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
}

export function createIOStage(
  inputHost,
  outputHost,
  { onShuffle, onPrev, onNext, onDigitChange, onOpenProbe } = {}
) {
  let collapsed = false;
  let activeDigit = "all";
  let currentExample = null;

  // ── Left: INPUT Bookend Card ───────────────────────────────────────────────
  inputHost.innerHTML = `
    <div class="io-card io-input-card" data-tip="io_input_card">
      <div class="io-card-head">
        <span class="io-badge io-badge-in">INPUT</span>
        <span class="io-meta" id="io-in-label">True: —</span>
      </div>
      <div class="io-preview-wrap">
        <canvas id="io-input-canvas" class="io-input-canvas" width="28" height="28"></canvas>
      </div>
      <div class="io-btn-row">
        <button id="io-btn-prev" class="io-btn" type="button" data-tip="io_prev" aria-label="Previous example">‹</button>
        <button id="io-btn-shuffle" class="io-btn io-btn-primary" type="button" data-tip="io_shuffle">Shuffle</button>
        <button id="io-btn-next" class="io-btn" type="button" data-tip="io_next" aria-label="Next example">›</button>
      </div>
      <div class="io-digit-grid" data-tip="io_digit_pick" role="group" aria-label="Pick digit">
        <button class="io-digit-btn is-active" data-digit="all" type="button">All</button>
        ${Array.from({ length: 10 }, (_, d) => `<button class="io-digit-btn" data-digit="${d}" type="button">${d}</button>`).join("")}
      </div>
      <button id="io-btn-draw" class="io-link-btn" type="button" data-tip="io_draw_own">Draw / Upload your own →</button>
    </div>
  `;

  // ── Right: OUTPUT Bookend Card ─────────────────────────────────────────────
  outputHost.innerHTML = `
    <div class="io-card io-output-card" data-tip="io_output_card">
      <div class="io-card-head">
        <span class="io-badge io-badge-out">OUTPUT</span>
        <span class="io-verdict" id="io-out-verdict" data-tip="io_verdict">—</span>
      </div>
      <div class="io-guess-row">
        <span class="io-guess-digit" id="io-out-digit">—</span>
        <div class="io-guess-meta">
          <div class="io-guess-title" id="io-out-title">Waiting…</div>
          <div class="io-guess-sub" id="io-out-sub">Step —</div>
        </div>
      </div>
      <div class="io-probs" id="io-prob-bars" data-tip="io_prob_bars">
        ${Array.from(
          { length: 10 },
          (_, d) => `
          <div class="io-prob-row" data-prob-digit="${d}">
            <span class="io-prob-d">${d}</span>
            <div class="io-prob-track"><div class="io-prob-fill" style="width:0%"></div></div>
            <span class="io-prob-pct">0%</span>
          </div>`
        ).join("")}
      </div>
      <div class="io-hint" id="io-out-hint">Scrub the timeline to watch this guess improve.</div>
    </div>
  `;

  const inCanvas = inputHost.querySelector("#io-input-canvas");
  const inLabel = inputHost.querySelector("#io-in-label");
  const btnPrev = inputHost.querySelector("#io-btn-prev");
  const btnShuffle = inputHost.querySelector("#io-btn-shuffle");
  const btnNext = inputHost.querySelector("#io-btn-next");
  const btnDraw = inputHost.querySelector("#io-btn-draw");
  const digitBtns = Array.from(inputHost.querySelectorAll(".io-digit-btn"));

  const outVerdict = outputHost.querySelector("#io-out-verdict");
  const outDigit = outputHost.querySelector("#io-out-digit");
  const outTitle = outputHost.querySelector("#io-out-title");
  const outSub = outputHost.querySelector("#io-out-sub");
  const outHint = outputHost.querySelector("#io-out-hint");
  const probRows = Array.from(outputHost.querySelectorAll(".io-prob-row")).map((row) => ({
    row,
    fill: row.querySelector(".io-prob-fill"),
    pct: row.querySelector(".io-prob-pct"),
  }));

  btnPrev.addEventListener("click", () => onPrev?.());
  btnShuffle.addEventListener("click", () => onShuffle?.());
  btnNext.addEventListener("click", () => onNext?.());
  btnDraw.addEventListener("click", () => onOpenProbe?.());

  for (const btn of digitBtns) {
    btn.addEventListener("click", () => {
      const val = btn.dataset.digit;
      activeDigit = val === "all" ? "all" : Number(val);
      for (const b of digitBtns) b.classList.toggle("is-active", b === btn);
      onDigitChange?.(activeDigit === "all" ? null : activeDigit);
    });
  }

  function updateExample(example, { position = 0, total = 0 } = {}) {
    currentExample = example;
    if (!example) {
      inLabel.textContent = "No example";
      const ctx = inCanvas.getContext("2d");
      ctx.clearRect(0, 0, inCanvas.width, inCanvas.height);
      return;
    }
    const labelText = example.label !== undefined && example.label !== null ? `True: ${example.label}` : "Custom";
    inLabel.textContent = total > 0 ? `${labelText} · ${position + 1}/${total}` : labelText;
    renderPixelsToCanvas(inCanvas, example.pixels);
  }

  function setLoading(stepIdx) {
    outTitle.textContent = "Checking…";
    outSub.textContent = `Step ${stepIdx}`;
    outVerdict.textContent = "…";
    outVerdict.className = "io-verdict";
  }

  function updatePrediction(result, { stepIdx = 0, epoch = 0, errorMessage = null } = {}) {
    if (errorMessage || !result || !Array.isArray(result.probs)) {
      outDigit.textContent = "—";
      outTitle.textContent = errorMessage ? "Probe unavailable" : "No prediction yet";
      outSub.textContent = errorMessage || `Step ${stepIdx}`;
      outVerdict.textContent = "—";
      outVerdict.className = "io-verdict";
      for (const r of probRows) {
        r.fill.style.width = "0%";
        r.pct.textContent = "0%";
        r.row.classList.remove("is-top", "is-true");
      }
      return;
    }

    const probs = result.probs;
    const pred = Number.isFinite(result.prediction)
      ? Number(result.prediction)
      : probs.reduce((best, p, i) => (p > probs[best] ? i : best), 0);
    const conf = Number.isFinite(result.confidence) ? Number(result.confidence) : Number(probs[pred] || 0);
    const trueLabel = currentExample?.label;
    const hasLabel = trueLabel !== undefined && trueLabel !== null;
    const isRight = hasLabel && pred === Number(trueLabel);

    outDigit.textContent = String(pred);
    outTitle.textContent = `Guess: ${pred} (${(conf * 100).toFixed(1)}%)`;
    outSub.textContent = `Step ${stepIdx} · Ep ${epoch}`;

    if (hasLabel) {
      outVerdict.textContent = isRight ? "RIGHT" : "WRONG";
      outVerdict.className = `io-verdict ${isRight ? "is-right" : "is-wrong"}`;
      outHint.textContent = isRight
        ? "Nice — try another example or an earlier step to compare."
        : `Missed (true ${trueLabel}). Scrub forward to watch it learn.`;
    } else {
      outVerdict.textContent = `${(conf * 100).toFixed(0)}%`;
      outVerdict.className = "io-verdict";
      outHint.textContent = "Custom input — top guess shown in sage.";
    }

    for (let d = 0; d < probRows.length; d++) {
      const p = Math.max(0, Math.min(1, Number(probs[d] || 0)));
      const item = probRows[d];
      item.fill.style.width = `${(p * 100).toFixed(1)}%`;
      item.pct.textContent = `${(p * 100).toFixed(p >= 0.095 ? 0 : 1)}%`;
      item.row.classList.toggle("is-top", d === pred);
      item.row.classList.toggle("is-true", hasLabel && d === Number(trueLabel) && !isRight);
    }
  }

  function setVisible(visible) {
    const show = Boolean(visible) && !collapsed;
    inputHost.classList.toggle("is-hidden", !show);
    outputHost.classList.toggle("is-hidden", !show);
  }

  return {
    updateExample,
    setLoading,
    updatePrediction,
    setVisible,
    setCollapsed(next) {
      collapsed = Boolean(next);
      setVisible(true);
    },
  };
}
