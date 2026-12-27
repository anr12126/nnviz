"""Interactive GUI for testing the trained HW12 MLP and CNN digit classifiers.

Usage:
    python draw_digit.py
"""
from pathlib import Path
import sys
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np
from PIL import Image, ImageDraw, ImageTk
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from hw12 import build_cnn, build_mlp
from hw12_support import load_weights

CANVAS_SIZE = 280
BRUSH_RADIUS = 11
RESAMPLE = getattr(Image, "Resampling", Image)


def load_models(weights_dir: Path) -> dict[str, torch.nn.Module]:
    """Build both HW12 architectures and load their saved weights in eval mode."""
    builders = {"MLP": ("mlp.pt", build_mlp), "CNN": ("cnn.pt", build_cnn)}
    models = {}
    for label, (filename, builder) in builders.items():
        weights_path = weights_dir / filename
        if not weights_path.exists():
            raise FileNotFoundError(
                f"Missing {weights_path}. Run `python hw12.py` first to train and save {filename}."
            )
        model = load_weights(builder(), weights_path)
        model.cpu().eval()
        models[label] = model
    return models


def preprocess_drawing(pil_img: Image.Image, center_and_scale: bool = True):
    """Convert the 280x280 grayscale drawing into a (1, 1, 28, 28) tensor in [0, 1].

    Returns `(img_28, tensor)` where `img_28` is a (28, 28) float32 array in [0, 1],
    or `(None, None)` if the canvas is blank.
    """
    arr = np.asarray(pil_img, dtype=np.float32) / 255.0
    if float(arr.max()) <= 0.01:
        return None, None

    if not center_and_scale:
        resized = pil_img.resize((28, 28), RESAMPLE.LANCZOS)
        img_28 = np.clip(np.asarray(resized, dtype=np.float32) / 255.0, 0.0, 1.0)
    else:
        ys, xs = np.where(arr > 0.05)
        if len(ys) == 0:
            ys, xs = np.where(arr > 0.0)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        crop = pil_img.crop((x0, y0, x1, y1))

        crop_w, crop_h = crop.size
        scale = 20.0 / max(crop_w, crop_h)
        new_w = max(1, min(20, int(round(crop_w * scale))))
        new_h = max(1, min(20, int(round(crop_h * scale))))
        glyph = np.asarray(crop.resize((new_w, new_h), RESAMPLE.LANCZOS), dtype=np.float32) / 255.0

        total = float(glyph.sum())
        if total > 0:
            gy, gx = np.mgrid[0:new_h, 0:new_w]
            cy = float((gy * glyph).sum() / total)
            cx = float((gx * glyph).sum() / total)
        else:
            cy, cx = new_h / 2.0, new_w / 2.0

        ox = int(round(14.0 - cx))
        oy = int(round(14.0 - cy))
        ox = max(0, min(28 - new_w, ox))
        oy = max(0, min(28 - new_h, oy))

        img_28 = np.zeros((28, 28), dtype=np.float32)
        img_28[oy : oy + new_h, ox : ox + new_w] = np.clip(glyph, 0.0, 1.0)

    tensor = torch.from_numpy(img_28).unsqueeze(0).unsqueeze(0)
    return img_28, tensor


class ProbabilityPanel(ttk.LabelFrame):
    """Displays the predicted digit and class probability bars (0-9) for one model."""

    BAR_WIDTH = 160
    BAR_HEIGHT = 14

    def __init__(self, parent, title: str):
        super().__init__(parent, text=title, padding=10)
        self.pred_var = tk.StringVar(value="Prediction: —")
        self.pred_label = ttk.Label(self, textvariable=self.pred_var, font=("Helvetica", 13, "bold"))
        self.pred_label.pack(anchor="w", pady=(0, 8))

        self.rows = []
        grid = ttk.Frame(self)
        grid.pack(fill="both", expand=True)

        for digit in range(10):
            digit_lbl = ttk.Label(grid, text=f"{digit}:", width=3, font=("Courier", 12, "bold"))
            digit_lbl.grid(row=digit, column=0, sticky="w", pady=2)

            bar_canvas = tk.Canvas(
                grid,
                width=self.BAR_WIDTH,
                height=self.BAR_HEIGHT,
                bg="#e5e7eb",
                highlightthickness=0,
            )
            bar_canvas.grid(row=digit, column=1, padx=(4, 8), pady=2)
            bar_rect = bar_canvas.create_rectangle(0, 0, 0, self.BAR_HEIGHT, fill="#3b82f6", width=0)

            pct_var = tk.StringVar(value="  0.0%")
            pct_lbl = ttk.Label(grid, textvariable=pct_var, width=7, font=("Courier", 11))
            pct_lbl.grid(row=digit, column=2, sticky="e", pady=2)

            self.rows.append((digit_lbl, bar_canvas, bar_rect, pct_var, pct_lbl))

    def update_probabilities(self, probs: np.ndarray) -> None:
        top_digit = int(np.argmax(probs))
        top_pct = float(probs[top_digit]) * 100.0
        self.pred_var.set(f"Prediction: {top_digit}  ({top_pct:.1f}%)")

        for digit, (digit_lbl, bar_canvas, bar_rect, pct_var, pct_lbl) in enumerate(self.rows):
            p = float(probs[digit])
            width = max(0, min(self.BAR_WIDTH, int(round(p * self.BAR_WIDTH))))
            is_top = digit == top_digit
            color = "#16a34a" if is_top else "#60a5fa"
            bar_canvas.coords(bar_rect, 0, 0, width, self.BAR_HEIGHT)
            bar_canvas.itemconfig(bar_rect, fill=color)
            pct_var.set(f"{p * 100:5.1f}%")
            font_style = ("Courier", 11, "bold") if is_top else ("Courier", 11)
            pct_lbl.configure(font=font_style)

    def reset(self) -> None:
        self.pred_var.set("Prediction: —")
        for _, bar_canvas, bar_rect, pct_var, pct_lbl in self.rows:
            bar_canvas.coords(bar_rect, 0, 0, 0, self.BAR_HEIGHT)
            pct_var.set("  0.0%")
            pct_lbl.configure(font=("Courier", 11))


class DigitDrawerApp:
    """Tkinter application for drawing digits and comparing MLP vs CNN probabilities."""

    def __init__(self, root: tk.Tk, models: dict[str, torch.nn.Module]):
        self.root = root
        self.models = models
        self.root.title("HW12 Digit Recognizer (MLP & CNN)")
        self.root.resizable(False, False)

        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), 0)
        self.draw = ImageDraw.Draw(self.image)
        self.last_pos = None
        self.preview_photo = None
        self.center_var = tk.BooleanVar(value=True)
        self.status_var = tk.StringVar(value="Draw a digit (0–9), then click Predict.")

        main = ttk.Frame(root, padding=14)
        main.pack(fill="both", expand=True)

        # Left column: drawing canvas, controls, and 28x28 input preview
        left = ttk.Frame(main)
        left.grid(row=0, column=0, sticky="n", padx=(0, 14))

        ttk.Label(left, text="Draw Digit Here", font=("Helvetica", 12, "bold")).pack(anchor="w", pady=(0, 6))

        self.canvas = tk.Canvas(
            left,
            width=CANVAS_SIZE,
            height=CANVAS_SIZE,
            bg="black",
            cursor="pencil",
            highlightthickness=2,
            highlightbackground="#4b5563",
        )
        self.canvas.pack()
        self.canvas.bind("<ButtonPress-1>", self._start_stroke)
        self.canvas.bind("<B1-Motion>", self._draw_stroke)
        self.canvas.bind("<ButtonRelease-1>", self._end_stroke)

        btn_row = ttk.Frame(left)
        btn_row.pack(fill="x", pady=(10, 6))
        self.predict_btn = ttk.Button(btn_row, text="Predict", command=self.predict_digit)
        self.predict_btn.pack(side="left", expand=True, fill="x", padx=(0, 5))
        self.clear_btn = ttk.Button(btn_row, text="Clear / New Digit", command=self.clear_canvas)
        self.clear_btn.pack(side="left", expand=True, fill="x", padx=(5, 0))

        ttk.Checkbutton(
            left,
            text="Center & scale (MNIST style)",
            variable=self.center_var,
        ).pack(anchor="w", pady=(2, 8))

        preview_frame = ttk.LabelFrame(left, text="Model Input (28×28)", padding=6)
        preview_frame.pack(anchor="w")
        self.preview_label = ttk.Label(preview_frame)
        self.preview_label.pack()
        self._update_preview(np.zeros((28, 28), dtype=np.float32))

        ttk.Label(left, textvariable=self.status_var, wraplength=CANVAS_SIZE, foreground="#4b5563").pack(
            anchor="w", pady=(8, 0)
        )

        # Right column: MLP and CNN probability panels
        right = ttk.Frame(main)
        right.grid(row=0, column=1, sticky="n")

        self.panels = {
            "MLP": ProbabilityPanel(right, "MLP (mlp.pt)"),
            "CNN": ProbabilityPanel(right, "CNN (cnn.pt)"),
        }
        self.panels["MLP"].grid(row=0, column=0, padx=(0, 10), sticky="n")
        self.panels["CNN"].grid(row=0, column=1, sticky="n")

        self.root.bind("<Return>", lambda _e: self.predict_digit())
        self.root.bind("<Escape>", lambda _e: self.clear_canvas())

    def _paint_point(self, x: int, y: int) -> None:
        r = BRUSH_RADIUS
        self.canvas.create_oval(x - r, y - r, x + r, y + r, fill="white", outline="white")
        self.draw.ellipse([x - r, y - r, x + r, y + r], fill=255)

    def _start_stroke(self, event) -> None:
        self.last_pos = (event.x, event.y)
        self._paint_point(event.x, event.y)

    def _draw_stroke(self, event) -> None:
        if self.last_pos is None:
            self._start_stroke(event)
            return
        x0, y0 = self.last_pos
        x1, y1 = event.x, event.y
        width = BRUSH_RADIUS * 2
        self.canvas.create_line(x0, y0, x1, y1, fill="white", width=width, capstyle=tk.ROUND, smooth=True)
        self.draw.line([x0, y0, x1, y1], fill=255, width=width)
        self._paint_point(x1, y1)
        self.last_pos = (x1, y1)

    def _end_stroke(self, _event) -> None:
        self.last_pos = None

    def _update_preview(self, img_28: np.ndarray) -> None:
        preview_pil = Image.fromarray((img_28 * 255).astype(np.uint8), mode="L").resize(
            (84, 84), RESAMPLE.NEAREST
        )
        self.preview_photo = ImageTk.PhotoImage(preview_pil)
        self.preview_label.configure(image=self.preview_photo)

    def predict_digit(self) -> None:
        img_28, tensor = preprocess_drawing(self.image, center_and_scale=self.center_var.get())
        if tensor is None:
            self.status_var.set("Canvas is blank — draw a digit first.")
            return

        self._update_preview(img_28)
        with torch.no_grad():
            for name, model in self.models.items():
                logits = model(tensor)
                probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
                self.panels[name].update_probabilities(probs)

        self.status_var.set("Click 'Clear / New Digit' (or press Esc) to draw another number.")

    def clear_canvas(self) -> None:
        self.canvas.delete("all")
        self.draw.rectangle([0, 0, CANVAS_SIZE, CANVAS_SIZE], fill=0)
        self.last_pos = None
        self._update_preview(np.zeros((28, 28), dtype=np.float32))
        for panel in self.panels.values():
            panel.reset()
        self.status_var.set("Draw a digit (0–9), then click Predict.")


def main() -> None:
    try:
        models = load_models(SCRIPT_DIR)
    except Exception as exc:
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror("Failed to Load Models", str(exc))
        root.destroy()
        raise SystemExit(1) from exc

    root = tk.Tk()
    DigitDrawerApp(root, models)
    root.mainloop()


if __name__ == "__main__":
    main()
