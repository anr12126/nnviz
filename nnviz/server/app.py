"""Application state, run discovery, static resolution, and probe dispatch."""

from __future__ import annotations

import base64
import io
import json
import mimetypes
import re
import urllib.parse
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from nnviz.server.ws import WSHub

DEFAULT_WEB_DIR = Path(__file__).resolve().parent.parent / "web"

MIME_TYPES: dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".htm": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".ico": "image/x-icon",
    ".json": "application/json; charset=utf-8",
    ".woff": "font/woff",
    ".woff2": "font/woff2",
    ".wasm": "application/wasm",
    ".txt": "text/plain; charset=utf-8",
    ".nnviz": "application/octet-stream",
}


def guess_mime(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in MIME_TYPES:
        return MIME_TYPES[ext]
    guessed, _ = mimetypes.guess_type(str(path))
    return guessed or "application/octet-stream"


def _slugify_run_id(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", text.strip()).strip("-")
    return slug or "run"


def normalize_mnist_28x28(arr: np.ndarray) -> np.ndarray:
    """Center and scale a (28, 28) float32 drawing in [0, 1] to MNIST convention.

    Matches ``examples/hw12_mnist/draw_digit.py`` ``preprocess_drawing(center_and_scale=True)``:
    crop tight bounding box, scale longest side to 20 px with LANCZOS, and place
    so the glyph center of mass lands at (14.0, 14.0).
    """
    arr = np.clip(np.asarray(arr, dtype=np.float32), 0.0, 1.0)
    if arr.shape != (28, 28):
        raise ValueError(f"Expected (28, 28) array, got {arr.shape}")
    if float(arr.max()) <= 0.01:
        return np.zeros((28, 28), dtype=np.float32)

    ys, xs = np.where(arr > 0.05)
    if len(ys) == 0:
        ys, xs = np.where(arr > 0.0)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1

    from PIL import Image  # type: ignore

    resample = getattr(Image, "Resampling", Image).LANCZOS
    pil_crop = Image.fromarray(np.round(arr[y0:y1, x0:x1] * 255.0).astype(np.uint8), mode="L")
    crop_w, crop_h = pil_crop.size
    scale = 20.0 / max(crop_w, crop_h)
    new_w = max(1, min(20, int(round(crop_w * scale))))
    new_h = max(1, min(20, int(round(crop_h * scale))))
    glyph = np.asarray(pil_crop.resize((new_w, new_h), resample), dtype=np.float32) / 255.0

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

    out = np.zeros((28, 28), dtype=np.float32)
    out[oy : oy + new_h, ox : ox + new_w] = np.clip(glyph, 0.0, 1.0)
    return out


def _decode_image_to_28x28(body: dict[str, Any]) -> np.ndarray:
    """Parse ``pixels`` (28x28 floats 0..1) or base64 image into a (28, 28) float32 array."""
    if "pixels" in body and body["pixels"] is not None:
        arr = np.asarray(body["pixels"], dtype=np.float32)
        if arr.ndim == 1 and arr.size == 784:
            arr = arr.reshape(28, 28)
        elif arr.ndim == 2 and arr.shape == (28, 28):
            pass
        elif arr.ndim == 3 and arr.shape[-2:] == (28, 28):
            arr = arr[0]
        else:
            raise ValueError(f"Expected 28x28 pixels array, got shape {arr.shape}")
        if arr.max() > 1.5:
            arr = arr / 255.0
        return np.clip(arr, 0.0, 1.0)

    b64_val = body.get("image") or body.get("image_b64") or body.get("data_url")
    if b64_val and isinstance(b64_val, str):
        if "," in b64_val and b64_val.strip().startswith("data:"):
            b64_val = b64_val.split(",", 1)[1]
        raw = base64.b64decode(b64_val)
        try:
            from PIL import Image  # type: ignore
        except ImportError as exc:
            raise ValueError("Pillow is required to decode base64 image probes") from exc
        img = Image.open(io.BytesIO(raw)).convert("L").resize((28, 28))
        arr = np.asarray(img, dtype=np.float32) / 255.0
        return np.clip(arr, 0.0, 1.0)

    raise ValueError("Request JSON must include 'pixels' (28x28 floats) or 'image' (base64)")


class NNVizApp:
    """Stateful backend backing the HTTP API and live WebSocket hub."""

    def __init__(
        self,
        paths: Optional[list[Path | str]] = None,
        *,
        web_dir: Optional[Path | str] = None,
        ws_hub: Optional[WSHub] = None,
        model_registry: Optional[dict[str, Callable[[], Any]]] = None,
    ) -> None:
        self.web_dir: Path = Path(web_dir).resolve() if web_dir else DEFAULT_WEB_DIR.resolve()
        self.ws_hub: WSHub = ws_hub if ws_hub is not None else WSHub()
        self.model_registry: dict[str, Callable[[], Any]] = dict(model_registry or {})

        self._run_dirs: list[Path] = []
        self._explicit_files: list[Path] = []
        self._reader_cache: dict[str, tuple[float, int, Any]] = {}
        self._examples_cache: Optional[tuple[np.ndarray, np.ndarray, str]] = None

        if paths:
            for p in paths:
                self.add_path(p)
        else:
            default_runs = Path.cwd() / "runs"
            if default_runs.is_dir():
                self._run_dirs.append(default_runs.resolve())

    def add_path(self, path: Path | str) -> None:
        """Add either a `.nnviz` file or a directory to scan for `.nnviz` files."""
        p = Path(path).resolve()
        if p.is_file():
            if p not in self._explicit_files:
                self._explicit_files.append(p)
        elif p.is_dir():
            if p not in self._run_dirs:
                self._run_dirs.append(p)

    def register_model_builder(self, key: str, builder: Callable[[], Any]) -> None:
        """Register a zero-arg callable returning an uninitialized model for probing."""
        self.model_registry[key] = builder

    def _collect_run_files(self) -> list[tuple[str, Path]]:
        """Collect all unique `.nnviz` files paired with stable URL-safe IDs."""
        seen_paths: set[Path] = set()
        raw_files: list[Path] = []

        for f in self._explicit_files:
            if f.is_file() and f not in seen_paths:
                seen_paths.add(f)
                raw_files.append(f)

        for d in self._run_dirs:
            if not d.is_dir():
                continue
            for f in sorted(d.glob("*.nnviz")):
                rf = f.resolve()
                if rf.is_file() and rf not in seen_paths:
                    seen_paths.add(rf)
                    raw_files.append(rf)

        used_ids: dict[str, int] = {}
        result: list[tuple[str, Path]] = []
        for f in raw_files:
            base_id = _slugify_run_id(f.stem)
            if base_id in used_ids:
                used_ids[base_id] += 1
                run_id = f"{base_id}-{used_ids[base_id]}"
            else:
                used_ids[base_id] = 1
                run_id = base_id
            result.append((run_id, f))
        return result

    def resolve_run_path(self, run_id: str) -> Optional[Path]:
        for rid, path in self._collect_run_files():
            if rid == run_id:
                return path
        return None

    def get_reader(self, run_id: str) -> Optional[Any]:
        path = self.resolve_run_path(run_id)
        if path is None or not path.is_file():
            return None

        stat = path.stat()
        cached = self._reader_cache.get(run_id)
        if cached is not None:
            cached_mtime, cached_size, reader = cached
            if cached_mtime == stat.st_mtime and cached_size == stat.st_size:
                return reader
            try:
                reader.close()
            except Exception:
                pass

        from nnviz.storage.reader import RunReader

        reader = RunReader(path)
        self._reader_cache[run_id] = (stat.st_mtime, stat.st_size, reader)
        return reader

    def close_readers(self) -> None:
        for _, _, reader in self._reader_cache.values():
            try:
                reader.close()
            except Exception:
                pass
        self._reader_cache.clear()

    def list_runs(self) -> list[dict[str, Any]]:
        runs: list[dict[str, Any]] = []
        for run_id, path in self._collect_run_files():
            stat = path.stat()
            entry: dict[str, Any] = {
                "id": run_id,
                "name": path.stem,
                "path": str(path),
                "size_bytes": stat.st_size,
                "step_count": 0,
                "model_name": path.stem,
                "created_at": "",
            }
            try:
                reader = self.get_reader(run_id)
                if reader is not None:
                    meta = reader.meta or {}
                    entry["name"] = meta.get("run_name") or path.stem
                    entry["model_name"] = meta.get("model_name") or path.stem
                    entry["created_at"] = meta.get("created_at") or ""
                    index = getattr(reader, "index", None)
                    entry["step_count"] = len(index) if index is not None else 0
            except Exception:
                # Don't fail the listing if a single file is corrupt or being initialized.
                pass
            runs.append(entry)
        return runs

    def get_run_meta(self, run_id: str) -> Optional[dict[str, Any]]:
        reader = self.get_reader(run_id)
        if reader is None:
            return None
        meta = dict(reader.meta or {})
        meta["id"] = run_id
        try:
            meta["timeline"] = reader.timeline()
        except Exception:
            meta["timeline"] = []
        return meta

    def get_step_bytes(self, run_id: str, step: int) -> Optional[bytes]:
        reader = self.get_reader(run_id)
        if reader is None:
            return None
        try:
            return reader.read_step_bytes(step)
        except (KeyError, IndexError, ValueError):
            return None

    def _find_builtin_builder(self, run_id: str, meta: dict[str, Any]) -> Optional[Callable[[], Any]]:
        """Lazily resolve built-in example model builders so bundled demo runs probe out-of-the-box."""
        key_text = f"{run_id} {meta.get('run_name', '')} {meta.get('model_name', '')}".lower()
        repo_root = Path(__file__).resolve().parent.parent.parent
        hw12_dir = repo_root / "examples" / "hw12_mnist"

        def _ensure_sys_path(p: Path) -> None:
            import sys
            s = str(p)
            if p.is_dir() and s not in sys.path:
                sys.path.insert(0, s)

        if "hw12_mlp" in key_text or ("mlp" in key_text and "sequential" in key_text):
            if (hw12_dir / "hw12.py").is_file():
                def _build_mlp():
                    _ensure_sys_path(hw12_dir)
                    from hw12 import build_mlp  # type: ignore
                    return build_mlp()
                return _build_mlp

        if "hw12_cnn" in key_text or ("cnn" in key_text and "sequential" in key_text):
            if (hw12_dir / "hw12.py").is_file():
                def _build_cnn():
                    _ensure_sys_path(hw12_dir)
                    from hw12 import build_cnn  # type: ignore
                    return build_cnn()
                return _build_cnn

        if "resnet_mini" in key_text or "resnetmini" in key_text:
            ex_dir = repo_root / "examples" / "resnet_mini"
            if (ex_dir / "train_resnet_mini.py").is_file():
                def _build_resnet():
                    _ensure_sys_path(repo_root)
                    _ensure_sys_path(hw12_dir)
                    _ensure_sys_path(ex_dir)
                    from train_resnet_mini import ResNetMini  # type: ignore
                    return ResNetMini()
                return _build_resnet

        if "multi_branch" in key_text or "multibranchnet" in key_text:
            ex_dir = repo_root / "examples" / "multi_branch"
            if (ex_dir / "train_multi_branch.py").is_file():
                def _build_mb():
                    _ensure_sys_path(repo_root)
                    _ensure_sys_path(hw12_dir)
                    _ensure_sys_path(ex_dir)
                    from train_multi_branch import MultiBranchNet  # type: ignore
                    return MultiBranchNet()
                return _build_mb

        return None

    def _find_model_builder(self, run_id: str, meta: dict[str, Any]) -> Optional[Callable[[], Any]]:
        candidates = [
            run_id,
            str(meta.get("run_name", "")),
            str(meta.get("model_name", "")),
        ]
        for key in candidates:
            if key and key in self.model_registry:
                return self.model_registry[key]
        return self._find_builtin_builder(run_id, meta)

    def run_probe(self, run_id: str, step: int, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        reader = self.get_reader(run_id)
        if reader is None:
            return 404, {"error": "not_found", "message": f"Run '{run_id}' not found"}

        meta = reader.meta or {}
        builder = self._find_model_builder(run_id, meta)
        if builder is None:
            return 501, {
                "error": "probe_unavailable",
                "message": (
                    f"No model builder registered for run '{run_id}' "
                    f"(model='{meta.get('model_name', '')}'). "
                    "Register a model builder to enable live probing."
                ),
            }

        try:
            img_2d = _decode_image_to_28x28(body)
        except ValueError as exc:
            return 400, {"error": "bad_request", "message": str(exc)}

        if bool(body.get("normalize", False)):
            img_2d = normalize_mnist_28x28(img_2d)

        detail = str(body.get("detail", "medium")).lower()
        if detail not in ("low", "medium", "high", "full"):
            detail = "medium"

        target_class = body.get("target_class", None)
        if target_class is not None:
            try:
                target_class = int(target_class)
            except (TypeError, ValueError):
                return 400, {"error": "bad_request", "message": "target_class must be an integer or null"}

        import torch
        from nnviz.storage.probe import probe_step

        input_tensor = torch.from_numpy(img_2d).unsqueeze(0).unsqueeze(0)  # (1, 1, 28, 28)

        try:
            res = probe_step(
                reader,
                builder,
                step,
                input_tensor,
                target_class=target_class,
                detail=detail,
            )
        except KeyError:
            return 404, {"error": "not_found", "message": f"Step {step} not found in run '{run_id}'"}
        except Exception as exc:
            return 500, {"error": "probe_failed", "message": str(exc)}

        payload = _normalize_probe_result(res)
        payload["normalized_input"] = np.round(img_2d, 4).tolist()
        return 200, payload

    def run_example_curve(self, run_id: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """Compute loss/prediction/confidence across all recorded steps for one pinned example."""
        reader = self.get_reader(run_id)
        if reader is None:
            return 404, {"error": "not_found", "message": f"Run '{run_id}' not found"}

        meta = reader.meta or {}
        builder = self._find_model_builder(run_id, meta)
        if builder is None:
            return 501, {
                "error": "probe_unavailable",
                "message": (
                    f"No model builder registered for run '{run_id}' "
                    f"(model='{meta.get('model_name', '')}')."
                ),
            }

        try:
            img_2d = _decode_image_to_28x28(body)
        except ValueError as exc:
            return 400, {"error": "bad_request", "message": str(exc)}

        if bool(body.get("normalize", False)):
            img_2d = normalize_mnist_28x28(img_2d)

        label = body.get("label", None)
        if label is not None:
            try:
                label = int(label)
            except (TypeError, ValueError):
                return 400, {"error": "bad_request", "message": "label must be an integer or null"}

        import torch
        from nnviz.storage.probe import compute_example_loss_curve

        input_tensor = torch.from_numpy(img_2d).unsqueeze(0).unsqueeze(0)  # (1, 1, 28, 28)

        try:
            points = compute_example_loss_curve(reader, builder, input_tensor, label=label)
        except Exception as exc:
            return 500, {"error": "curve_failed", "message": str(exc)}

        return 200, {
            "points": _to_jsonable(points),
            "label": label,
            "normalized_input": np.round(img_2d, 4).tolist(),
        }

    def _load_examples_dataset(self) -> Optional[tuple[np.ndarray, np.ndarray, str]]:
        """Lazily load & cache 28x28 grayscale example images (MNIST val/test split)."""
        if self._examples_cache is not None:
            return self._examples_cache

        repo_root = Path(__file__).resolve().parent.parent.parent
        candidates = [
            repo_root / "examples" / "hw12_mnist" / "data" / "mnist_hw12.npz",
            Path.cwd() / "examples" / "hw12_mnist" / "data" / "mnist_hw12.npz",
            Path.cwd() / "data" / "mnist_hw12.npz",
        ]
        for npz_path in candidates:
            if not npz_path.is_file():
                continue
            try:
                data = np.load(npz_path)
                if "X_test" in data and "y_test" in data:
                    images = np.asarray(data["X_test"], dtype=np.float32)
                    labels = np.asarray(data["y_test"], dtype=np.int64)
                    split = "test"
                elif "X_val" in data and "y_val" in data:
                    images = np.asarray(data["X_val"], dtype=np.float32)
                    labels = np.asarray(data["y_val"], dtype=np.int64)
                    split = "val"
                else:
                    continue
                if images.max() > 1.5:
                    images = images / 255.0
                images = np.clip(images, 0.0, 1.0)
                if images.ndim == 4:
                    images = images[:, 0]
                self._examples_cache = (images, labels, split)
                return self._examples_cache
            except Exception:
                continue
        return None

    def get_examples(
        self,
        *,
        digit: Optional[int] = None,
        count: int = 20,
        offset: int = 0,
        random_pick: bool = False,
    ) -> dict[str, Any]:
        """Return real 28x28 example digits for the Input -> Output bookends."""
        import random

        ds = self._load_examples_dataset()
        if ds is None:
            return {"available": False, "total": 0, "split": "none", "examples": []}

        images, labels, split = ds
        if digit is not None and 0 <= digit <= 9:
            idxs = np.flatnonzero(labels == digit)
        else:
            idxs = np.arange(len(labels))

        total = int(len(idxs))
        if total == 0:
            return {"available": True, "total": 0, "split": split, "examples": []}

        if random_pick:
            chosen = [int(idxs[random.randrange(total)])]
        else:
            start = max(0, offset % total)
            limit = max(1, min(60, int(count)))
            chosen = [int(idxs[(start + k) % total]) for k in range(min(limit, total))]

        examples = []
        for idx in chosen:
            examples.append({
                "id": f"{split}-{idx}",
                "index": idx,
                "label": int(labels[idx]),
                "split": split,
                "pixels": np.round(images[idx], 4).tolist(),
            })
        return {"available": True, "total": total, "split": split, "examples": examples}

    def resolve_static_path(self, raw_url_path: str) -> tuple[int, Optional[Path]]:
        """Safely map a URL path to a file inside ``self.web_dir``.

        Returns ``(status_code, path_or_none)``. Status is 200 on success,
        403 on path traversal attempts, or 404 if the file does not exist.
        """
        # Reject null bytes and raw traversal sequences before and after decoding.
        decoded = urllib.parse.unquote(raw_url_path)
        for candidate in (raw_url_path, decoded):
            if "\x00" in candidate:
                return 403, None
            parts = candidate.replace("\\", "/").split("/")
            if ".." in parts:
                return 403, None

        rel = decoded.lstrip("/")
        if not rel:
            rel = "index.html"

        try:
            target = (self.web_dir / rel).resolve()
            target.relative_to(self.web_dir)
        except (ValueError, OSError):
            return 403, None

        if target.is_dir():
            index_file = target / "index.html"
            if index_file.is_file():
                return 200, index_file
            return 404, None

        if not target.is_file():
            return 404, None

        return 200, target


def _to_jsonable(val: Any) -> Any:
    if isinstance(val, np.ndarray):
        return val.tolist()
    if isinstance(val, (np.floating,)):
        return float(val)
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, dict):
        return {str(k): _to_jsonable(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_to_jsonable(v) for v in val]
    return val


def _normalize_probe_result(res: dict[str, Any]) -> dict[str, Any]:
    probs_raw = res.get("probs", [])
    probs = [float(p) for p in (_to_jsonable(probs_raw) or [])]
    if probs and "prediction" not in res:
        prediction = int(np.argmax(probs))
        confidence = float(probs[prediction])
    else:
        prediction = int(res.get("prediction", 0))
        confidence = float(res.get("confidence", probs[prediction] if probs and prediction < len(probs) else 0.0))

    grad_cam = res.get("grad_cam")
    if grad_cam is None:
        grad_cam = res.get("heatmap")

    feature_maps = res.get("feature_maps", {})
    out: dict[str, Any] = {
        "probs": probs,
        "prediction": prediction,
        "confidence": confidence,
        "grad_cam": _to_jsonable(grad_cam),
        "feature_maps": _to_jsonable(feature_maps),
        "layers": _to_jsonable(res.get("layers", [])),
    }
    for key in ("step", "epoch", "saliency_method", "saliency_layer", "target_class", "logits", "global_max_abs"):
        if key in res:
            out[key] = _to_jsonable(res[key])
    return out


def json_bytes(data: Any) -> bytes:
    return json.dumps(data, separators=(",", ":")).encode("utf-8")
