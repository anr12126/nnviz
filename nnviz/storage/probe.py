"""Interactive weight restoration & Grad-CAM / saliency probing."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .reader import RunReader

CHECKPOINT_NODE_ID = "__checkpoint__"


def _resolve_model(model_builder_or_model: Union[nn.Module, Callable[[], nn.Module]]) -> nn.Module:
    if isinstance(model_builder_or_model, nn.Module):
        return model_builder_or_model
    if callable(model_builder_or_model):
        model = model_builder_or_model()
        if not isinstance(model, nn.Module):
            raise TypeError(f"model_builder must return an nn.Module, got {type(model).__name__}")
        return model
    raise TypeError("model_builder_or_model must be an nn.Module or zero-arg callable")


def restore_model_weights(
    reader: RunReader,
    model: nn.Module,
    step_index: int,
) -> dict[str, Any]:
    """Restore ``model`` weights from a recorded step snapshot in ``reader``.

    Supports:
    1. Inline checkpoint blobs stored under ``nodes["__checkpoint__"].blobs``.
    2. External checkpoint ``.pt`` path stored in ``nodes["__checkpoint__"].checkpoint_path``.
    3. Per-node exact weight blobs (``nodes[node_id].blobs["weight"]`` / ``["bias"]``)
       when exact full weights were captured in adaptive/full mode.
    """
    step = reader.read_step(step_index)
    nodes = step.get("nodes", {})

    # 1 & 2. Dedicated checkpoint entry
    ckpt_entry = nodes.get(CHECKPOINT_NODE_ID)
    if ckpt_entry is not None:
        ckpt_path = ckpt_entry.get("checkpoint_path")
        if ckpt_path:
            p = Path(ckpt_path)
            if not p.is_absolute():
                p = reader.path.parent / p
            if p.exists():
                state = torch.load(p, map_location="cpu", weights_only=True)
                model.load_state_dict(state, strict=False)
                return step

        blobs = ckpt_entry.get("blobs") or {}
        if blobs:
            key_map = ckpt_entry.get("key_map") or {}
            state_dict: dict[str, torch.Tensor] = {}
            current_sd = model.state_dict()
            for blob_key, arr in blobs.items():
                param_name = key_map.get(blob_key, blob_key)
                if param_name in current_sd:
                    target_dtype = current_sd[param_name].dtype
                    tensor = torch.from_numpy(np.asarray(arr)).to(dtype=target_dtype)
                    if tensor.shape == current_sd[param_name].shape:
                        state_dict[param_name] = tensor
            if state_dict:
                model.load_state_dict(state_dict, strict=False)
                return step

    # 3. Fallback: reconstruct from per-node exact weight/bias blobs
    named_modules = dict(model.named_modules())
    current_sd = model.state_dict()
    reconstructed: dict[str, torch.Tensor] = {}
    for node_id, entry in nodes.items():
        if node_id == CHECKPOINT_NODE_ID:
            continue
        module_name = entry.get("module_name") or node_id
        if module_name not in named_modules:
            continue
        blobs = entry.get("blobs") or {}
        for pname in ("weight", "bias"):
            sd_key = f"{module_name}.{pname}" if module_name else pname
            if sd_key not in current_sd or pname not in blobs:
                continue
            arr = np.asarray(blobs[pname])
            target_shape = tuple(current_sd[sd_key].shape)
            if arr.shape == target_shape:
                reconstructed[sd_key] = torch.from_numpy(arr).to(dtype=current_sd[sd_key].dtype)

    if not reconstructed:
        raise ValueError(
            f"Step {step_index} does not contain restorable weights "
            "(no inline checkpoint, external checkpoint, or matching exact weight blobs)."
        )
    model.load_state_dict(reconstructed, strict=False)
    return step


def _normalize_heatmap(h: np.ndarray) -> np.ndarray:
    h = np.asarray(h, dtype=np.float32)
    h = np.nan_to_num(h, nan=0.0, posinf=0.0, neginf=0.0)
    h_min = float(h.min())
    h_max = float(h.max())
    if h_max - h_min > 1e-8:
        return (h - h_min) / (h_max - h_min)
    return np.zeros_like(h, dtype=np.float32)


def _find_last_conv2d(model: nn.Module) -> Optional[tuple[str, nn.Conv2d]]:
    last: Optional[tuple[str, nn.Conv2d]] = None
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            last = (name, module)
    return last


def _classify_op_kind(module: nn.Module) -> str:
    if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
        return "conv"
    if isinstance(module, (nn.MaxPool1d, nn.MaxPool2d, nn.MaxPool3d,
                           nn.AvgPool1d, nn.AvgPool2d, nn.AvgPool3d,
                           nn.AdaptiveAvgPool1d, nn.AdaptiveAvgPool2d, nn.AdaptiveMaxPool2d)):
        return "pool"
    if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d,
                           nn.LayerNorm, nn.GroupNorm, nn.InstanceNorm2d)):
        return "norm"
    if isinstance(module, (nn.ReLU, nn.ReLU6, nn.LeakyReLU, nn.GELU,
                           nn.Sigmoid, nn.Tanh, nn.SiLU, nn.ELU, nn.PReLU, nn.Softmax, nn.LogSoftmax)):
        return "activation"
    if isinstance(module, (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d, nn.AlphaDropout)):
        return "dropout"
    if isinstance(module, nn.Flatten):
        return "flatten"
    if isinstance(module, nn.Linear):
        return "linear"
    cls_name = type(module).__name__.lower()
    if "standardize" in cls_name or "normalize" in cls_name:
        return "standardize"
    return "other"


def _strip_batch(t: torch.Tensor) -> torch.Tensor:
    return t[0] if t.ndim >= 2 else t


def _tensor_stats(t: torch.Tensor) -> dict[str, float]:
    arr = t.detach().float().cpu().numpy().ravel()
    if arr.size == 0:
        return {"act_min": 0.0, "act_max": 0.0, "act_mean": 0.0, "act_zero_pct": 0.0}
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return {
        "act_min": round(float(arr.min()), 4),
        "act_max": round(float(arr.max()), 4),
        "act_mean": round(float(arr.mean()), 4),
        "act_zero_pct": round(float(np.mean(np.abs(arr) <= 1e-8) * 100.0), 2),
    }


DETAIL_CAPS: dict[str, dict[str, Optional[int]]] = {
    "low": {"in_ch": 2, "out_ch": 6, "vec": 8, "weight": 8, "kernel": 6, "kvol_ch": 3, "bias": 8},
    "medium": {"in_ch": 4, "out_ch": 12, "vec": 16, "weight": 16, "kernel": 12, "kvol_ch": 4, "bias": 16},
    "high": {"in_ch": 8, "out_ch": 32, "vec": 64, "weight": 32, "kernel": 32, "kvol_ch": 8, "bias": 64},
    "full": {"in_ch": None, "out_ch": None, "vec": None, "weight": None, "kernel": None, "kvol_ch": None, "bias": None},
}


def _resolve_detail_caps(detail: str) -> dict[str, Optional[int]]:
    key = str(detail or "medium").strip().lower()
    if key not in DETAIL_CAPS:
        key = "medium"
    return DETAIL_CAPS[key]


def _preview_slice(
    t: torch.Tensor,
    max_channels: Optional[int] = 12,
    max_vec: Optional[int] = 32,
    decimals: int = 3,
) -> Any:
    s = _strip_batch(t).detach().float().cpu().numpy()
    s = np.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0)
    if s.ndim == 3:
        sliced = s if max_channels is None else s[:max_channels]
        return np.round(sliced, decimals).tolist()
    if s.ndim == 2:
        return np.round(s, decimals).tolist()
    flat = s.ravel() if max_vec is None else s.ravel()[:max_vec]
    return np.round(flat, decimals).tolist()


def _max_abs_of_preview(preview: Any) -> float:
    if preview is None:
        return 0.0
    arr = np.asarray(preview, dtype=np.float32)
    if arr.size == 0:
        return 0.0
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return float(np.abs(arr).max())


def _infer_io_counts(module: nn.Module, inp_s: torch.Tensor, out_s: torch.Tensor) -> tuple[int, int]:
    if isinstance(module, nn.Linear):
        return int(module.in_features), int(module.out_features)
    if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
        return int(module.in_channels), int(module.out_channels)
    total_in = int(inp_s.shape[0]) if inp_s.ndim == 3 else int(inp_s.numel())
    total_out = int(out_s.shape[0]) if out_s.ndim == 3 else int(out_s.numel())
    return total_in, total_out


def _prepare_input_tensor(input_tensor: torch.Tensor | np.ndarray, device: torch.device) -> torch.Tensor:
    if isinstance(input_tensor, np.ndarray):
        x = torch.from_numpy(input_tensor.astype(np.float32))
    else:
        x = input_tensor.detach().clone().to(dtype=torch.float32)
    if x.ndim == 2:
        x = x.unsqueeze(0).unsqueeze(0)
    elif x.ndim == 3:
        x = x.unsqueeze(0)
    return x.to(device)


def probe_step(
    reader: RunReader,
    model_builder_or_model: Union[nn.Module, Callable[[], nn.Module]],
    step_index: int,
    input_tensor: torch.Tensor | np.ndarray,
    target_class: Optional[int] = None,
    max_feature_maps: int = 8,
    detail: str = "medium",
) -> dict[str, Any]:
    """Restore model weights at ``step_index`` and run forward + saliency probe.

    Computes Grad-CAM on the last ``nn.Conv2d`` layer if present, otherwise
    falls back to input-gradient saliency, and captures real per-layer forward
    data across every leaf module at the requested ``detail`` tier
    (``"low" | "medium" | "high" | "full"``).

    Returns a JSON-serializable dict with:
    - ``step`` / ``epoch``
    - ``logits`` (list of raw class scores)
    - ``probs`` (list of class probabilities)
    - ``prediction`` (argmax class index)
    - ``confidence`` (probability of predicted class)
    - ``target_class`` (class used for saliency)
    - ``saliency_method`` (``"grad_cam"`` or ``"input_grad"``)
    - ``grad_cam`` (2D list of floats in ``[0, 1]``)
    - ``feature_maps`` (dict of layer_name -> list of 2D float grids)
    - ``global_max_abs`` (max absolute value across previewed activations)
    - ``layers`` (ordered list of real per-layer forward/weight previews, ending with ``softmax``)
    """
    caps = _resolve_detail_caps(detail)
    model = _resolve_model(model_builder_or_model)
    step = restore_model_weights(reader, model, step_index)

    model.eval()
    device = next(model.parameters(), torch.tensor(0.0)).device

    x = _prepare_input_tensor(input_tensor, device)
    x.requires_grad_(True)

    spatial_h, spatial_w = (int(x.shape[-2]), int(x.shape[-1])) if x.ndim == 4 else (1, int(x.shape[-1]))

    # Collect intermediate activations for visualization and real per-layer stage
    captured_features: dict[str, torch.Tensor] = {}
    layer_records: list[dict[str, Any]] = []
    conv_target = _find_last_conv2d(model)
    grad_cam_act: dict[str, torch.Tensor] = {}
    grad_cam_grad: dict[str, torch.Tensor] = {}

    handles = []

    def _make_layer_hook(layer_name: str, module: nn.Module):
        op_kind = _classify_op_kind(module)
        params_count = int(sum(p.numel() for p in module.parameters(recurse=False)))

        def _hook(_mod: nn.Module, inp: Any, out: Any) -> None:
            if not isinstance(out, torch.Tensor):
                return
            inp_t = inp[0] if isinstance(inp, (tuple, list)) and inp and isinstance(inp[0], torch.Tensor) else None
            if inp_t is None:
                return

            if isinstance(module, (nn.Conv2d, nn.MaxPool2d, nn.AvgPool2d)) and out.ndim == 4:
                captured_features[layer_name] = out.detach()

            inp_s = _strip_batch(inp_t)
            out_s = _strip_batch(out)
            total_in, total_out = _infer_io_counts(module, inp_s, out_s)
            stats = _tensor_stats(out_s)

            rec: dict[str, Any] = {
                "id": layer_name or f"layer_{len(layer_records) + 1}",
                "name": layer_name or type(module).__name__,
                "module_type": type(module).__name__,
                "op_kind": op_kind,
                "input_shape": [int(d) for d in inp_s.shape],
                "output_shape": [int(d) for d in out_s.shape],
                "params": params_count,
                "total_in": total_in,
                "total_out": total_out,
                **stats,
                "in_preview": _preview_slice(
                    inp_t, max_channels=caps["in_ch"], max_vec=caps["vec"], decimals=3
                ),
                "out_preview": _preview_slice(
                    out, max_channels=caps["out_ch"], max_vec=caps["vec"], decimals=3
                ),
            }

            if op_kind == "linear" and isinstance(module, nn.Linear):
                w = module.weight.detach().float().cpu().numpy()
                w_cap = caps["weight"]
                if w_cap is None:
                    if total_in * total_out <= 60_000:
                        w_slice = w[:200, :200]
                    else:
                        r_cap = min(total_out, 64)
                        c_cap = min(total_in, 64)
                        w_slice = w[:r_cap, :c_cap]
                else:
                    w_slice = w[:w_cap, :w_cap]
                rec["weight_slice"] = np.round(w_slice, 3).tolist()
                if module.bias is not None:
                    b = module.bias.detach().float().cpu().numpy()
                    b_cap = caps["bias"]
                    rec["bias_slice"] = np.round(b if b_cap is None else b[:b_cap], 3).tolist()
            elif op_kind == "conv" and isinstance(module, nn.Conv2d):
                w = module.weight.detach().float().cpu().numpy()
                k_cap = caps["kernel"]
                k_tiles = w[:, 0] if k_cap is None else w[:k_cap, 0]
                rec["kernel_tiles"] = np.round(k_tiles, 3).tolist()
                rec["in_channels"] = int(module.in_channels)
                rec["out_channels"] = int(module.out_channels)
                rec["kernel_size"] = [int(w.shape[2]), int(w.shape[3])]
                if module.in_channels > 1:
                    kv_cap = caps["kvol_ch"]
                    k_vol = w[0, :] if kv_cap is None else w[0, :kv_cap]
                    rec["kernel_volume"] = np.round(k_vol, 3).tolist()
                    # In full mode, include every output filter's true 3D kernel (never flattened to 2D)
                    if detail == "full" and w.size <= 32 * 32 * 5 * 5:
                        rec["kernel_volumes_all"] = np.round(w, 3).tolist()
                    elif detail in ("medium", "high") and kv_cap is not None:
                        rec["kernel_volumes_all"] = np.round(w[: min(k_cap or w.shape[0], w.shape[0]), :kv_cap], 3).tolist()
                if module.bias is not None:
                    b = module.bias.detach().float().cpu().numpy()
                    b_cap = caps["bias"]
                    rec["bias_slice"] = np.round(b if b_cap is None else b[:b_cap], 3).tolist()

            layer_records.append(rec)

        return _hook

    for name, mod in model.named_modules():
        if not name or any(True for _ in mod.children()):
            continue
        handles.append(mod.register_forward_hook(_make_layer_hook(name, mod)))

    if conv_target is not None:
        conv_name, conv_mod = conv_target

        def _cam_fwd_hook(_mod: nn.Module, _inp: Any, out: torch.Tensor) -> None:
            if isinstance(out, torch.Tensor):
                grad_cam_act["value"] = out
                if out.requires_grad:
                    out.retain_grad()

                    def _save_grad(g: torch.Tensor) -> None:
                        grad_cam_grad["value"] = g.detach()

                    out.register_hook(_save_grad)

        handles.append(conv_mod.register_forward_hook(_cam_fwd_hook))
    else:
        conv_name = ""

    try:
        model.zero_grad(set_to_none=True)
        logits = model(x)
        if logits.ndim == 1:
            logits = logits.unsqueeze(0)

        logits_tensor = logits[0].detach().cpu()
        logits_list = [round(float(v), 4) for v in logits_tensor.tolist()]
        probs_tensor = F.softmax(logits_tensor, dim=-1)
        probs = [float(p) for p in probs_tensor.tolist()]
        probs_rounded = [round(float(p), 4) for p in probs]
        prediction = int(torch.argmax(probs_tensor).item())
        confidence = float(probs_tensor[prediction].item())

        cls = prediction if target_class is None else int(target_class)
        cls = max(0, min(cls, logits.shape[-1] - 1))

        score = logits[0, cls]
        score.backward()

        saliency_method = "input_grad"
        heatmap: Optional[np.ndarray] = None

        if "value" in grad_cam_act and "value" in grad_cam_grad:
            acts = grad_cam_act["value"].detach()  # (1, C, h, w)
            grads = grad_cam_grad["value"].detach()  # (1, C, h, w)
            if acts.ndim == 4 and grads.ndim == 4:
                weights = grads.mean(dim=(2, 3), keepdim=True)
                cam = F.relu((weights * acts).sum(dim=1, keepdim=True))
                if cam.shape[-2:] != (spatial_h, spatial_w):
                    cam = F.interpolate(
                        cam,
                        size=(spatial_h, spatial_w),
                        mode="bilinear",
                        align_corners=False,
                    )
                heatmap = _normalize_heatmap(cam[0, 0].cpu().numpy())
                saliency_method = "grad_cam"

        if heatmap is None:
            if x.grad is not None:
                ig = x.grad.detach().abs()
                if ig.ndim == 4:
                    ig = ig[0].mean(dim=0)  # (H, W)
                elif ig.ndim == 2:
                    ig = ig[0]
                    side = int(round(np.sqrt(ig.numel())))
                    if side * side == ig.numel():
                        ig = ig.reshape(side, side)
                    else:
                        ig = ig.unsqueeze(0)
                heatmap = _normalize_heatmap(ig.cpu().numpy())
            else:
                heatmap = np.zeros((spatial_h, spatial_w), dtype=np.float32)

        # Format feature maps for JSON transport
        feature_maps: dict[str, list[list[list[float]]]] = {}
        for lname, feat in captured_features.items():
            # feat: (1, C, H, W)
            c_count = min(int(feat.shape[1]), max_feature_maps)
            maps = []
            f_cpu = feat[0, :c_count].cpu().numpy()
            for ci in range(c_count):
                maps.append(_normalize_heatmap(f_cpu[ci]).round(4).tolist())
            feature_maps[lname] = maps

        # Mark final Linear layer as "head"
        for rec in reversed(layer_records):
            if rec.get("op_kind") == "linear":
                rec["op_kind"] = "head"
                break

        # Synthetic input entry at index 0
        x_s = _strip_batch(x)
        in_stats = _tensor_stats(x_s)
        input_entry: dict[str, Any] = {
            "id": "input",
            "name": "Input Image",
            "module_type": "Input",
            "op_kind": "input",
            "input_shape": [int(d) for d in x_s.shape],
            "output_shape": [int(d) for d in x_s.shape],
            "params": 0,
            "total_in": int(x_s.numel()),
            "total_out": int(x_s.numel()),
            **in_stats,
            "in_preview": _preview_slice(x, max_channels=caps["in_ch"], max_vec=caps["vec"], decimals=3),
            "out_preview": _preview_slice(x, max_channels=caps["in_ch"], max_vec=caps["vec"], decimals=3),
        }

        # Synthetic final Softmax Probabilities entry
        n_cls = len(probs)
        softmax_entry: dict[str, Any] = {
            "id": "softmax",
            "name": "Softmax Probabilities",
            "module_type": "Softmax",
            "op_kind": "softmax",
            "input_shape": [n_cls],
            "output_shape": [n_cls],
            "params": 0,
            "total_in": n_cls,
            "total_out": n_cls,
            "act_min": round(float(min(probs)) if probs else 0.0, 4),
            "act_max": round(float(max(probs)) if probs else 0.0, 4),
            "act_mean": round(float(sum(probs) / n_cls) if n_cls else 0.0, 4),
            "act_zero_pct": 0.0,
            "in_preview": logits_list,
            "out_preview": probs_rounded,
        }

        layers = [input_entry, *layer_records, softmax_entry]

        global_max_abs = 0.0
        for rec in layers:
            global_max_abs = max(
                global_max_abs,
                _max_abs_of_preview(rec.get("out_preview")),
                _max_abs_of_preview(rec.get("in_preview")),
            )

        return {
            "step": int(step.get("step", step_index)),
            "epoch": int(step.get("epoch", 0)),
            "logits": logits_list,
            "probs": probs,
            "prediction": prediction,
            "confidence": confidence,
            "target_class": cls,
            "saliency_method": saliency_method,
            "saliency_layer": conv_name if saliency_method == "grad_cam" else "input",
            "grad_cam": np.round(heatmap, 4).tolist(),
            "feature_maps": feature_maps,
            "global_max_abs": round(global_max_abs, 4),
            "layers": layers,
        }
    finally:
        for h in handles:
            h.remove()


def compute_example_loss_curve(
    reader: RunReader,
    model_builder_or_model: Union[nn.Module, Callable[[], nn.Module]],
    input_tensor: torch.Tensor | np.ndarray,
    label: Optional[int] = None,
) -> list[dict[str, Any]]:
    """Evaluate a single example across every recorded step in ``reader``.

    Reuses a single model instance with ``torch.no_grad()`` (no Grad-CAM) for
    fast interactive timeline curves.
    """
    model = _resolve_model(model_builder_or_model)
    model.eval()
    device = next(model.parameters(), torch.tensor(0.0)).device
    x = _prepare_input_tensor(input_tensor, device)

    target_t: Optional[torch.Tensor] = None
    label_int: Optional[int] = int(label) if label is not None else None
    if label_int is not None:
        target_t = torch.tensor([label_int], dtype=torch.long, device=device)

    points: list[dict[str, Any]] = []
    timeline = reader.timeline()
    for entry in timeline:
        step_idx = int(entry.get("step", 0))
        epoch_idx = int(entry.get("epoch", 0))
        try:
            restore_model_weights(reader, model, step_idx)
        except Exception:
            continue

        model.eval()
        with torch.no_grad():
            logits = model(x)
            if logits.ndim == 1:
                logits = logits.unsqueeze(0)
            probs = F.softmax(logits, dim=-1)[0]
            pred = int(torch.argmax(probs).item())
            confidence = float(probs[pred].item())

            loss_val: Optional[float] = None
            true_prob: Optional[float] = None
            if target_t is not None and label_int is not None and 0 <= label_int < logits.shape[-1]:
                loss_val = round(float(F.cross_entropy(logits, target_t).item()), 4)
                true_prob = round(float(probs[label_int].item()), 4)

        points.append(
            {
                "step": step_idx,
                "epoch": epoch_idx,
                "loss": loss_val,
                "pred": pred,
                "confidence": round(confidence, 4),
                "true_prob": true_prob,
            }
        )

    return points
