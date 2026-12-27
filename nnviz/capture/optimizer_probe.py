"""Optimizer state probe (learning rate, Adam m/v norms, update-to-weight ratio)."""

from __future__ import annotations

import math
from typing import Any, Optional

import torch
import torch.nn as nn


def probe_optimizer(
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    explicit_lr: Optional[float] = None,
) -> tuple[Optional[float], dict[str, dict[str, float]]]:
    """Extract current learning rate and per-module optimizer telemetry.

    Returns ``(lr, {module_name: {m_norm, v_norm, update_ratio, param_norm, grad_norm}})``.
    """
    lr: Optional[float] = explicit_lr
    per_module: dict[str, dict[str, float]] = {}

    if optimizer is None:
        return lr, per_module

    if lr is None and optimizer.param_groups:
        lr = float(optimizer.param_groups[0].get("lr", 0.0))

    # Build param -> (module_name, param_lr, eps) lookup
    param_lr: dict[int, float] = {}
    param_eps: dict[int, float] = {}
    param_wd: dict[int, float] = {}
    for group in optimizer.param_groups:
        g_lr = float(group.get("lr", lr or 0.0))
        g_eps = float(group.get("eps", 1e-8))
        g_wd = float(group.get("weight_decay", 0.0))
        for p in group.get("params", []):
            pid = id(p)
            param_lr[pid] = g_lr
            param_eps[pid] = g_eps
            param_wd[pid] = g_wd

    state = optimizer.state

    for mod_name, module in model.named_modules():
        if not mod_name or any(True for _ in module.children()):
            continue

        w_sq = 0.0
        g_sq = 0.0
        m_sq = 0.0
        v_sq = 0.0
        upd_sq = 0.0
        has_m = False
        has_v = False
        has_grad = False
        found_param = False

        for p in module.parameters(recurse=False):
            found_param = True
            with torch.no_grad():
                p_norm = float(p.detach().float().norm().item())
                w_sq += p_norm * p_norm

                if p.grad is not None:
                    has_grad = True
                    gn = float(p.grad.detach().float().norm().item())
                    g_sq += gn * gn

                p_state = state.get(p)
                if p_state:
                    exp_avg = p_state.get("exp_avg")
                    exp_avg_sq = p_state.get("exp_avg_sq")
                    momentum_buf = p_state.get("momentum_buffer")
                    p_lr = param_lr.get(id(p), lr or 0.0)
                    eps = param_eps.get(id(p), 1e-8)

                    if isinstance(exp_avg, torch.Tensor):
                        has_m = True
                        mn = float(exp_avg.detach().float().norm().item())
                        m_sq += mn * mn
                    elif isinstance(momentum_buf, torch.Tensor):
                        has_m = True
                        mn = float(momentum_buf.detach().float().norm().item())
                        m_sq += mn * mn

                    if isinstance(exp_avg_sq, torch.Tensor):
                        has_v = True
                        vn = float(exp_avg_sq.detach().float().norm().item())
                        v_sq += vn * vn

                    if isinstance(exp_avg, torch.Tensor) and isinstance(exp_avg_sq, torch.Tensor):
                        denom = exp_avg_sq.detach().float().sqrt().add_(eps)
                        step_upd = exp_avg.detach().float().div(denom).mul_(p_lr)
                        un = float(step_upd.norm().item())
                        upd_sq += un * un
                    elif isinstance(momentum_buf, torch.Tensor):
                        un = float(momentum_buf.detach().float().norm().item()) * p_lr
                        upd_sq += un * un
                    elif p.grad is not None:
                        un = float(p.grad.detach().float().norm().item()) * p_lr
                        upd_sq += un * un
                elif p.grad is not None:
                    p_lr = param_lr.get(id(p), lr or 0.0)
                    un = float(p.grad.detach().float().norm().item()) * p_lr
                    upd_sq += un * un

        if not found_param:
            continue

        w_norm = math.sqrt(w_sq)
        g_norm = math.sqrt(g_sq) if has_grad else 0.0
        upd_norm = math.sqrt(upd_sq)
        update_ratio = (upd_norm / w_norm) if w_norm > 1e-12 else 0.0

        info: dict[str, Any] = {
            "lr": float(lr) if lr is not None else 0.0,
            "param_norm": w_norm,
            "grad_norm": g_norm,
            "update_ratio": update_ratio,
        }
        if has_m:
            info["m_norm"] = math.sqrt(m_sq)
        if has_v:
            info["v_norm"] = math.sqrt(v_sq)
        per_module[mod_name] = info

    return lr, per_module
