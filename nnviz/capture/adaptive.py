"""Adaptive tensor summarization, sampling, and histogram encoding."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from nnviz.config import CaptureConfig


def should_capture_exact(
    tensor_numel: int,
    total_params: int,
    config: CaptureConfig,
) -> bool:
    """Decide whether to store exact float16 values for a tensor."""
    if config.mode == "full":
        return True
    if config.mode == "stats":
        return False
    # adaptive mode
    return total_params <= config.max_param_exact or tensor_numel <= min(config.max_sample_elements, config.max_param_exact)


def compute_stats(arr: np.ndarray) -> dict[str, float]:
    """Compute compact summary statistics for a numeric numpy array."""
    flat = np.asarray(arr, dtype=np.float32).ravel()
    if flat.size == 0:
        return {
            "min": 0.0,
            "max": 0.0,
            "mean": 0.0,
            "std": 0.0,
            "l2": 0.0,
            "zero_frac": 0.0,
            "numel": 0,
        }
    finite_mask = np.isfinite(flat)
    if not np.all(finite_mask):
        finite = flat[finite_mask]
        if finite.size == 0:
            return {
                "min": 0.0,
                "max": 0.0,
                "mean": 0.0,
                "std": 0.0,
                "l2": 0.0,
                "zero_frac": 0.0,
                "numel": int(flat.size),
                "nan_count": int(np.isnan(flat).sum()),
                "inf_count": int(np.isinf(flat).sum()),
            }
        working = finite
    else:
        working = flat

    t_min = float(working.min())
    t_max = float(working.max())
    t_mean = float(working.mean())
    t_std = float(working.std())
    t_l2 = float(np.linalg.norm(working))
    zero_frac = float(np.mean(np.abs(working) <= 1e-8))

    return {
        "min": t_min,
        "max": t_max,
        "mean": t_mean,
        "std": t_std,
        "l2": t_l2,
        "zero_frac": zero_frac,
        "numel": int(flat.size),
    }


def compute_histogram(
    arr: np.ndarray,
    bins: int = 64,
    value_range: Optional[tuple[float, float]] = None,
) -> tuple[np.ndarray, float, float]:
    """Compute a ``u32`` histogram with ``bins`` bins.

    Returns ``(counts_u32, hist_min, hist_max)``.
    """
    flat = np.asarray(arr, dtype=np.float32).ravel()
    if flat.size == 0:
        return np.zeros(bins, dtype=np.uint32), 0.0, 0.0
    if not np.all(np.isfinite(flat)):
        flat = flat[np.isfinite(flat)]
        if flat.size == 0:
            return np.zeros(bins, dtype=np.uint32), 0.0, 0.0

    if value_range is not None:
        lo, hi = float(value_range[0]), float(value_range[1])
    else:
        lo, hi = float(flat.min()), float(flat.max())

    if hi - lo < 1e-12:
        counts = np.zeros(bins, dtype=np.uint32)
        counts[bins // 2] = np.uint32(flat.size)
        return counts, lo, hi

    counts, _edges = np.histogram(flat, bins=bins, range=(lo, hi))
    return counts.astype(np.uint32, copy=False), lo, hi


def strided_sample(arr: np.ndarray, max_elements: int) -> np.ndarray:
    """Return a deterministic evenly-strided 1D float16 sample of ``arr``."""
    flat = np.asarray(arr, dtype=np.float16).ravel()
    if flat.size <= max_elements:
        return np.ascontiguousarray(flat, dtype=np.float16)
    indices = np.linspace(0, flat.size - 1, num=max_elements, dtype=np.int64)
    return np.ascontiguousarray(flat[indices], dtype=np.float16)


def encode_tensor_record(
    arr: np.ndarray,
    total_params: int,
    config: CaptureConfig,
) -> tuple[dict[str, Any], Optional[np.ndarray], np.ndarray]:
    """Build stats, optional float16 payload array, and u32 histogram for a tensor.

    Returns ``(stats_dict, blob_f16_or_none, hist_u32)``.
    """
    stats = compute_stats(arr)
    hist_u32, hist_min, hist_max = compute_histogram(
        arr,
        bins=config.histogram_bins,
        value_range=(stats["min"], stats["max"]),
    )
    stats["hist_min"] = hist_min
    stats["hist_max"] = hist_max

    exact = should_capture_exact(arr.size, total_params, config)
    if config.mode == "stats":
        stats["exact"] = False
        return stats, None, hist_u32

    if exact:
        stats["exact"] = True
        return stats, np.ascontiguousarray(arr, dtype=np.float16), hist_u32

    stats["exact"] = False
    stats["sampled"] = True
    return stats, strided_sample(arr, config.max_sample_elements), hist_u32
