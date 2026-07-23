from __future__ import annotations

import time
from typing import Any

import numpy as np


def continuity_residual(
    incidence: np.ndarray,
    volume: np.ndarray,
    flow: np.ndarray,
    source: np.ndarray,
    current_volume: np.ndarray,
    delta_t: np.ndarray,
) -> np.ndarray:
    incidence = np.asarray(incidence, dtype=np.float64)
    volume = np.asarray(volume, dtype=np.float64)
    flow = np.asarray(flow, dtype=np.float64)
    source = np.asarray(source, dtype=np.float64)
    current_volume = np.asarray(current_volume, dtype=np.float64)
    delta_t = np.asarray(delta_t, dtype=np.float64).reshape(-1)
    internal = np.einsum("ne,be->bn", incidence, flow)
    return volume - current_volume - delta_t[:, None] * (internal + source)


def _validate_inputs(
    arrays: dict[str, np.ndarray], incidence: np.ndarray
) -> tuple[int, int, int]:
    required = {
        "pred_depth",
        "pred_volume",
        "pred_flow",
        "pred_source",
        "current_volume",
        "delta_t",
    }
    missing = sorted(required.difference(arrays))
    if missing:
        raise KeyError(f"Missing prediction arrays: {missing}")
    incidence = np.asarray(incidence)
    if incidence.ndim != 2:
        raise ValueError("incidence must be a two-dimensional matrix")
    n_samples, n_nodes = np.asarray(arrays["pred_volume"]).shape
    n_edges = np.asarray(arrays["pred_flow"]).shape[1]
    if incidence.shape != (n_nodes, n_edges):
        raise ValueError(
            f"incidence shape {incidence.shape} does not match "
            f"volume/flow dimensions {(n_nodes, n_edges)}"
        )
    delta_t = np.asarray(arrays["delta_t"], dtype=np.float64).reshape(-1)
    if len(delta_t) != n_samples or np.any(~np.isfinite(delta_t)) or np.any(delta_t <= 0):
        raise ValueError("delta_t must be finite, positive, and match sample count")
    for key in required.difference({"delta_t"}):
        values = np.asarray(arrays[key])
        if np.any(~np.isfinite(values)):
            raise ValueError(f"{key} contains non-finite values")
    return n_samples, n_nodes, n_edges


def bound_preserving_exact_repair(
    arrays: dict[str, np.ndarray],
    *,
    incidence: np.ndarray,
    flow_std: float,
    source_std: float,
    depth_floor: float = 0.0,
    volume_floor: float = 0.0,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Repair negative depth/storage while retaining exact continuity.

    The already predicted depth and volume are lower-bounded. For the storage
    correction, link flow and external source are changed by the weighted
    minimum-norm solution of

        B dq + ds = (V_bound - V_current) / dt - (B q + s).

    The weights are the training-scale variances of flow and source. This is a
    deterministic post-processing repair; it does not retrain the forecasting
    model and it does not claim full hydraulic feasibility beyond nonnegative
    depth/storage and exact network continuity.
    """
    _validate_inputs(arrays, incidence)
    incidence64 = np.asarray(incidence, dtype=np.float64)
    flow_scale = float(flow_std)
    source_scale = float(source_std)
    if not np.isfinite(flow_scale) or flow_scale <= 0:
        raise ValueError("flow_std must be finite and positive")
    if not np.isfinite(source_scale) or source_scale <= 0:
        raise ValueError("source_std must be finite and positive")

    result = {key: np.array(value, copy=True) for key, value in arrays.items()}
    depth_raw = np.asarray(arrays["pred_depth"], dtype=np.float64)
    volume_raw = np.asarray(arrays["pred_volume"], dtype=np.float64)
    flow_raw = np.asarray(arrays["pred_flow"], dtype=np.float64)
    source_raw = np.asarray(arrays["pred_source"], dtype=np.float64)
    current_volume = np.asarray(arrays["current_volume"], dtype=np.float64)
    delta_t = np.asarray(arrays["delta_t"], dtype=np.float64).reshape(-1)

    started = time.perf_counter()
    depth_bound = np.maximum(depth_raw, float(depth_floor))
    volume_bound = np.maximum(volume_raw, float(volume_floor))

    internal_raw = np.einsum("ne,be->bn", incidence64, flow_raw)
    required_rate_correction = (
        (volume_bound - current_volume) / delta_t[:, None]
        - (internal_raw + source_raw)
    )

    flow_variance = flow_scale**2
    source_variance = source_scale**2
    gram = (
        flow_variance * (incidence64 @ incidence64.T)
        + source_variance * np.eye(incidence64.shape[0], dtype=np.float64)
    )
    dual = np.linalg.solve(gram, required_rate_correction.T).T
    flow_correction = flow_variance * (dual @ incidence64)
    source_correction = source_variance * dual
    flow_bound = flow_raw + flow_correction
    source_bound = source_raw + source_correction
    elapsed = time.perf_counter() - started

    result["pred_depth"] = depth_bound.astype(np.float32)
    result["pred_volume"] = volume_bound.astype(np.float32)
    result["pred_flow"] = flow_bound.astype(np.float32)
    result["pred_source"] = source_bound.astype(np.float32)
    residual = continuity_residual(
        incidence64,
        result["pred_volume"],
        result["pred_flow"],
        result["pred_source"],
        result["current_volume"],
        result["delta_t"],
    )
    result["mass_residual"] = residual.astype(np.float32)

    diagnostics = {
        "elapsed_seconds": float(elapsed),
        "n_windows": int(volume_raw.shape[0]),
        "negative_depth_count_before": int(np.sum(depth_raw < depth_floor)),
        "negative_depth_fraction_before": float(np.mean(depth_raw < depth_floor)),
        "negative_volume_count_before": int(np.sum(volume_raw < volume_floor)),
        "negative_volume_fraction_before": float(np.mean(volume_raw < volume_floor)),
        "minimum_depth_before": float(np.min(depth_raw)),
        "minimum_volume_before": float(np.min(volume_raw)),
        "minimum_depth_after": float(np.min(result["pred_depth"])),
        "minimum_volume_after": float(np.min(result["pred_volume"])),
        "depth_correction_rmse": float(np.sqrt(np.mean((depth_bound - depth_raw) ** 2))),
        "volume_correction_rmse": float(np.sqrt(np.mean((volume_bound - volume_raw) ** 2))),
        "flow_correction_rmse": float(np.sqrt(np.mean(flow_correction**2))),
        "source_correction_rmse": float(np.sqrt(np.mean(source_correction**2))),
        "flow_correction_max_abs": float(np.max(np.abs(flow_correction))),
        "source_correction_max_abs": float(np.max(np.abs(source_correction))),
        "mass_residual_mean_abs_after": float(np.mean(np.abs(residual))),
        "mass_residual_max_abs_after": float(np.max(np.abs(residual))),
    }
    return result, diagnostics


def state_diagnostics(arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    depth = np.asarray(arrays["pred_depth"], dtype=np.float64)
    volume = np.asarray(arrays["pred_volume"], dtype=np.float64)
    return {
        "negative_depth_count": int(np.sum(depth < 0.0)),
        "negative_depth_fraction": float(np.mean(depth < 0.0)),
        "negative_volume_count": int(np.sum(volume < 0.0)),
        "negative_volume_fraction": float(np.mean(volume < 0.0)),
        "minimum_depth": float(np.min(depth)),
        "minimum_volume": float(np.min(volume)),
    }
