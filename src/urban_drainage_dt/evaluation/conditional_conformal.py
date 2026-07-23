from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np


@dataclass(frozen=True)
class RiskCalibration:
    denominator: np.ndarray
    node_cutpoints: np.ndarray
    risk_quantiles: tuple[float, ...]


def _as_float(values: np.ndarray) -> np.ndarray:
    return np.asarray(values, dtype=np.float64)


def finite_sample_upper_quantile(scores: np.ndarray, probability: float) -> float:
    """Conservative split-conformal order-statistic quantile."""
    values = _as_float(scores).reshape(-1)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan")
    if not 0.0 < probability < 1.0:
        raise ValueError("probability must lie strictly between zero and one")
    ordered = np.sort(values)
    rank = int(np.ceil((ordered.size + 1) * probability))
    rank = min(max(rank, 1), ordered.size)
    return float(ordered[rank - 1])


def build_risk_calibration(
    calibration_arrays: dict[str, np.ndarray],
    full_depth: np.ndarray,
    *,
    risk_quantiles: Iterable[float] = (0.50, 0.80, 0.95),
) -> RiskCalibration:
    pred = _as_float(calibration_arrays["pred_depth"])
    current = _as_float(calibration_arrays["current_depth"])
    full = _as_float(full_depth).reshape(-1)
    if pred.ndim != 2 or current.shape != pred.shape or full.size != pred.shape[1]:
        raise ValueError("Calibration depth arrays and full_depth are incompatible")

    fallback = np.nanquantile(np.maximum(pred, current), 0.95, axis=0)
    denominator = np.where(np.isfinite(full) & (full > 1e-8), full, fallback)
    denominator = np.maximum(denominator, 1e-6)
    risk = forecast_risk_score(calibration_arrays, denominator)
    quantiles = tuple(float(value) for value in risk_quantiles)
    if any(not 0.0 < value < 1.0 for value in quantiles):
        raise ValueError("Risk quantiles must lie strictly between zero and one")
    node_cutpoints = np.quantile(risk, quantiles, axis=0, method="higher").T
    return RiskCalibration(
        denominator=denominator,
        node_cutpoints=node_cutpoints,
        risk_quantiles=quantiles,
    )


def forecast_risk_score(
    arrays: dict[str, np.ndarray], denominator: np.ndarray
) -> np.ndarray:
    pred = _as_float(arrays["pred_depth"])
    current = _as_float(arrays["current_depth"])
    denom = _as_float(denominator).reshape(1, -1)
    positive_rise = np.maximum(pred - current, 0.0) / denom
    # All terms are available at forecast issuance. The rise term gives
    # additional weight to fast predicted transitions toward surcharge.
    return np.maximum(pred / denom, current / denom) + 0.25 * positive_rise


def assign_risk_bins(risk: np.ndarray, node_cutpoints: np.ndarray) -> np.ndarray:
    risk = _as_float(risk)
    cuts = _as_float(node_cutpoints)
    if risk.ndim != 2 or cuts.ndim != 2 or cuts.shape[0] != risk.shape[1]:
        raise ValueError("Risk scores and node cutpoints are incompatible")
    bins = np.zeros_like(risk, dtype=np.int16)
    for node in range(risk.shape[1]):
        bins[:, node] = np.searchsorted(cuts[node], risk[:, node], side="right")
    return bins


def _symmetric_offsets(scores: np.ndarray, nominal: float) -> tuple[float, float]:
    q = finite_sample_upper_quantile(np.abs(scores), nominal)
    return -q, q


def _asymmetric_offsets(residual: np.ndarray, nominal: float) -> tuple[float, float]:
    tail_probability = 1.0 - (1.0 - nominal) / 2.0
    upper = finite_sample_upper_quantile(residual, tail_probability)
    lower = -finite_sample_upper_quantile(-residual, tail_probability)
    return lower, upper


def construct_intervals(
    *,
    calibration_arrays: dict[str, np.ndarray],
    test_arrays: dict[str, np.ndarray],
    full_depth: np.ndarray,
    nominal: float,
    method: str,
    min_group_size: int = 100,
    risk_quantiles: Iterable[float] = (0.50, 0.80, 0.95),
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], RiskCalibration]:
    """Construct deployable split-conformal depth intervals.

    Methods:
      marginal_symmetric: one pooled absolute-residual quantile.
      nodewise_symmetric: one absolute-residual quantile per node.
      nodewise_risk_asymmetric: node/risk-bin signed residual quantiles with
        nodewise then pooled fallback. Risk groups use only current/predicted
        depth and are therefore available at forecast issuance.
    """
    allowed = {
        "marginal_symmetric",
        "nodewise_symmetric",
        "nodewise_risk_asymmetric",
    }
    if method not in allowed:
        raise ValueError(f"Unknown conformal method: {method}")
    if not 0.0 < nominal < 1.0:
        raise ValueError("nominal must lie strictly between zero and one")

    cal_pred = _as_float(calibration_arrays["pred_depth"])
    cal_true = _as_float(calibration_arrays["true_depth"])
    test_pred = _as_float(test_arrays["pred_depth"])
    if cal_pred.shape != cal_true.shape or test_pred.shape[1] != cal_pred.shape[1]:
        raise ValueError("Calibration and test depth arrays are incompatible")

    calibration = build_risk_calibration(
        calibration_arrays, full_depth, risk_quantiles=risk_quantiles
    )
    cal_residual = cal_true - cal_pred
    n_nodes = cal_pred.shape[1]
    lower_offset = np.empty_like(test_pred)
    upper_offset = np.empty_like(test_pred)
    detail: list[dict[str, Any]] = []

    pooled_symmetric = _symmetric_offsets(cal_residual.reshape(-1), nominal)
    pooled_asymmetric = _asymmetric_offsets(cal_residual.reshape(-1), nominal)

    if method == "marginal_symmetric":
        lower_offset.fill(pooled_symmetric[0])
        upper_offset.fill(pooled_symmetric[1])
        detail.append({
            "method": method,
            "node_index": -1,
            "risk_bin": -1,
            "n_calibration": int(cal_residual.size),
            "lower_offset": pooled_symmetric[0],
            "upper_offset": pooled_symmetric[1],
            "fallback": "none",
        })
    elif method == "nodewise_symmetric":
        for node in range(n_nodes):
            node_scores = cal_residual[:, node]
            offsets = (
                _symmetric_offsets(node_scores, nominal)
                if node_scores.size >= min_group_size
                else pooled_symmetric
            )
            lower_offset[:, node] = offsets[0]
            upper_offset[:, node] = offsets[1]
            detail.append({
                "method": method,
                "node_index": node,
                "risk_bin": -1,
                "n_calibration": int(node_scores.size),
                "lower_offset": offsets[0],
                "upper_offset": offsets[1],
                "fallback": "none" if node_scores.size >= min_group_size else "pooled",
            })
    else:
        cal_risk = forecast_risk_score(calibration_arrays, calibration.denominator)
        test_risk = forecast_risk_score(test_arrays, calibration.denominator)
        cal_bins = assign_risk_bins(cal_risk, calibration.node_cutpoints)
        test_bins = assign_risk_bins(test_risk, calibration.node_cutpoints)
        n_bins = calibration.node_cutpoints.shape[1] + 1
        for node in range(n_nodes):
            node_residual = cal_residual[:, node]
            node_offsets = (
                _asymmetric_offsets(node_residual, nominal)
                if node_residual.size >= min_group_size
                else pooled_asymmetric
            )
            for risk_bin in range(n_bins):
                calibration_mask = cal_bins[:, node] == risk_bin
                test_mask = test_bins[:, node] == risk_bin
                group = node_residual[calibration_mask]
                if group.size >= min_group_size:
                    offsets = _asymmetric_offsets(group, nominal)
                    fallback = "none"
                elif node_residual.size >= min_group_size:
                    offsets = node_offsets
                    fallback = "nodewise"
                else:
                    offsets = pooled_asymmetric
                    fallback = "pooled"
                lower_offset[test_mask, node] = offsets[0]
                upper_offset[test_mask, node] = offsets[1]
                detail.append({
                    "method": method,
                    "node_index": node,
                    "risk_bin": risk_bin,
                    "n_calibration": int(group.size),
                    "n_test": int(np.sum(test_mask)),
                    "lower_offset": offsets[0],
                    "upper_offset": offsets[1],
                    "fallback": fallback,
                })

    return test_pred + lower_offset, test_pred + upper_offset, detail, calibration


def diagnostic_conditions(
    calibration_arrays: dict[str, np.ndarray],
    test_arrays: dict[str, np.ndarray],
    full_depth: np.ndarray,
    calibration: RiskCalibration,
) -> dict[str, np.ndarray]:
    true_depth = _as_float(test_arrays["true_depth"])
    current_depth = _as_float(test_arrays["current_depth"])
    cal_true = _as_float(calibration_arrays["true_depth"])
    cal_rise = cal_true - _as_float(calibration_arrays["current_depth"])
    test_rise = true_depth - current_depth
    extreme_threshold = np.quantile(cal_true, 0.90, axis=0, method="higher")
    rapid_threshold = np.maximum(
        np.quantile(cal_rise, 0.90, axis=0, method="higher"), 0.0
    )
    full = _as_float(full_depth).reshape(1, -1)
    valid = np.isfinite(full) & (full > 0)
    test_risk = forecast_risk_score(test_arrays, calibration.denominator)
    cal_risk = forecast_risk_score(calibration_arrays, calibration.denominator)
    risk_q90 = np.quantile(cal_risk, 0.90, axis=0, method="higher")
    risk_q95 = np.quantile(cal_risk, 0.95, axis=0, method="higher")
    return {
        "all": np.ones_like(true_depth, dtype=bool),
        "extreme_depth_q90": true_depth >= extreme_threshold[None, :],
        "rising_limb": test_rise > 0,
        "rapid_rise_q90": test_rise >= rapid_threshold[None, :],
        "observed_overflow": _as_float(test_arrays["true_overflow"]) > 1e-8,
        "surcharge": valid & (true_depth >= full),
        "forecast_high_risk_q90": test_risk >= risk_q90[None, :],
        "forecast_critical_risk_q95": test_risk >= risk_q95[None, :],
    }


def evaluate_intervals(
    *,
    lower: np.ndarray,
    upper: np.ndarray,
    truth: np.ndarray,
    conditions: dict[str, np.ndarray],
    method: str,
    nominal: float,
) -> list[dict[str, Any]]:
    lower = _as_float(lower)
    upper = _as_float(upper)
    truth = _as_float(truth)
    covered = (truth >= lower) & (truth <= upper)
    width = upper - lower
    rows: list[dict[str, Any]] = []
    for name, mask in conditions.items():
        mask = np.asarray(mask, dtype=bool)
        n = int(np.sum(mask))
        rows.append({
            "method": method,
            "nominal_coverage": float(nominal),
            "condition": name,
            "observed_coverage": float(np.mean(covered[mask])) if n else float("nan"),
            "coverage_gap": float(np.mean(covered[mask]) - nominal) if n else float("nan"),
            "mean_interval_width": float(np.mean(width[mask])) if n else float("nan"),
            "median_interval_width": float(np.median(width[mask])) if n else float("nan"),
            "n_values": n,
        })
    return rows
