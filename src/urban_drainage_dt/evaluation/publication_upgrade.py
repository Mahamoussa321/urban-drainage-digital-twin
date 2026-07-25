from __future__ import annotations

from typing import Any, Iterable

import numpy as np

from urban_drainage_dt.evaluation.conditional_conformal import (
    finite_sample_upper_quantile,
)


def thinned_conformal_sensitivity(
    *,
    calibration_arrays: dict[str, np.ndarray],
    test_arrays: dict[str, np.ndarray],
    nominal: float,
    strides: Iterable[int],
    conditions: dict[str, np.ndarray] | None = None,
) -> list[dict[str, Any]]:
    """Dependence-sensitivity diagnostic using phase-offset thinning.

    For each stride, every phase offset is analyzed separately. Calibration and
    test windows are thinned by the same phase, reducing overlap among retained
    windows. Results are summarized across phase offsets. This is a sensitivity
    analysis, not a claim of exact validity for arbitrary dependent sequences.
    """
    cal_error = np.abs(
        np.asarray(calibration_arrays["pred_depth"], dtype=np.float64)
        - np.asarray(calibration_arrays["true_depth"], dtype=np.float64)
    )
    test_error = np.abs(
        np.asarray(test_arrays["pred_depth"], dtype=np.float64)
        - np.asarray(test_arrays["true_depth"], dtype=np.float64)
    )
    if cal_error.ndim != 2 or test_error.ndim != 2:
        raise ValueError("Depth arrays must be two-dimensional")
    if conditions is None:
        conditions = {"all": np.ones_like(test_error, dtype=bool)}

    rows: list[dict[str, Any]] = []
    for raw_stride in strides:
        stride = int(raw_stride)
        if stride < 1:
            raise ValueError("Every thinning stride must be positive")
        phase_rows: dict[str, list[dict[str, float]]] = {
            name: [] for name in conditions
        }
        for phase in range(stride):
            cal_phase = cal_error[phase::stride]
            test_phase = test_error[phase::stride]
            if cal_phase.size == 0 or test_phase.size == 0:
                continue
            quantile = finite_sample_upper_quantile(cal_phase.reshape(-1), nominal)
            for condition_name, mask in conditions.items():
                phase_mask = np.asarray(mask, dtype=bool)[phase::stride]
                n_values = int(np.sum(phase_mask))
                if n_values == 0:
                    continue
                covered = test_phase[phase_mask] <= quantile
                phase_rows[condition_name].append(
                    {
                        "coverage": float(np.mean(covered)),
                        "width": float(2.0 * quantile),
                        "n_values": float(n_values),
                    }
                )
        for condition_name, values in phase_rows.items():
            if not values:
                continue
            coverage = np.asarray([value["coverage"] for value in values])
            width = np.asarray([value["width"] for value in values])
            rows.append(
                {
                    "stride_windows": stride,
                    "n_phases": int(len(values)),
                    "condition": condition_name,
                    "nominal_coverage": float(nominal),
                    "coverage_phase_mean": float(np.mean(coverage)),
                    "coverage_phase_min": float(np.min(coverage)),
                    "coverage_phase_max": float(np.max(coverage)),
                    "mean_interval_width": float(np.mean(width)),
                    "total_test_values": int(
                        sum(int(value["n_values"]) for value in values)
                    ),
                }
            )
    return rows


def empirical_depth_volume_consistency(
    *,
    train_depth: np.ndarray,
    train_volume: np.ndarray,
    predicted_depth: np.ndarray,
    predicted_volume: np.ndarray,
    n_quantile_bins: int = 80,
) -> dict[str, float]:
    """Compare forecasts with empirical node-specific SWMM storage curves.

    A robust piecewise-linear curve is estimated for each node from training
    depth-volume pairs using quantile bins. Bin medians are monotonized because
    storage should be nondecreasing with depth. The diagnostic measures
    disagreement between predicted volume and volume implied by predicted depth.
    It is an audit and does not replace a formal storage-curve constraint.
    """
    train_depth = np.asarray(train_depth, dtype=np.float64)
    train_volume = np.asarray(train_volume, dtype=np.float64)
    predicted_depth = np.asarray(predicted_depth, dtype=np.float64)
    predicted_volume = np.asarray(predicted_volume, dtype=np.float64)
    if train_depth.ndim != 2 or predicted_depth.ndim != 2:
        raise ValueError("Depth arrays must be two-dimensional")
    if train_depth.shape != train_volume.shape:
        raise ValueError("Training depth and volume arrays must align")
    if predicted_depth.shape != predicted_volume.shape:
        raise ValueError("Predicted depth and volume arrays must align")
    if train_depth.shape[1] != predicted_depth.shape[1]:
        raise ValueError("Training and prediction node counts differ")
    if int(n_quantile_bins) < 2:
        raise ValueError("n_quantile_bins must be at least two")

    residuals: list[np.ndarray] = []
    absolute_relative: list[np.ndarray] = []
    out_of_range: list[np.ndarray] = []
    n_nodes = 0
    for node in range(train_depth.shape[1]):
        depth = train_depth[:, node]
        volume = train_volume[:, node]
        finite = np.isfinite(depth) & np.isfinite(volume)
        if np.count_nonzero(finite) < 4:
            continue
        depth = depth[finite]
        volume = volume[finite]
        pred_depth = predicted_depth[:, node]
        pred_volume = predicted_volume[:, node]
        pred_finite = np.isfinite(pred_depth) & np.isfinite(pred_volume)
        if not np.any(pred_finite):
            continue

        quantiles = np.linspace(0.0, 1.0, min(int(n_quantile_bins), len(depth)) + 1)
        edges = np.unique(np.quantile(depth, quantiles))
        if edges.size < 2:
            expected = np.full(np.count_nonzero(pred_finite), np.median(volume))
            depth_min = depth_max = float(np.median(depth))
        else:
            centers: list[float] = []
            medians: list[float] = []
            bins = np.digitize(depth, edges[1:-1], right=False)
            for bin_index in range(edges.size - 1):
                mask = bins == bin_index
                if np.any(mask):
                    centers.append(float(np.median(depth[mask])))
                    medians.append(float(np.median(volume[mask])))
            x = np.asarray(centers, dtype=np.float64)
            y = np.asarray(medians, dtype=np.float64)
            order = np.argsort(x)
            x = x[order]
            y = y[order]
            x, unique_index = np.unique(x, return_index=True)
            y = y[unique_index]
            if x.size < 2:
                expected = np.full(np.count_nonzero(pred_finite), float(np.median(volume)))
                depth_min = depth_max = float(np.median(depth))
            else:
                y = np.maximum.accumulate(y)
                expected = np.interp(
                    pred_depth[pred_finite], x, y, left=y[0], right=y[-1]
                )
                depth_min = float(x[0])
                depth_max = float(x[-1])

        residual = pred_volume[pred_finite] - expected
        residuals.append(residual)
        scale = max(float(np.quantile(np.abs(volume), 0.95)), 1e-6)
        absolute_relative.append(np.abs(residual) / scale)
        out_of_range.append(
            (pred_depth[pred_finite] < depth_min) | (pred_depth[pred_finite] > depth_max)
        )
        n_nodes += 1

    if not residuals:
        return {
            "consistency_rmse": float("nan"),
            "consistency_mae": float("nan"),
            "consistency_bias": float("nan"),
            "consistency_abs_q95": float("nan"),
            "consistency_relative_mae": float("nan"),
            "consistency_relative_q95": float("nan"),
            "out_of_range_depth_fraction": float("nan"),
            "n_values": 0,
            "n_nodes": 0,
        }
    residual = np.concatenate(residuals)
    absolute = np.abs(residual)
    relative = np.concatenate(absolute_relative)
    outside = np.concatenate(out_of_range)
    return {
        "consistency_rmse": float(np.sqrt(np.mean(np.square(residual)))),
        "consistency_mae": float(np.mean(absolute)),
        "consistency_bias": float(np.mean(residual)),
        "consistency_abs_q95": float(np.quantile(absolute, 0.95)),
        "consistency_relative_mae": float(np.mean(relative)),
        "consistency_relative_q95": float(np.quantile(relative, 0.95)),
        "out_of_range_depth_fraction": float(np.mean(outside)),
        "n_values": int(residual.size),
        "n_nodes": int(n_nodes),
    }
