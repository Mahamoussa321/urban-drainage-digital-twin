from __future__ import annotations

import numpy as np

from urban_drainage_dt.evaluation.conditional_conformal import (
    assign_risk_bins,
    build_risk_calibration,
    construct_intervals,
    diagnostic_conditions,
    evaluate_intervals,
    finite_sample_upper_quantile,
)


def _arrays(seed: int, n: int = 1200, nodes: int = 3):
    rng = np.random.default_rng(seed)
    current = rng.uniform(0.1, 0.9, size=(n, nodes))
    pred = current + rng.normal(0.05, 0.08, size=(n, nodes))
    risk = np.maximum(pred, current)
    signed = rng.normal(0.0, 0.03 + 0.08 * risk, size=(n, nodes))
    true = pred + signed
    return {
        "pred_depth": pred.astype(np.float32),
        "true_depth": true.astype(np.float32),
        "current_depth": current.astype(np.float32),
        "true_overflow": (true > 1.0).astype(np.float32),
    }


def test_finite_sample_quantile_is_conservative_order_statistic():
    values = np.arange(1, 101, dtype=float)
    assert finite_sample_upper_quantile(values, 0.90) == 91.0


def test_risk_bins_use_only_prediction_time_arrays():
    calibration = _arrays(1)
    full_depth = np.ones(3)
    risk = build_risk_calibration(calibration, full_depth)
    assigned = assign_risk_bins(
        np.maximum(calibration["pred_depth"], calibration["current_depth"]),
        risk.node_cutpoints,
    )
    assert assigned.shape == calibration["pred_depth"].shape
    assert assigned.min() >= 0
    assert assigned.max() <= len(risk.risk_quantiles)


def test_nodewise_risk_intervals_are_finite_and_cover_marginally():
    calibration = _arrays(2, n=3000)
    test = _arrays(3, n=3000)
    full_depth = np.ones(3)
    lower, upper, details, risk = construct_intervals(
        calibration_arrays=calibration,
        test_arrays=test,
        full_depth=full_depth,
        nominal=0.90,
        method="nodewise_risk_asymmetric",
        min_group_size=50,
    )
    assert np.isfinite(lower).all() and np.isfinite(upper).all()
    assert np.all(upper >= lower)
    assert details
    conditions = diagnostic_conditions(calibration, test, full_depth, risk)
    rows = evaluate_intervals(
        lower=lower,
        upper=upper,
        truth=test["true_depth"],
        conditions=conditions,
        method="nodewise_risk_asymmetric",
        nominal=0.90,
    )
    all_row = next(row for row in rows if row["condition"] == "all")
    assert all_row["observed_coverage"] >= 0.86


def test_small_risk_groups_fall_back_without_nan():
    calibration = _arrays(4, n=80)
    test = _arrays(5, n=50)
    lower, upper, details, _ = construct_intervals(
        calibration_arrays=calibration,
        test_arrays=test,
        full_depth=np.ones(3),
        nominal=0.95,
        method="nodewise_risk_asymmetric",
        min_group_size=100,
    )
    assert np.isfinite(lower).all() and np.isfinite(upper).all()
    assert any(item["fallback"] != "none" for item in details)
