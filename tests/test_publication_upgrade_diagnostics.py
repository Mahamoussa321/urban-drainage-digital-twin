from __future__ import annotations

import numpy as np

from urban_drainage_dt.evaluation.publication_upgrade import (
    empirical_depth_volume_consistency,
    thinned_conformal_sensitivity,
)


def test_thinned_conformal_returns_all_requested_strides():
    rng = np.random.default_rng(4)
    truth = rng.normal(size=(120, 3))
    calibration = {
        "pred_depth": truth + rng.normal(scale=0.1, size=truth.shape),
        "true_depth": truth,
    }
    test_truth = rng.normal(size=(90, 3))
    test = {
        "pred_depth": test_truth + rng.normal(scale=0.1, size=test_truth.shape),
        "true_depth": test_truth,
    }
    rows = thinned_conformal_sensitivity(
        calibration_arrays=calibration,
        test_arrays=test,
        nominal=0.95,
        strides=[1, 6, 12],
    )
    assert {row["stride_windows"] for row in rows} == {1, 6, 12}
    assert all(0.0 <= row["coverage_phase_mean"] <= 1.0 for row in rows)


def test_empirical_depth_volume_curve_recovers_linear_storage_relation():
    depth = np.linspace(0.0, 2.0, 500)[:, None]
    train_depth = np.hstack([depth, depth])
    train_volume = np.hstack([10.0 * depth, 4.0 * depth])
    predicted_depth = train_depth[::10]
    predicted_volume = train_volume[::10]
    metrics = empirical_depth_volume_consistency(
        train_depth=train_depth,
        train_volume=train_volume,
        predicted_depth=predicted_depth,
        predicted_volume=predicted_volume,
        n_quantile_bins=50,
    )
    assert metrics["consistency_rmse"] < 0.25
    assert metrics["n_values"] == predicted_depth.size


def test_empirical_depth_volume_consistency_reports_tail_and_range_metrics():
    depth = np.linspace(0.0, 1.0, 200)[:, None]
    volume = 5.0 * depth
    predicted_depth = np.array([[-0.1], [0.25], [0.75], [1.2]])
    predicted_volume = 5.0 * np.clip(predicted_depth, 0.0, 1.0)
    metrics = empirical_depth_volume_consistency(
        train_depth=depth,
        train_volume=volume,
        predicted_depth=predicted_depth,
        predicted_volume=predicted_volume,
        n_quantile_bins=40,
    )
    assert metrics["n_nodes"] == 1
    assert metrics["n_values"] == 4
    assert metrics["consistency_abs_q95"] >= 0.0
    assert metrics["consistency_relative_q95"] >= 0.0
    assert metrics["out_of_range_depth_fraction"] == 0.5


def test_empirical_depth_volume_consistency_rejects_too_few_bins():
    depth = np.linspace(0.0, 1.0, 20)[:, None]
    with np.testing.assert_raises(ValueError):
        empirical_depth_volume_consistency(
            train_depth=depth,
            train_volume=depth,
            predicted_depth=depth,
            predicted_volume=depth,
            n_quantile_bins=1,
        )
