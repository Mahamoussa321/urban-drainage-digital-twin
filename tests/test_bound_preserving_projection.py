from __future__ import annotations

import numpy as np
import pytest

from urban_drainage_dt.evaluation.bound_preserving import (
    bound_preserving_exact_repair,
    continuity_residual,
)


def _arrays() -> dict[str, np.ndarray]:
    return {
        "pred_depth": np.array([[-0.2, 0.4], [0.1, -0.1]], dtype=np.float32),
        "pred_volume": np.array([[-2.0, 3.0], [1.0, -4.0]], dtype=np.float32),
        "pred_flow": np.array([[0.2], [-0.1]], dtype=np.float32),
        "pred_source": np.array([[0.0, 0.0], [0.0, 0.0]], dtype=np.float32),
        "current_volume": np.array([[1.0, 1.0], [1.0, 1.0]], dtype=np.float32),
        "delta_t": np.array([10.0, 20.0], dtype=np.float32),
        "true_depth": np.zeros((2, 2), dtype=np.float32),
        "true_volume": np.zeros((2, 2), dtype=np.float32),
        "true_flow": np.zeros((2, 1), dtype=np.float32),
        "true_source": np.zeros((2, 2), dtype=np.float32),
    }


def test_repair_is_nonnegative_and_mass_conserving() -> None:
    incidence = np.array([[-1.0], [1.0]], dtype=np.float32)
    repaired, diagnostics = bound_preserving_exact_repair(
        _arrays(), incidence=incidence, flow_std=2.0, source_std=1.0
    )
    assert repaired["pred_depth"].min() >= 0.0
    assert repaired["pred_volume"].min() >= 0.0
    residual = continuity_residual(
        incidence,
        repaired["pred_volume"],
        repaired["pred_flow"],
        repaired["pred_source"],
        repaired["current_volume"],
        repaired["delta_t"],
    )
    assert np.max(np.abs(residual)) < 1e-5
    assert diagnostics["negative_volume_count_before"] == 2


def test_already_feasible_exact_input_is_unchanged() -> None:
    incidence = np.array([[-1.0], [1.0]], dtype=np.float32)
    arrays = _arrays()
    arrays["pred_depth"][:] = 0.5
    arrays["pred_volume"][:] = arrays["current_volume"]
    arrays["pred_flow"][:] = 0.0
    arrays["pred_source"][:] = 0.0
    repaired, _ = bound_preserving_exact_repair(
        arrays, incidence=incidence, flow_std=1.0, source_std=1.0
    )
    for key in ["pred_depth", "pred_volume", "pred_flow", "pred_source"]:
        assert np.allclose(repaired[key], arrays[key], atol=1e-7)


def test_invalid_delta_t_is_rejected() -> None:
    incidence = np.array([[-1.0], [1.0]], dtype=np.float32)
    arrays = _arrays()
    arrays["delta_t"][0] = 0.0
    with pytest.raises(ValueError, match="delta_t"):
        bound_preserving_exact_repair(
            arrays, incidence=incidence, flow_std=1.0, source_std=1.0
        )


def test_weight_scales_change_correction_allocation() -> None:
    incidence = np.array([[-1.0], [1.0]], dtype=np.float32)
    arrays = _arrays()
    repaired_flow, _ = bound_preserving_exact_repair(
        arrays, incidence=incidence, flow_std=10.0, source_std=0.1
    )
    repaired_source, _ = bound_preserving_exact_repair(
        arrays, incidence=incidence, flow_std=0.1, source_std=10.0
    )
    flow_change_a = np.linalg.norm(repaired_flow["pred_flow"] - arrays["pred_flow"])
    flow_change_b = np.linalg.norm(repaired_source["pred_flow"] - arrays["pred_flow"])
    assert flow_change_a > flow_change_b
