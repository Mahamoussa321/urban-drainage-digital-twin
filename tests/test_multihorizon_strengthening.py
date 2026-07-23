from __future__ import annotations

from pathlib import Path

import numpy as np

from urban_drainage_dt.evaluation.strengthening import (
    exact_project_numpy,
    metrics_from_arrays,
)
from urban_drainage_dt.graph.multihorizon import MultiHorizonGraphStore


def _write_tiny_graph_data(
    path: Path, *, reset_final_elapsed: bool = False
) -> None:
    n_time = 80
    n_nodes = 2
    n_edges = 1
    dt = np.full(n_time, 300.0, dtype=np.float32)
    elapsed = np.arange(n_time, dtype=np.float64) * 300.0
    if reset_final_elapsed:
        # Reproduce the SWMM completion sentinel found in real v0.3.4 arrays.
        elapsed[-1] = 0.0
    incidence = np.asarray([[-1.0], [1.0]], dtype=np.float32)

    time = np.arange(n_time, dtype=np.float64)
    flow = (0.01 * np.sin(time / 5.0))[:, None].astype(np.float32)
    source = np.stack(
        [0.02 + 0.002 * np.cos(time / 7.0), 0.01 + 0.001 * np.sin(time / 9.0)],
        axis=1,
    ).astype(np.float32)
    volume = np.zeros((n_time, n_nodes), dtype=np.float32)
    volume[0] = np.asarray([5.0, 3.0], dtype=np.float32)
    for index in range(1, n_time):
        internal = incidence @ flow[index]
        volume[index] = volume[index - 1] + dt[index] * (internal + source[index])
    depth = (volume / 100.0).astype(np.float32)

    node_values = np.stack(
        [
            depth,
            volume,
            source,
            np.maximum(source, 0.0),
            np.zeros_like(depth),
        ],
        axis=2,
    ).astype(np.float32)
    edge_values = np.stack(
        [flow, np.abs(flow), np.ones_like(flow)], axis=2
    ).astype(np.float32)

    np.savez_compressed(
        path,
        timestamps=np.asarray(
            [f"2000-01-01T00:{index:02d}:00" for index in range(n_time)],
            dtype="U19",
        ),
        elapsed_seconds=elapsed,
        delta_t=dt,
        node_values=node_values,
        edge_values=edge_values,
        depth=depth,
        volume=volume,
        flow=flow,
        source=source,
        incidence=incidence,
        node_static=np.zeros((n_nodes, 2), dtype=np.float32),
        edge_static=np.zeros((n_edges, 2), dtype=np.float32),
        node_mean=np.zeros(node_values.shape[2], dtype=np.float32),
        node_std=np.ones(node_values.shape[2], dtype=np.float32),
        edge_mean=np.zeros(edge_values.shape[2], dtype=np.float32),
        edge_std=np.ones(edge_values.shape[2], dtype=np.float32),
        train_indices=np.arange(10, 40, dtype=np.int64),
        validation_indices=np.arange(42, 52, dtype=np.int64),
        calibration_indices=np.arange(54, 64, dtype=np.int64),
        test_indices=np.arange(66, 80, dtype=np.int64),
    )


def test_interval_average_targets_satisfy_integrated_conservation(tmp_path: Path) -> None:
    data_file = tmp_path / "graph_model_data.npz"
    _write_tiny_graph_data(data_file)
    store = MultiHorizonGraphStore(
        data_file,
        history_steps=4,
        horizon_steps=6,
        node_input_features=[
            "depth",
            "volume",
            "total_inflow",
            "total_outflow",
            "overflow",
        ],
    )
    residual = store.integrated_target_residual("test")
    assert float(np.max(np.abs(residual))) < 2e-3
    assert store.split_sizes()["test"] == 14


def test_posthoc_projection_closes_integrated_mass_balance() -> None:
    rng = np.random.default_rng(7)
    n_samples, n_nodes, n_edges = 16, 3, 2
    incidence = np.asarray(
        [[-1.0, 0.0], [1.0, -1.0], [0.0, 1.0]], dtype=np.float64
    )
    current = rng.normal(10.0, 1.0, size=(n_samples, n_nodes))
    volume = rng.normal(10.0, 2.0, size=(n_samples, n_nodes))
    flow = rng.normal(0.0, 0.2, size=(n_samples, n_edges))
    source = rng.normal(0.0, 0.05, size=(n_samples, n_nodes))
    delta_t = np.full(n_samples, 1800.0)
    stats = {
        "depth": (0.0, 1.0),
        "volume": (0.0, 2.0),
        "flow": (0.0, 0.2),
        "source": (0.0, 0.05),
    }
    projected_volume, projected_flow, projected_source, _ = exact_project_numpy(
        volume=volume,
        flow=flow,
        source=source,
        current_volume=current,
        delta_t=delta_t,
        incidence=incidence,
        output_stats=stats,
        batch_size=8,
    )
    arrays = {
        "pred_depth": np.zeros((n_samples, n_nodes), dtype=np.float32),
        "true_depth": np.zeros((n_samples, n_nodes), dtype=np.float32),
        "pred_volume": projected_volume,
        "true_volume": projected_volume.copy(),
        "pred_flow": projected_flow,
        "true_flow": projected_flow.copy(),
        "pred_source": projected_source,
        "true_source": projected_source.copy(),
        "current_volume": current.astype(np.float32),
        "delta_t": delta_t.astype(np.float32),
    }
    metrics = metrics_from_arrays(arrays, incidence=incidence)
    assert metrics["mass_residual_max_abs"] < 5e-3

def test_final_swmm_elapsed_reset_is_repaired_for_horizon_windows(
    tmp_path: Path,
) -> None:
    data_file = tmp_path / "graph_model_data_final_reset.npz"
    _write_tiny_graph_data(data_file, reset_final_elapsed=True)
    store = MultiHorizonGraphStore(
        data_file,
        history_steps=4,
        horizon_steps=6,
        node_input_features=[
            "depth",
            "volume",
            "total_inflow",
            "total_outflow",
            "overflow",
        ],
    )
    assert store.elapsed_clock_repair_count == 1
    assert np.all(np.diff(store.elapsed_seconds) > 0)
    assert float(store.splits["test"].total_delta_t[-1]) == 1800.0
    residual = store.integrated_target_residual("test")
    assert float(np.max(np.abs(residual))) < 2e-3

