from __future__ import annotations

import torch

from urban_drainage_dt.graph.baselines import GCNGRUBaseline, TemporalGRUBaseline


def _inputs():
    incidence = torch.tensor(
        [[-1.0, 0.0], [1.0, -1.0], [0.0, 1.0]], dtype=torch.float32
    )
    node_static = torch.zeros(3, 2)
    edge_static = torch.zeros(2, 2)
    stats = {name: (0.0, 1.0) for name in ("depth", "volume", "flow", "source")}
    node_history = torch.randn(4, 3, 6, 5)
    edge_history = torch.randn(4, 2, 6, 3)
    current_volume = torch.rand(4, 3)
    delta_t = torch.full((4,), 300.0)
    return incidence, node_static, edge_static, stats, node_history, edge_history, current_volume, delta_t


def test_temporal_gru_shapes_and_finite_outputs():
    values = _inputs()
    model = TemporalGRUBaseline(
        history_steps=6,
        node_input_dim=5,
        edge_input_dim=3,
        node_static=values[1],
        edge_static=values[2],
        incidence=values[0],
        hidden_dim=12,
        dropout=0.0,
        output_stats=values[3],
    )
    output = model(values[4], values[5], values[6], values[7])
    assert output.depth_physical.shape == (4, 3)
    assert output.flow_physical.shape == (4, 2)
    assert torch.isfinite(output.mass_residual_physical).all()


def test_gcn_gru_shapes_and_finite_outputs():
    values = _inputs()
    model = GCNGRUBaseline(
        history_steps=6,
        node_input_dim=5,
        edge_input_dim=3,
        node_static=values[1],
        edge_static=values[2],
        incidence=values[0],
        hidden_dim=12,
        graph_layers=2,
        dropout=0.0,
        output_stats=values[3],
    )
    output = model(values[4], values[5], values[6], values[7])
    assert output.volume_physical.shape == (4, 3)
    assert output.source_physical.shape == (4, 3)
    assert torch.isfinite(output.depth_physical).all()
