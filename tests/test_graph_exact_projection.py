from __future__ import annotations

import torch

from urban_drainage_dt.graph.models import GraphForecastNetwork


def test_exact_graph_model_enforces_dynamic_continuity() -> None:
    torch.manual_seed(4)
    incidence = torch.tensor(
        [
            [-1.0, 0.0],
            [1.0, -1.0],
            [0.0, 1.0],
        ]
    )
    model = GraphForecastNetwork(
        history_steps=3,
        node_input_dim=2,
        edge_input_dim=2,
        node_static=torch.zeros(3, 1),
        edge_static=torch.zeros(2, 1),
        incidence=incidence,
        hidden_dim=12,
        message_layers=2,
        dropout=0.0,
        output_stats={
            "depth": (0.0, 1.0),
            "volume": (2.0, 3.0),
            "flow": (0.0, 0.5),
            "source": (0.0, 0.2),
        },
        projection_mode="exact",
    )
    output = model(
        torch.randn(5, 3, 3, 2),
        torch.randn(5, 2, 3, 2),
        torch.rand(5, 3) * 10,
        torch.full((5,), 300.0),
    )
    assert float(output.mass_residual_physical.detach().abs().max()) < 5e-4


def test_unconstrained_graph_model_is_differentiable() -> None:
    incidence = torch.tensor([[-1.0], [1.0]])
    model = GraphForecastNetwork(
        history_steps=2,
        node_input_dim=1,
        edge_input_dim=1,
        node_static=torch.zeros(2, 0),
        edge_static=torch.zeros(1, 0),
        incidence=incidence,
        hidden_dim=8,
        message_layers=1,
        dropout=0.0,
        output_stats={
            "depth": (0.0, 1.0),
            "volume": (0.0, 1.0),
            "flow": (0.0, 1.0),
            "source": (0.0, 1.0),
        },
        projection_mode="none",
    )
    output = model(
        torch.randn(3, 2, 2, 1),
        torch.randn(3, 1, 2, 1),
        torch.randn(3, 2),
        torch.full((3,), 60.0),
    )
    loss = (
        output.depth_norm.square().mean()
        + output.volume_norm.square().mean()
        + output.flow_norm.square().mean()
        + output.source_norm.square().mean()
    )
    loss.backward()
    assert all(
        parameter.grad is not None
        for parameter in model.parameters()
        if parameter.requires_grad
    )
