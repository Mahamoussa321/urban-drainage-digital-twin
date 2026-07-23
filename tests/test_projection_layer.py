from __future__ import annotations

import torch

from urban_drainage_dt.physics.conservation import (
    WeightedAffineProjection,
)


def test_projection_satisfies_constraints() -> None:
    torch.manual_seed(1)
    a = torch.tensor(
        [
            [1.0, 0.0, -0.2, 0.0],
            [0.0, 1.0, 0.2, -0.2],
        ],
        dtype=torch.float64,
    )
    weights = torch.tensor(
        [1.0, 2.0, 0.5, 0.8],
        dtype=torch.float64,
    )
    projector = WeightedAffineProjection(a, weights)

    raw = torch.randn(20, 4, dtype=torch.float64)
    b = torch.randn(20, 2, dtype=torch.float64)
    projected = projector(raw, b)

    residual = projected @ a.transpose(0, 1) - b
    assert float(residual.abs().max()) < 1e-10


def test_projection_is_differentiable() -> None:
    a = torch.tensor(
        [[1.0, -0.1, 0.0]],
        dtype=torch.float64,
    )
    projector = WeightedAffineProjection(
        a,
        torch.ones(3, dtype=torch.float64),
    )

    raw = torch.randn(
        5,
        3,
        dtype=torch.float64,
        requires_grad=True,
    )
    b = torch.randn(5, 1, dtype=torch.float64)

    projector(raw, b).square().mean().backward()
    assert raw.grad is not None
    assert torch.isfinite(raw.grad).all()
