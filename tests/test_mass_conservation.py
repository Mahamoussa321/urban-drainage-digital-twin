from __future__ import annotations

import torch

from urban_drainage_dt.data.synthetic import (
    generate_synthetic_drainage_data,
)
from urban_drainage_dt.physics.conservation import (
    WeightedAffineProjection,
    build_continuity_constraint,
    continuity_residual,
)


def test_noise_free_targets_are_feasible() -> None:
    data = generate_synthetic_drainage_data(
        n_samples=100,
        n_nodes=4,
        edges=[[0, 1], [1, 2], [1, 3], [3, 2]],
        dt=0.05,
        seed=9,
        observation_noise_sd=0.0,
    )
    a = build_continuity_constraint(data.incidence, data.dt)
    residual = continuity_residual(data.targets, a, data.b)
    assert float(residual.abs().max()) < 1e-12


def test_projection_corrects_mass_imbalance() -> None:
    data = generate_synthetic_drainage_data(
        n_samples=100,
        n_nodes=4,
        edges=[[0, 1], [1, 2], [1, 3], [3, 2]],
        dt=0.05,
        seed=10,
        observation_noise_sd=0.0,
    )
    a = build_continuity_constraint(data.incidence, data.dt)
    projector = WeightedAffineProjection(
        a,
        torch.ones(a.shape[1], dtype=torch.float64),
    )

    raw = data.targets + 0.1 * torch.randn_like(data.targets)
    projected = projector(raw, data.b)

    assert float(
        continuity_residual(raw, a, data.b).abs().mean()
    ) > 1e-4
    assert float(
        continuity_residual(projected, a, data.b).abs().max()
    ) < 1e-10
