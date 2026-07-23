from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
from torch import Tensor


@dataclass(frozen=True)
class SyntheticDrainageData:
    features: Tensor
    targets: Tensor
    b: Tensor
    incidence: Tensor
    n_nodes: int
    n_edges: int
    dt: float


def build_incidence_matrix(
    n_nodes: int,
    edges: Sequence[Sequence[int]],
    dtype: torch.dtype = torch.float64,
) -> Tensor:
    """Build B with -1 at each source and +1 at each destination."""
    matrix = torch.zeros((n_nodes, len(edges)), dtype=dtype)
    for edge_index, pair in enumerate(edges):
        if len(pair) != 2:
            raise ValueError("each edge must be [source,target]")
        source, target = int(pair[0]), int(pair[1])
        if source == target:
            raise ValueError("self-loops are not used")
        if not (0 <= source < n_nodes and 0 <= target < n_nodes):
            raise ValueError("edge endpoint is outside the node range")
        matrix[source, edge_index] = -1.0
        matrix[target, edge_index] = 1.0
    return matrix


def generate_synthetic_drainage_data(
    *,
    n_samples: int,
    n_nodes: int,
    edges: Sequence[Sequence[int]],
    dt: float,
    seed: int,
    observation_noise_sd: float = 0.0,
) -> SyntheticDrainageData:
    """Generate nonlinear but continuity-consistent toy trajectories."""
    rng = np.random.default_rng(seed)
    incidence = build_incidence_matrix(n_nodes, edges)
    n_edges = incidence.shape[1]

    conductance = rng.uniform(0.12, 0.38, size=n_edges)
    volume = rng.uniform(0.25, 0.95, size=(n_samples, n_nodes))

    severity = rng.gamma(shape=1.8, scale=0.09, size=(n_samples, 1))
    spatial_pattern = rng.uniform(0.55, 1.45, size=(n_samples, n_nodes))
    rainfall = severity * spatial_pattern

    drainage = 0.018 + 0.045 * volume
    drainage[:, -1] += 0.06 + 0.05 * volume[:, -1]

    control = rng.uniform(0.0, 0.025, size=(n_samples, n_nodes))
    control[:, 0] *= 0.1
    control[:, -1] *= 1.8

    source = np.asarray([int(edge[0]) for edge in edges])
    target = np.asarray([int(edge[1]) for edge in edges])

    head_difference = volume[:, source] - volume[:, target]
    rainfall_difference = rainfall[:, source] - rainfall[:, target]

    flow = (
        conductance[None, :] * np.tanh(2.5 * head_difference)
        + 0.04 * rainfall_difference
    )

    b = volume + dt * (rainfall - drainage - control)
    v_next = b + dt * (flow @ incidence.numpy().T)
    target_state = np.concatenate([v_next, flow], axis=1)

    if observation_noise_sd > 0:
        target_state = target_state + rng.normal(
            0.0,
            observation_noise_sd,
            size=target_state.shape,
        )

    features = np.concatenate(
        [volume, rainfall, drainage, control],
        axis=1,
    )

    return SyntheticDrainageData(
        features=torch.tensor(features, dtype=torch.float64),
        targets=torch.tensor(target_state, dtype=torch.float64),
        b=torch.tensor(b, dtype=torch.float64),
        incidence=incidence,
        n_nodes=n_nodes,
        n_edges=n_edges,
        dt=float(dt),
    )


def split_data(
    data: SyntheticDrainageData,
    *,
    train_fraction: float,
    validation_fraction: float,
    seed: int,
) -> dict[str, tuple[Tensor, Tensor, Tensor]]:
    """Create deterministic train, validation, and locked-test splits."""
    if train_fraction + validation_fraction >= 1:
        raise ValueError("train and validation fractions must sum to less than 1")

    n = data.features.shape[0]
    order = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    n_train = int(round(n * train_fraction))
    n_validation = int(round(n * validation_fraction))

    groups = {
        "train": order[:n_train],
        "validation": order[n_train:n_train + n_validation],
        "test": order[n_train + n_validation:],
    }

    return {
        name: (
            data.features[index],
            data.targets[index],
            data.b[index],
        )
        for name, index in groups.items()
    }
