from __future__ import annotations

import torch

from urban_drainage_dt.physics.conservation import (
    WeightedAffineProjection,
)


def inverse_permutation(permutation: torch.Tensor) -> torch.Tensor:
    inverse = torch.empty_like(permutation)
    inverse[permutation] = torch.arange(permutation.numel())
    return inverse


def test_projection_commutes_with_relabeling() -> None:
    torch.manual_seed(11)

    a = torch.randn(4, 9, dtype=torch.float64)
    a[:, :4] = torch.eye(4, dtype=torch.float64)

    weights = torch.rand(9, dtype=torch.float64) + 0.4
    raw = torch.randn(7, 9, dtype=torch.float64)
    b = torch.randn(7, 4, dtype=torch.float64)

    reference = WeightedAffineProjection(a, weights)(raw, b)

    row_perm = torch.tensor([2, 0, 3, 1])
    col_perm = torch.tensor([4, 0, 8, 3, 1, 7, 2, 5, 6])

    projected_permuted = WeightedAffineProjection(
        a[row_perm][:, col_perm],
        weights[col_perm],
    )(
        raw[:, col_perm],
        b[:, row_perm],
    )

    restored = projected_permuted[
        :,
        inverse_permutation(col_perm),
    ]
    assert torch.allclose(
        reference,
        restored,
        atol=1e-10,
        rtol=1e-10,
    )
