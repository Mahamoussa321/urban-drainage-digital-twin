from __future__ import annotations

import torch
from torch import Tensor

from urban_drainage_dt.physics.conservation import continuity_residual


def _rmse(error: Tensor) -> float:
    return float(torch.sqrt(torch.mean(error.square())).item())


@torch.no_grad()
def evaluate_predictions(
    prediction: Tensor,
    target: Tensor,
    *,
    a: Tensor,
    b: Tensor,
    n_nodes: int,
) -> dict[str, float]:
    """Compute toy predictive and physical-validity metrics."""
    error = prediction - target
    residual = continuity_residual(prediction, a, b)

    centered = target - target.mean(dim=0, keepdim=True)
    ss_total = centered.square().sum()
    ss_residual = error.square().sum()
    r2 = 1.0 - float((ss_residual / ss_total).item())

    return {
        "rmse_all": _rmse(error),
        "mae_all": float(error.abs().mean().item()),
        "rmse_volume": _rmse(error[:, :n_nodes]),
        "rmse_flow": _rmse(error[:, n_nodes:]),
        "r2_all": r2,
        "mass_residual_mean_abs": float(residual.abs().mean().item()),
        "mass_residual_max_abs": float(residual.abs().max().item()),
    }
