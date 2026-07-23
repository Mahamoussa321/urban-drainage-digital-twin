from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn


def build_continuity_constraint(incidence: Tensor, dt: float) -> Tensor:
    """Return A=[I,-dt*B] for z=[v_next,q_next]."""
    if incidence.ndim != 2:
        raise ValueError("incidence must be two-dimensional")
    n_nodes = incidence.shape[0]
    identity = torch.eye(
        n_nodes,
        dtype=incidence.dtype,
        device=incidence.device,
    )
    return torch.cat([identity, -float(dt) * incidence], dim=1)


def continuity_residual(z: Tensor, a: Tensor, b: Tensor) -> Tensor:
    """Return the batched affine residual Az-b."""
    if z.ndim == 1:
        z = z.unsqueeze(0)
    if b.ndim == 1:
        b = b.unsqueeze(0)
    return z @ a.transpose(0, 1) - b


@dataclass(frozen=True)
class ProjectionDiagnostics:
    raw_max_abs_residual: float
    projected_max_abs_residual: float
    mean_correction_norm: float


class WeightedAffineProjection(nn.Module):
    """Exact weighted projection onto Az=b.

    Solves:

        min_z 0.5 (z-z_raw)^T W (z-z_raw)
        subject to A z = b

    for diagonal positive W.
    """

    def __init__(self, a: Tensor, weight_diag: Tensor) -> None:
        super().__init__()
        if a.ndim != 2:
            raise ValueError("a must be two-dimensional")
        if weight_diag.ndim != 1:
            raise ValueError("weight_diag must be one-dimensional")
        if a.shape[1] != weight_diag.numel():
            raise ValueError("weight length must equal the state dimension")
        if torch.any(weight_diag <= 0):
            raise ValueError("projection weights must be positive")
        self.register_buffer("a", a.clone())
        self.register_buffer("weight_diag", weight_diag.clone())

    def forward(self, z_raw: Tensor, b: Tensor) -> Tensor:
        vector_input = z_raw.ndim == 1
        if vector_input:
            z_raw = z_raw.unsqueeze(0)
        if b.ndim == 1:
            b = b.unsqueeze(0)

        inv_weight = self.weight_diag.reciprocal()
        winv_at = inv_weight.unsqueeze(1) * self.a.transpose(0, 1)
        schur = self.a @ winv_at
        residual = continuity_residual(z_raw, self.a, b)

        try:
            dual = torch.linalg.solve(
                schur,
                residual.transpose(0, 1),
            ).transpose(0, 1)
        except RuntimeError:
            dual = residual @ torch.linalg.pinv(schur).transpose(0, 1)

        correction = dual @ winv_at.transpose(0, 1)
        projected = z_raw - correction
        return projected.squeeze(0) if vector_input else projected

    @torch.no_grad()
    def diagnostics(
        self,
        z_raw: Tensor,
        z_projected: Tensor,
        b: Tensor,
    ) -> ProjectionDiagnostics:
        raw_residual = continuity_residual(z_raw, self.a, b)
        projected_residual = continuity_residual(z_projected, self.a, b)
        correction = z_projected - z_raw
        return ProjectionDiagnostics(
            raw_max_abs_residual=float(raw_residual.abs().max().item()),
            projected_max_abs_residual=float(
                projected_residual.abs().max().item()
            ),
            mean_correction_norm=float(
                torch.linalg.vector_norm(correction, dim=1).mean().item()
            ),
        )
