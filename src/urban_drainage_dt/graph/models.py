from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch
from torch import Tensor, nn


@dataclass
class HydraulicForecastOutput:
    depth_norm: Tensor
    volume_norm: Tensor
    flow_norm: Tensor
    source_norm: Tensor
    depth_physical: Tensor
    volume_physical: Tensor
    flow_physical: Tensor
    source_physical: Tensor
    mass_residual_physical: Tensor
    raw_mass_residual_physical: Tensor


class MLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, values: Tensor) -> Tensor:
        return self.network(values)


class GraphMessageLayer(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.message = MLP(hidden_dim * 3, hidden_dim, hidden_dim, dropout)
        self.node_update = MLP(hidden_dim * 3, hidden_dim, hidden_dim, dropout)
        self.edge_update = MLP(hidden_dim * 3, hidden_dim, hidden_dim, dropout)
        self.node_norm = nn.LayerNorm(hidden_dim)
        self.edge_norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        node_state: Tensor,
        edge_state: Tensor,
        source_index: Tensor,
        target_index: Tensor,
    ) -> tuple[Tensor, Tensor]:
        batch_size, n_nodes, hidden_dim = node_state.shape
        source_state = node_state[:, source_index, :]
        target_state = node_state[:, target_index, :]
        message = self.message(
            torch.cat([source_state, target_state, edge_state], dim=-1)
        )

        incoming = torch.zeros(
            batch_size,
            n_nodes,
            hidden_dim,
            dtype=node_state.dtype,
            device=node_state.device,
        )
        outgoing = torch.zeros_like(incoming)
        incoming.index_add_(1, target_index, message)
        outgoing.index_add_(1, source_index, message)

        node_delta = self.node_update(
            torch.cat([node_state, incoming, outgoing], dim=-1)
        )
        edge_delta = self.edge_update(
            torch.cat([edge_state, source_state, target_state], dim=-1)
        )
        node_state = self.node_norm(node_state + node_delta)
        edge_state = self.edge_norm(edge_state + edge_delta)
        return node_state, edge_state


class GraphForecastNetwork(nn.Module):
    """Fixed-topology spatiotemporal hydraulic graph predictor.

    ``projection_mode='exact'`` projects the predicted next volume, link flow,
    and net external source onto

        v_next = v_current + dt * (B q_next + source_next).

    The unconstrained and soft-penalty models use the same raw architecture.
    """

    def __init__(
        self,
        *,
        history_steps: int,
        node_input_dim: int,
        edge_input_dim: int,
        node_static: Tensor,
        edge_static: Tensor,
        incidence: Tensor,
        hidden_dim: int,
        message_layers: int,
        dropout: float,
        output_stats: Mapping[str, tuple[float, float]],
        projection_mode: str = "none",
    ) -> None:
        super().__init__()
        if projection_mode not in {"none", "exact"}:
            raise ValueError("projection_mode must be 'none' or 'exact'")
        if message_layers < 1:
            raise ValueError("message_layers must be at least one")

        self.history_steps = int(history_steps)
        self.projection_mode = projection_mode
        self.register_buffer("node_static", node_static.float().clone())
        self.register_buffer("edge_static", edge_static.float().clone())
        self.register_buffer("incidence", incidence.float().clone())

        source_index, target_index = torch.nonzero(
            incidence != 0, as_tuple=False
        ).unbind(dim=1)
        # Each edge occurs twice in the nonzero incidence entries. Recover the
        # source (-1) and target (+1) explicitly in edge order.
        n_edges = incidence.shape[1]
        edge_source = torch.empty(n_edges, dtype=torch.long)
        edge_target = torch.empty(n_edges, dtype=torch.long)
        for edge in range(n_edges):
            edge_source[edge] = torch.where(incidence[:, edge] < 0)[0][0]
            edge_target[edge] = torch.where(incidence[:, edge] > 0)[0][0]
        self.register_buffer("source_index", edge_source)
        self.register_buffer("target_index", edge_target)

        node_encoder_input = (
            history_steps * node_input_dim + int(node_static.shape[1])
        )
        edge_encoder_input = (
            history_steps * edge_input_dim + int(edge_static.shape[1])
        )
        self.node_encoder = nn.Sequential(
            nn.Linear(node_encoder_input, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
        )
        self.edge_encoder = nn.Sequential(
            nn.Linear(edge_encoder_input, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
        )
        self.layers = nn.ModuleList(
            [GraphMessageLayer(hidden_dim, dropout) for _ in range(message_layers)]
        )
        self.depth_head = nn.Linear(hidden_dim, 1)
        self.volume_head = nn.Linear(hidden_dim, 1)
        self.source_head = nn.Linear(hidden_dim, 1)
        self.flow_head = nn.Linear(hidden_dim, 1)

        for name in ["depth", "volume", "flow", "source"]:
            mean, std = output_stats[name]
            self.register_buffer(f"{name}_mean", torch.tensor(float(mean)))
            self.register_buffer(f"{name}_std", torch.tensor(max(float(std), 1e-8)))

    def _to_physical(self, name: str, normalized: Tensor) -> Tensor:
        return normalized * getattr(self, f"{name}_std") + getattr(
            self, f"{name}_mean"
        )

    def _to_normalized(self, name: str, physical: Tensor) -> Tensor:
        return (physical - getattr(self, f"{name}_mean")) / getattr(
            self, f"{name}_std"
        )

    def _mass_residual(
        self,
        volume: Tensor,
        flow: Tensor,
        source: Tensor,
        current_volume: Tensor,
        delta_t: Tensor,
    ) -> Tensor:
        internal = torch.einsum("ne,be->bn", self.incidence, flow)
        return volume - current_volume - delta_t[:, None] * (internal + source)

    def _exact_projection(
        self,
        volume: Tensor,
        flow: Tensor,
        source: Tensor,
        current_volume: Tensor,
        delta_t: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        original_dtype = volume.dtype
        volume64 = volume.to(torch.float64)
        flow64 = flow.to(torch.float64)
        source64 = source.to(torch.float64)
        current64 = current_volume.to(torch.float64)
        delta64 = delta_t.to(torch.float64)

        batch_size = volume64.shape[0]
        n_nodes, n_edges = self.incidence.shape
        identity = torch.eye(
            n_nodes, dtype=torch.float64, device=volume.device
        ).expand(batch_size, -1, -1)
        dt = delta64.reshape(batch_size, 1, 1)
        incidence = self.incidence.to(torch.float64).expand(batch_size, -1, -1)
        a = torch.cat([identity, -dt * incidence, -dt * identity], dim=2)
        z_raw = torch.cat([volume64, flow64, source64], dim=1)

        # W^{-1}; variance scales make the correction approximately Euclidean
        # in normalized output coordinates. The linear solve uses float64 to
        # keep the equality residual close to machine precision.
        inv_weight = torch.cat(
            [
                self.volume_std.to(torch.float64).square().expand(n_nodes),
                self.flow_std.to(torch.float64).square().expand(n_edges),
                self.source_std.to(torch.float64).square().expand(n_nodes),
            ]
        ).to(device=volume.device)
        winv_at = inv_weight[None, :, None] * a.transpose(1, 2)
        schur = torch.bmm(a, winv_at)
        residual = torch.bmm(a, z_raw.unsqueeze(-1)) - current64.unsqueeze(-1)
        dual = torch.linalg.solve(schur, residual)
        correction = torch.bmm(winv_at, dual).squeeze(-1)
        projected = (z_raw - correction).to(original_dtype)
        return (
            projected[:, :n_nodes],
            projected[:, n_nodes : n_nodes + n_edges],
            projected[:, n_nodes + n_edges :],
        )

    def forward(
        self,
        node_history: Tensor,
        edge_history: Tensor,
        current_volume_physical: Tensor,
        delta_t: Tensor,
    ) -> HydraulicForecastOutput:
        batch_size, n_nodes, history_steps, node_features = node_history.shape
        _, n_edges, edge_history_steps, edge_features = edge_history.shape
        if history_steps != self.history_steps or edge_history_steps != self.history_steps:
            raise ValueError("history length does not match the model")

        node_flat = node_history.reshape(batch_size, n_nodes, -1)
        edge_flat = edge_history.reshape(batch_size, n_edges, -1)
        node_static = self.node_static.unsqueeze(0).expand(batch_size, -1, -1)
        edge_static = self.edge_static.unsqueeze(0).expand(batch_size, -1, -1)
        node_state = self.node_encoder(torch.cat([node_flat, node_static], dim=-1))
        edge_state = self.edge_encoder(torch.cat([edge_flat, edge_static], dim=-1))

        for layer in self.layers:
            node_state, edge_state = layer(
                node_state, edge_state, self.source_index, self.target_index
            )

        depth_norm = self.depth_head(node_state).squeeze(-1)
        volume_norm = self.volume_head(node_state).squeeze(-1)
        source_norm = self.source_head(node_state).squeeze(-1)
        flow_norm = self.flow_head(edge_state).squeeze(-1)

        depth_physical = self._to_physical("depth", depth_norm)
        raw_volume = self._to_physical("volume", volume_norm)
        raw_flow = self._to_physical("flow", flow_norm)
        raw_source = self._to_physical("source", source_norm)
        raw_mass = self._mass_residual(
            raw_volume,
            raw_flow,
            raw_source,
            current_volume_physical,
            delta_t,
        )

        if self.projection_mode == "exact":
            volume_physical, flow_physical, source_physical = self._exact_projection(
                raw_volume,
                raw_flow,
                raw_source,
                current_volume_physical,
                delta_t,
            )
            volume_norm = self._to_normalized("volume", volume_physical)
            flow_norm = self._to_normalized("flow", flow_physical)
            source_norm = self._to_normalized("source", source_physical)
        else:
            volume_physical, flow_physical, source_physical = (
                raw_volume,
                raw_flow,
                raw_source,
            )

        mass_residual = self._mass_residual(
            volume_physical,
            flow_physical,
            source_physical,
            current_volume_physical,
            delta_t,
        )
        return HydraulicForecastOutput(
            depth_norm=depth_norm,
            volume_norm=volume_norm,
            flow_norm=flow_norm,
            source_norm=source_norm,
            depth_physical=depth_physical,
            volume_physical=volume_physical,
            flow_physical=flow_physical,
            source_physical=source_physical,
            mass_residual_physical=mass_residual,
            raw_mass_residual_physical=raw_mass,
        )
