from __future__ import annotations

from typing import Mapping

import torch
from torch import Tensor, nn

from urban_drainage_dt.graph.models import HydraulicForecastOutput


class _HydraulicBaselineBase(nn.Module):
    """Shared physical-output helpers for independent forecasting baselines."""

    def __init__(
        self,
        *,
        incidence: Tensor,
        output_stats: Mapping[str, tuple[float, float]],
    ) -> None:
        super().__init__()
        self.register_buffer("incidence", incidence.float().clone())
        for name in ("depth", "volume", "flow", "source"):
            mean, std = output_stats[name]
            self.register_buffer(f"{name}_mean", torch.tensor(float(mean)))
            self.register_buffer(f"{name}_std", torch.tensor(max(float(std), 1e-8)))

    def _to_physical(self, name: str, normalized: Tensor) -> Tensor:
        return normalized * getattr(self, f"{name}_std") + getattr(
            self, f"{name}_mean"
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

    def _make_output(
        self,
        *,
        depth_norm: Tensor,
        volume_norm: Tensor,
        flow_norm: Tensor,
        source_norm: Tensor,
        current_volume_physical: Tensor,
        delta_t: Tensor,
    ) -> HydraulicForecastOutput:
        depth = self._to_physical("depth", depth_norm)
        volume = self._to_physical("volume", volume_norm)
        flow = self._to_physical("flow", flow_norm)
        source = self._to_physical("source", source_norm)
        mass = self._mass_residual(
            volume, flow, source, current_volume_physical, delta_t
        )
        return HydraulicForecastOutput(
            depth_norm=depth_norm,
            volume_norm=volume_norm,
            flow_norm=flow_norm,
            source_norm=source_norm,
            depth_physical=depth,
            volume_physical=volume,
            flow_physical=flow,
            source_physical=source,
            mass_residual_physical=mass,
            raw_mass_residual_physical=mass,
        )


class TemporalGRUBaseline(_HydraulicBaselineBase):
    """Topology-free temporal baseline with shared node and edge GRUs.

    Each node and each edge is encoded independently through time. Static
    descriptors are appended only after recurrent encoding. The model therefore
    supplies a genuine non-graph temporal comparator while retaining identical
    inputs, targets, normalization, and training protocol.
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
        dropout: float,
        output_stats: Mapping[str, tuple[float, float]],
    ) -> None:
        super().__init__(incidence=incidence, output_stats=output_stats)
        self.history_steps = int(history_steps)
        self.register_buffer("node_static", node_static.float().clone())
        self.register_buffer("edge_static", edge_static.float().clone())
        recurrent_dropout = 0.0  # one recurrent layer; head dropout remains active
        self.node_gru = nn.GRU(
            input_size=node_input_dim,
            hidden_size=hidden_dim,
            batch_first=True,
            dropout=recurrent_dropout,
        )
        self.edge_gru = nn.GRU(
            input_size=edge_input_dim,
            hidden_size=hidden_dim,
            batch_first=True,
            dropout=recurrent_dropout,
        )
        node_head_dim = hidden_dim + int(node_static.shape[1])
        edge_head_dim = hidden_dim + int(edge_static.shape[1])
        self.node_head = nn.Sequential(
            nn.Linear(node_head_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 3),
        )
        self.edge_head = nn.Sequential(
            nn.Linear(edge_head_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        node_history: Tensor,
        edge_history: Tensor,
        current_volume_physical: Tensor,
        delta_t: Tensor,
    ) -> HydraulicForecastOutput:
        batch, n_nodes, history, node_features = node_history.shape
        _, n_edges, edge_history_steps, edge_features = edge_history.shape
        if history != self.history_steps or edge_history_steps != self.history_steps:
            raise ValueError("history length does not match the baseline")

        node_sequence = node_history.reshape(batch * n_nodes, history, node_features)
        edge_sequence = edge_history.reshape(batch * n_edges, history, edge_features)
        _, node_hidden = self.node_gru(node_sequence)
        _, edge_hidden = self.edge_gru(edge_sequence)
        node_hidden = node_hidden[-1].reshape(batch, n_nodes, -1)
        edge_hidden = edge_hidden[-1].reshape(batch, n_edges, -1)

        node_static = self.node_static.unsqueeze(0).expand(batch, -1, -1)
        edge_static = self.edge_static.unsqueeze(0).expand(batch, -1, -1)
        node_output = self.node_head(torch.cat([node_hidden, node_static], dim=-1))
        edge_output = self.edge_head(torch.cat([edge_hidden, edge_static], dim=-1))

        return self._make_output(
            depth_norm=node_output[..., 0],
            volume_norm=node_output[..., 1],
            source_norm=node_output[..., 2],
            flow_norm=edge_output[..., 0],
            current_volume_physical=current_volume_physical,
            delta_t=delta_t,
        )


class _NormalizedGraphLayer(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.self_linear = nn.Linear(hidden_dim, hidden_dim)
        self.neighbor_linear = nn.Linear(hidden_dim, hidden_dim)
        self.edge_to_node = nn.Linear(hidden_dim, hidden_dim)
        self.node_norm = nn.LayerNorm(hidden_dim)
        self.edge_update = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.edge_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        node_state: Tensor,
        edge_state: Tensor,
        adjacency: Tensor,
        source_index: Tensor,
        target_index: Tensor,
    ) -> tuple[Tensor, Tensor]:
        neighbor = torch.einsum("nm,bmh->bnh", adjacency, node_state)
        incident = torch.zeros_like(node_state)
        messages = self.edge_to_node(edge_state)
        incident.index_add_(1, source_index, messages)
        incident.index_add_(1, target_index, messages)
        node_delta = torch.nn.functional.silu(
            self.self_linear(node_state)
            + self.neighbor_linear(neighbor)
            + incident
        )
        node_state = self.node_norm(node_state + self.dropout(node_delta))

        source_state = node_state[:, source_index, :]
        target_state = node_state[:, target_index, :]
        edge_delta = self.edge_update(
            torch.cat([edge_state, source_state, target_state], dim=-1)
        )
        edge_state = self.edge_norm(edge_state + edge_delta)
        return node_state, edge_state


class GCNGRUBaseline(_HydraulicBaselineBase):
    """Recurrent graph-convolution baseline independent of the main architecture.

    GRUs encode node and edge histories, followed by normalized undirected graph
    propagation. This is intentionally distinct from the manuscript model's
    flattened-history directional message-passing design and acts as an
    established GCN-GRU style spatiotemporal comparator.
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
        graph_layers: int,
        dropout: float,
        output_stats: Mapping[str, tuple[float, float]],
    ) -> None:
        super().__init__(incidence=incidence, output_stats=output_stats)
        if graph_layers < 1:
            raise ValueError("graph_layers must be at least one")
        self.history_steps = int(history_steps)
        self.register_buffer("node_static", node_static.float().clone())
        self.register_buffer("edge_static", edge_static.float().clone())

        self.node_gru = nn.GRU(node_input_dim, hidden_dim, batch_first=True)
        self.edge_gru = nn.GRU(edge_input_dim, hidden_dim, batch_first=True)
        self.node_static_encoder = nn.Linear(int(node_static.shape[1]), hidden_dim)
        self.edge_static_encoder = nn.Linear(int(edge_static.shape[1]), hidden_dim)

        n_nodes, n_edges = incidence.shape
        edge_source = torch.empty(n_edges, dtype=torch.long)
        edge_target = torch.empty(n_edges, dtype=torch.long)
        adjacency = torch.eye(n_nodes, dtype=torch.float32)
        for edge in range(n_edges):
            source = torch.where(incidence[:, edge] < 0)[0]
            target = torch.where(incidence[:, edge] > 0)[0]
            if source.numel() != 1 or target.numel() != 1:
                raise ValueError("Each edge must have one source and one target")
            edge_source[edge] = source[0]
            edge_target[edge] = target[0]
            adjacency[source[0], target[0]] = 1.0
            adjacency[target[0], source[0]] = 1.0
        degree = adjacency.sum(dim=1).clamp_min(1.0)
        inv_sqrt = degree.rsqrt()
        adjacency = inv_sqrt[:, None] * adjacency * inv_sqrt[None, :]
        self.register_buffer("adjacency", adjacency)
        self.register_buffer("source_index", edge_source)
        self.register_buffer("target_index", edge_target)

        self.layers = nn.ModuleList(
            [_NormalizedGraphLayer(hidden_dim, dropout) for _ in range(graph_layers)]
        )
        self.node_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 3),
        )
        self.edge_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        node_history: Tensor,
        edge_history: Tensor,
        current_volume_physical: Tensor,
        delta_t: Tensor,
    ) -> HydraulicForecastOutput:
        batch, n_nodes, history, node_features = node_history.shape
        _, n_edges, edge_history_steps, edge_features = edge_history.shape
        if history != self.history_steps or edge_history_steps != self.history_steps:
            raise ValueError("history length does not match the baseline")

        node_sequence = node_history.reshape(batch * n_nodes, history, node_features)
        edge_sequence = edge_history.reshape(batch * n_edges, history, edge_features)
        _, node_hidden = self.node_gru(node_sequence)
        _, edge_hidden = self.edge_gru(edge_sequence)
        node_state = node_hidden[-1].reshape(batch, n_nodes, -1)
        edge_state = edge_hidden[-1].reshape(batch, n_edges, -1)
        node_state = node_state + self.node_static_encoder(self.node_static)[None, :, :]
        edge_state = edge_state + self.edge_static_encoder(self.edge_static)[None, :, :]

        for layer in self.layers:
            node_state, edge_state = layer(
                node_state,
                edge_state,
                self.adjacency,
                self.source_index,
                self.target_index,
            )

        node_output = self.node_head(node_state)
        edge_output = self.edge_head(edge_state)
        return self._make_output(
            depth_norm=node_output[..., 0],
            volume_norm=node_output[..., 1],
            source_norm=node_output[..., 2],
            flow_norm=edge_output[..., 0],
            current_volume_physical=current_volume_physical,
            delta_t=delta_t,
        )
