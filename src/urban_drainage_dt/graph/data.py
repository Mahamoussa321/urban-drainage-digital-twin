from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import torch
from torch import Tensor
from torch.utils.data import Dataset


@dataclass(frozen=True)
class PreparedGraphData:
    output_file: Path
    manifest_file: Path
    manifest: dict[str, Any]


def _feature_indices(all_names: list[str], selected: list[str]) -> list[int]:
    mapping = {name: index for index, name in enumerate(all_names)}
    missing = [name for name in selected if name not in mapping]
    if missing:
        raise KeyError(f"Missing features: {missing}; available={all_names}")
    return [mapping[name] for name in selected]


def _safe_mean_std(values: np.ndarray, axis: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    mean = np.nanmean(values, axis=axis)
    std = np.nanstd(values, axis=axis)
    std = np.where(np.isfinite(std) & (std > 1e-8), std, 1.0)
    mean = np.where(np.isfinite(mean), mean, 0.0)
    return mean.astype(np.float32), std.astype(np.float32)


def _one_hot(values: Iterable[str]) -> tuple[np.ndarray, list[str]]:
    items = [str(value) for value in values]
    categories = sorted(set(items))
    lookup = {category: index for index, category in enumerate(categories)}
    output = np.zeros((len(items), len(categories)), dtype=np.float32)
    for row, item in enumerate(items):
        output[row, lookup[item]] = 1.0
    return output, categories


def _numeric_static(frame: pd.DataFrame, columns: list[str]) -> np.ndarray:
    available = [column for column in columns if column in frame.columns]
    if not available:
        return np.zeros((len(frame), 0), dtype=np.float32)
    values = frame[available].apply(pd.to_numeric, errors="coerce").to_numpy(np.float32)
    for column in range(values.shape[1]):
        finite = np.isfinite(values[:, column])
        fill = float(np.nanmedian(values[:, column])) if finite.any() else 0.0
        values[~finite, column] = fill
        mean = float(values[:, column].mean())
        std = float(values[:, column].std())
        if std < 1e-8:
            std = 1.0
        values[:, column] = (values[:, column] - mean) / std
    return values


def _build_static_features(
    node_frame: pd.DataFrame,
    edge_frame: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    node_frame = node_frame.sort_values("node_index").reset_index(drop=True)
    edge_frame = edge_frame.sort_values("link_index").reset_index(drop=True)

    node_numeric_columns = [
        "invert_elevation",
        "full_depth",
        "surcharge_depth",
        "ponded_area",
        "x",
        "y",
    ]
    edge_numeric_columns = [
        "direction",
        "inlet_offset",
        "outlet_offset",
        "flow_limit",
    ]
    node_numeric = _numeric_static(node_frame, node_numeric_columns)
    edge_numeric = _numeric_static(edge_frame, edge_numeric_columns)
    node_type, node_categories = _one_hot(node_frame["node_type"].astype(str))
    edge_type, edge_categories = _one_hot(edge_frame["link_type"].astype(str))

    node_static = np.concatenate([node_numeric, node_type], axis=1).astype(np.float32)
    edge_static = np.concatenate([edge_numeric, edge_type], axis=1).astype(np.float32)
    metadata = {
        "node_numeric_columns": [
            column for column in node_numeric_columns if column in node_frame.columns
        ],
        "edge_numeric_columns": [
            column for column in edge_numeric_columns if column in edge_frame.columns
        ],
        "node_type_categories": node_categories,
        "edge_type_categories": edge_categories,
    }
    return node_static, edge_static, metadata


def prepare_graph_model_data(
    arrays_file: Path,
    node_metadata_file: Path,
    edge_metadata_file: Path,
    *,
    output_dir: Path,
    history_steps: int,
    node_input_features: list[str],
    edge_input_features: list[str],
    train_fraction: float,
    validation_fraction: float,
    calibration_fraction: float,
    purge_steps: int = 0,
    max_windows: int | None = None,
    seed: int = 20260721,
) -> PreparedGraphData:
    """Prepare normalized fixed-graph forecast data without materializing windows."""
    if history_steps < 2:
        raise ValueError("history_steps must be at least two")
    fractions_sum = train_fraction + validation_fraction + calibration_fraction
    if not (0 < train_fraction < 1 and 0 < fractions_sum < 1):
        raise ValueError("split fractions are invalid")

    arrays = np.load(arrays_file, allow_pickle=False)
    timestamps = arrays["timestamps"]
    elapsed_seconds = arrays["elapsed_seconds"].astype(np.float64)
    node_values_all = arrays["node_values"].astype(np.float32)
    edge_values_all = arrays["link_values"].astype(np.float32)
    node_names = [str(value) for value in arrays["node_feature_names"]]
    edge_names = [str(value) for value in arrays["link_feature_names"]]
    node_ids = arrays["node_ids"]
    edge_ids = arrays["link_ids"]

    node_indices = _feature_indices(node_names, node_input_features)
    edge_indices = _feature_indices(edge_names, edge_input_features)
    depth_index = _feature_indices(node_names, ["depth"])[0]
    volume_index = _feature_indices(node_names, ["volume"])[0]
    flow_index = _feature_indices(edge_names, ["flow"])[0]

    node_values = node_values_all[:, :, node_indices]
    edge_values = edge_values_all[:, :, edge_indices]
    depth = node_values_all[:, :, depth_index]
    volume = node_values_all[:, :, volume_index]
    flow = edge_values_all[:, :, flow_index]

    node_frame = pd.read_csv(node_metadata_file).sort_values("node_index")
    edge_frame = pd.read_csv(edge_metadata_file).sort_values("link_index")
    n_nodes = len(node_frame)
    n_edges = len(edge_frame)
    if node_values.shape[1] != n_nodes or edge_values.shape[1] != n_edges:
        raise ValueError("time-series dimensions do not match graph metadata")

    incidence = np.zeros((n_nodes, n_edges), dtype=np.float32)
    for row in edge_frame.itertuples(index=False):
        source = int(row.source_node_index)
        target = int(row.target_node_index)
        edge = int(row.link_index)
        incidence[source, edge] = -1.0
        incidence[target, edge] = 1.0

    delta_t = np.diff(elapsed_seconds, prepend=np.nan)
    if len(delta_t) > 1:
        typical_dt = float(np.nanmedian(delta_t[1:]))
    else:
        raise ValueError("At least two hydraulic records are required")
    delta_t[0] = typical_dt
    invalid_dt = ~np.isfinite(delta_t) | (delta_t <= 0)
    delta_t[invalid_dt] = typical_dt

    # Net external source closes v_next = v_current + dt(Bq_next + source_next).
    net_internal = np.einsum("ne,te->tn", incidence, flow)
    source = np.empty_like(volume, dtype=np.float32)
    source[0] = 0.0
    source[1:] = (
        (volume[1:] - volume[:-1]) / delta_t[1:, None]
        - net_internal[1:]
    ).astype(np.float32)

    first_target = history_steps
    candidate_indices = np.arange(first_target, len(timestamps), dtype=np.int64)
    n_candidates = len(candidate_indices)
    train_end = first_target + int(n_candidates * train_fraction)
    validation_end = train_end + int(n_candidates * validation_fraction)
    calibration_end = validation_end + int(n_candidates * calibration_fraction)

    split_ranges = {
        "train": (first_target, train_end),
        "validation": (train_end + purge_steps, validation_end),
        "calibration": (validation_end + purge_steps, calibration_end),
        "test": (calibration_end + purge_steps, len(timestamps)),
    }
    split_indices: dict[str, np.ndarray] = {}
    rng = np.random.default_rng(seed)
    for split_name, (start, stop) in split_ranges.items():
        index = np.arange(max(first_target, start), max(first_target, stop), dtype=np.int64)
        if max_windows is not None and len(index) > max_windows:
            # Preserve chronology after a reproducible spread across the interval.
            selected = np.linspace(0, len(index) - 1, max_windows).round().astype(int)
            index = index[selected]
        split_indices[split_name] = index

    if min(len(index) for index in split_indices.values()) < 1:
        raise ValueError(f"At least one split is empty: {split_indices}")

    train_targets = split_indices["train"]
    train_time_start = max(0, int(train_targets.min()) - history_steps)
    train_time_stop = int(train_targets.max()) + 1

    node_mean, node_std = _safe_mean_std(
        node_values[train_time_start:train_time_stop], axis=(0, 1)
    )
    edge_mean, edge_std = _safe_mean_std(
        edge_values[train_time_start:train_time_stop], axis=(0, 1)
    )
    depth_mean, depth_std = _safe_mean_std(depth[train_targets], axis=(0, 1))
    volume_mean, volume_std = _safe_mean_std(volume[train_targets], axis=(0, 1))
    flow_mean, flow_std = _safe_mean_std(flow[train_targets], axis=(0, 1))
    source_mean, source_std = _safe_mean_std(source[train_targets], axis=(0, 1))

    node_static, edge_static, static_metadata = _build_static_features(
        node_frame, edge_frame
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "graph_model_data.npz"
    np.savez_compressed(
        output_file,
        timestamps=timestamps,
        elapsed_seconds=elapsed_seconds,
        delta_t=delta_t.astype(np.float32),
        node_values=node_values,
        edge_values=edge_values,
        depth=depth.astype(np.float32),
        volume=volume.astype(np.float32),
        flow=flow.astype(np.float32),
        source=source.astype(np.float32),
        incidence=incidence,
        node_static=node_static,
        edge_static=edge_static,
        node_ids=node_ids,
        edge_ids=edge_ids,
        node_mean=node_mean,
        node_std=node_std,
        edge_mean=edge_mean,
        edge_std=edge_std,
        depth_mean=np.asarray(depth_mean),
        depth_std=np.asarray(depth_std),
        volume_mean=np.asarray(volume_mean),
        volume_std=np.asarray(volume_std),
        flow_mean=np.asarray(flow_mean),
        flow_std=np.asarray(flow_std),
        source_mean=np.asarray(source_mean),
        source_std=np.asarray(source_std),
        train_indices=split_indices["train"],
        validation_indices=split_indices["validation"],
        calibration_indices=split_indices["calibration"],
        test_indices=split_indices["test"],
    )

    manifest = {
        "status": "prepared",
        "arrays_file": str(arrays_file),
        "output_file": str(output_file),
        "history_steps": history_steps,
        "n_records": int(len(timestamps)),
        "n_nodes": int(n_nodes),
        "n_edges": int(n_edges),
        "node_input_features": node_input_features,
        "edge_input_features": edge_input_features,
        "typical_delta_t_seconds": typical_dt,
        "splits": {name: int(len(index)) for name, index in split_indices.items()},
        "split_time_ranges": {
            name: {
                "first": str(timestamps[index[0]]),
                "last": str(timestamps[index[-1]]),
            }
            for name, index in split_indices.items()
        },
        "static_features": static_metadata,
        "source_definition": "(v_t-v_{t-1})/dt - B q_t",
    }
    manifest_file = output_dir / "graph_dataset_manifest.json"
    manifest_file.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return PreparedGraphData(output_file, manifest_file, manifest)


class HydraulicGraphDataset(Dataset):
    """On-demand sliding windows for a fixed hydraulic graph."""

    def __init__(
        self,
        data_file: Path,
        *,
        split: str,
        history_steps: int,
    ) -> None:
        super().__init__()
        arrays = np.load(data_file, allow_pickle=False)
        index_name = f"{split}_indices"
        if index_name not in arrays:
            raise KeyError(f"Unknown split {split!r}")
        self.target_indices = arrays[index_name].astype(np.int64)
        self.history_steps = int(history_steps)

        self.node_values = arrays["node_values"].astype(np.float32)
        self.edge_values = arrays["edge_values"].astype(np.float32)
        self.depth = arrays["depth"].astype(np.float32)
        self.volume = arrays["volume"].astype(np.float32)
        self.flow = arrays["flow"].astype(np.float32)
        self.source = arrays["source"].astype(np.float32)
        self.delta_t = arrays["delta_t"].astype(np.float32)
        self.timestamps = arrays["timestamps"]

        self.incidence = torch.from_numpy(arrays["incidence"].astype(np.float32))
        self.node_static = torch.from_numpy(arrays["node_static"].astype(np.float32))
        self.edge_static = torch.from_numpy(arrays["edge_static"].astype(np.float32))

        self.node_mean = arrays["node_mean"].astype(np.float32)
        self.node_std = arrays["node_std"].astype(np.float32)
        self.edge_mean = arrays["edge_mean"].astype(np.float32)
        self.edge_std = arrays["edge_std"].astype(np.float32)

        self.output_stats = {
            "depth": (
                float(np.asarray(arrays["depth_mean"]).reshape(-1)[0]),
                float(np.asarray(arrays["depth_std"]).reshape(-1)[0]),
            ),
            "volume": (
                float(np.asarray(arrays["volume_mean"]).reshape(-1)[0]),
                float(np.asarray(arrays["volume_std"]).reshape(-1)[0]),
            ),
            "flow": (
                float(np.asarray(arrays["flow_mean"]).reshape(-1)[0]),
                float(np.asarray(arrays["flow_std"]).reshape(-1)[0]),
            ),
            "source": (
                float(np.asarray(arrays["source_mean"]).reshape(-1)[0]),
                float(np.asarray(arrays["source_std"]).reshape(-1)[0]),
            ),
        }

    def __len__(self) -> int:
        return int(len(self.target_indices))

    def _normalize_output(self, name: str, values: np.ndarray) -> np.ndarray:
        mean, std = self.output_stats[name]
        return ((values - mean) / std).astype(np.float32)

    def __getitem__(self, item: int) -> dict[str, Tensor | str]:
        target_index = int(self.target_indices[item])
        start = target_index - self.history_steps
        node_history = (
            self.node_values[start:target_index] - self.node_mean[None, None, :]
        ) / self.node_std[None, None, :]
        edge_history = (
            self.edge_values[start:target_index] - self.edge_mean[None, None, :]
        ) / self.edge_std[None, None, :]

        # Arrange as nodes/edges first, then history, then features.
        node_history = np.transpose(node_history, (1, 0, 2))
        edge_history = np.transpose(edge_history, (1, 0, 2))

        previous_source_index = max(0, target_index - 1)
        return {
            "node_history": torch.from_numpy(node_history.astype(np.float32)),
            "edge_history": torch.from_numpy(edge_history.astype(np.float32)),
            "target_depth": torch.from_numpy(
                self._normalize_output("depth", self.depth[target_index])
            ),
            "target_volume": torch.from_numpy(
                self._normalize_output("volume", self.volume[target_index])
            ),
            "target_flow": torch.from_numpy(
                self._normalize_output("flow", self.flow[target_index])
            ),
            "target_source": torch.from_numpy(
                self._normalize_output("source", self.source[target_index])
            ),
            "current_volume_physical": torch.from_numpy(
                self.volume[target_index - 1].astype(np.float32)
            ),
            "last_depth_physical": torch.from_numpy(
                self.depth[target_index - 1].astype(np.float32)
            ),
            "last_volume_physical": torch.from_numpy(
                self.volume[target_index - 1].astype(np.float32)
            ),
            "last_flow_physical": torch.from_numpy(
                self.flow[target_index - 1].astype(np.float32)
            ),
            "last_source_physical": torch.from_numpy(
                self.source[previous_source_index].astype(np.float32)
            ),
            "delta_t": torch.tensor(self.delta_t[target_index], dtype=torch.float32),
            "target_index": torch.tensor(target_index, dtype=torch.long),
            "timestamp": str(self.timestamps[target_index]),
        }
