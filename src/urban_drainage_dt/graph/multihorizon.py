from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset


def _safe_scalar_stats(values: np.ndarray) -> tuple[float, float]:
    values = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(values)
    if not finite.any():
        return 0.0, 1.0
    mean = float(np.mean(values[finite]))
    std = float(np.std(values[finite]))
    if not np.isfinite(std) or std <= 1e-8:
        std = 1.0
    return mean, std


def _spread_indices(indices: np.ndarray, maximum: int | None) -> np.ndarray:
    indices = np.asarray(indices, dtype=np.int64)
    if maximum is None or maximum <= 0 or len(indices) <= maximum:
        return indices
    selected = np.linspace(0, len(indices) - 1, maximum).round().astype(np.int64)
    return indices[selected]


def _canonical_elapsed_seconds(
    raw_elapsed_seconds: np.ndarray,
    delta_t: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Build a monotone clock consistent with the stored integration steps.

    SWMM's final ``swmm_step()`` call returns zero elapsed days when the solver
    reports completion.  The corresponding hydraulic record and timestamp are
    valid, but legacy array files therefore contain a zero in the final raw
    elapsed-time entry.  The one-step pipeline already repairs the associated
    ``delta_t``.  Multi-horizon integration must use the same repaired steps,
    so this function reconstructs elapsed time from ``delta_t`` and reports how
    many raw increments disagreed with that canonical clock.
    """
    raw = np.asarray(raw_elapsed_seconds, dtype=np.float64)
    steps = np.asarray(delta_t, dtype=np.float64).copy()
    if raw.ndim != 1 or steps.ndim != 1 or len(raw) != len(steps):
        raise ValueError("elapsed_seconds and delta_t must be aligned 1-D arrays")
    if len(raw) < 2:
        raise ValueError("At least two elapsed-time records are required")

    valid_steps = np.isfinite(steps[1:]) & (steps[1:] > 0)
    if not valid_steps.any():
        raise ValueError("No positive integration steps are available")
    typical = float(np.median(steps[1:][valid_steps]))
    steps[~np.isfinite(steps) | (steps <= 0)] = typical

    canonical = np.empty_like(raw, dtype=np.float64)
    canonical[0] = 0.0
    canonical[1:] = np.cumsum(steps[1:], dtype=np.float64)

    raw_increments = np.diff(raw)
    canonical_increments = steps[1:]
    tolerance = np.maximum(1e-6, np.abs(canonical_increments) * 1e-6)
    mismatch = (
        ~np.isfinite(raw_increments)
        | (raw_increments <= 0)
        | (np.abs(raw_increments - canonical_increments) > tolerance)
    )
    return canonical, int(np.count_nonzero(mismatch))


def _interval_average(
    values: np.ndarray,
    delta_t: np.ndarray,
    anchors: np.ndarray,
    targets: np.ndarray,
    total_delta_t: np.ndarray,
) -> np.ndarray:
    """Return time-weighted averages over (anchor, target]."""
    weighted = values.astype(np.float64) * delta_t[:, None].astype(np.float64)
    cumulative = np.empty((len(values) + 1, values.shape[1]), dtype=np.float64)
    cumulative[0] = 0.0
    np.cumsum(weighted, axis=0, dtype=np.float64, out=cumulative[1:])
    integral = cumulative[targets + 1] - cumulative[anchors + 1]
    average = integral / np.maximum(total_delta_t[:, None], 1e-12)
    return average.astype(np.float32)


@dataclass(frozen=True)
class HorizonSplit:
    targets: np.ndarray
    anchors: np.ndarray
    total_delta_t: np.ndarray
    target_depth: np.ndarray
    target_volume: np.ndarray
    target_flow_average: np.ndarray
    target_source_average: np.ndarray
    target_overflow: np.ndarray


class MultiHorizonGraphStore:
    """Shared fixed-graph arrays for direct multi-horizon forecasting.

    For a lead of ``h`` hydraulic records, the history ends at anchor ``a`` and
    the endpoint target is ``t = a + h``. Link flow and external source targets
    are interval averages over ``(a, t]``. Therefore the exact constraint is

        v_t = v_a + DeltaT * (B q_bar_(a,t] + s_bar_(a,t]).

    This is the integrated conservation law and remains valid at every direct
    forecast horizon used by the publication-strengthening experiments.
    """

    def __init__(
        self,
        data_file: Path,
        *,
        history_steps: int,
        horizon_steps: int,
        node_input_features: list[str],
        max_windows_per_split: Mapping[str, int | None] | None = None,
    ) -> None:
        if history_steps < 2:
            raise ValueError("history_steps must be at least two")
        if horizon_steps < 1:
            raise ValueError("horizon_steps must be at least one")

        arrays = np.load(data_file, allow_pickle=False)
        self.data_file = Path(data_file)
        self.history_steps = int(history_steps)
        self.horizon_steps = int(horizon_steps)

        self.node_values = arrays["node_values"].astype(np.float32)
        self.edge_values = arrays["edge_values"].astype(np.float32)
        self.depth = arrays["depth"].astype(np.float32)
        self.volume = arrays["volume"].astype(np.float32)
        self.flow = arrays["flow"].astype(np.float32)
        self.source = arrays["source"].astype(np.float32)
        self.delta_t = arrays["delta_t"].astype(np.float64)
        raw_elapsed_seconds = arrays["elapsed_seconds"].astype(np.float64)
        (
            self.elapsed_seconds,
            self.elapsed_clock_repair_count,
        ) = _canonical_elapsed_seconds(raw_elapsed_seconds, self.delta_t)
        self.timestamps = arrays["timestamps"]

        self.incidence = torch.from_numpy(arrays["incidence"].astype(np.float32))
        self.node_static = torch.from_numpy(arrays["node_static"].astype(np.float32))
        self.edge_static = torch.from_numpy(arrays["edge_static"].astype(np.float32))
        self.node_mean = arrays["node_mean"].astype(np.float32)
        self.node_std = arrays["node_std"].astype(np.float32)
        self.edge_mean = arrays["edge_mean"].astype(np.float32)
        self.edge_std = arrays["edge_std"].astype(np.float32)

        if len(node_input_features) != self.node_values.shape[2]:
            raise ValueError(
                "node_input_features length does not match graph_model_data.npz: "
                f"{len(node_input_features)} != {self.node_values.shape[2]}"
            )
        self.node_input_features = list(node_input_features)
        self.overflow_index = (
            self.node_input_features.index("overflow")
            if "overflow" in self.node_input_features
            else None
        )

        limits = dict(max_windows_per_split or {})
        self.splits: dict[str, HorizonSplit] = {}
        for split in ["train", "validation", "calibration", "test"]:
            base_targets = arrays[f"{split}_indices"].astype(np.int64)
            anchors = base_targets - self.horizon_steps
            valid = anchors - self.history_steps + 1 >= 0
            targets = base_targets[valid]
            targets = _spread_indices(targets, limits.get(split))
            anchors = targets - self.horizon_steps
            if len(targets) == 0:
                raise ValueError(
                    f"No valid {split} windows for horizon={self.horizon_steps}"
                )

            total_delta_t = self.elapsed_seconds[targets] - self.elapsed_seconds[anchors]
            if np.any(~np.isfinite(total_delta_t)) or np.any(total_delta_t <= 0):
                raise ValueError(f"Invalid elapsed time in {split} horizon windows")

            target_flow_average = _interval_average(
                self.flow,
                self.delta_t,
                anchors,
                targets,
                total_delta_t,
            )
            target_source_average = _interval_average(
                self.source,
                self.delta_t,
                anchors,
                targets,
                total_delta_t,
            )
            if self.overflow_index is None:
                target_overflow = np.zeros_like(self.depth[targets], dtype=np.float32)
            else:
                target_overflow = self.node_values[
                    targets, :, self.overflow_index
                ].astype(np.float32)

            self.splits[split] = HorizonSplit(
                targets=targets,
                anchors=anchors,
                total_delta_t=total_delta_t.astype(np.float32),
                target_depth=self.depth[targets].astype(np.float32),
                target_volume=self.volume[targets].astype(np.float32),
                target_flow_average=target_flow_average,
                target_source_average=target_source_average,
                target_overflow=target_overflow,
            )

        train = self.splits["train"]
        self.output_stats = {
            "depth": _safe_scalar_stats(train.target_depth),
            "volume": _safe_scalar_stats(train.target_volume),
            "flow": _safe_scalar_stats(train.target_flow_average),
            "source": _safe_scalar_stats(train.target_source_average),
        }

    def split_sizes(self) -> dict[str, int]:
        return {name: int(len(split.targets)) for name, split in self.splits.items()}

    def split_time_ranges(self) -> dict[str, dict[str, str]]:
        return {
            name: {
                "first": str(self.timestamps[split.targets[0]]),
                "last": str(self.timestamps[split.targets[-1]]),
            }
            for name, split in self.splits.items()
        }

    def integrated_target_residual(self, split: str) -> np.ndarray:
        values = self.splits[split]
        incidence = self.incidence.numpy()
        internal = np.einsum("ne,be->bn", incidence, values.target_flow_average)
        current = self.volume[values.anchors]
        return values.target_volume - current - values.total_delta_t[:, None] * (
            internal + values.target_source_average
        )


class MultiHorizonGraphDataset(Dataset):
    """Dataset view over one split of a :class:`MultiHorizonGraphStore`."""

    def __init__(self, store: MultiHorizonGraphStore, *, split: str) -> None:
        super().__init__()
        if split not in store.splits:
            raise KeyError(f"Unknown split {split!r}")
        self.store = store
        self.split = split
        self.values = store.splits[split]

        self.node_values = store.node_values
        self.edge_values = store.edge_values
        self.incidence = store.incidence
        self.node_static = store.node_static
        self.edge_static = store.edge_static
        self.output_stats = store.output_stats

    def __len__(self) -> int:
        return int(len(self.values.targets))

    def _normalize_output(self, name: str, values: np.ndarray) -> np.ndarray:
        mean, std = self.output_stats[name]
        return ((values - mean) / std).astype(np.float32)

    def __getitem__(self, item: int) -> dict[str, Tensor | str]:
        target = int(self.values.targets[item])
        anchor = int(self.values.anchors[item])
        start = anchor - self.store.history_steps + 1
        stop = anchor + 1

        node_history = (
            self.store.node_values[start:stop]
            - self.store.node_mean[None, None, :]
        ) / self.store.node_std[None, None, :]
        edge_history = (
            self.store.edge_values[start:stop]
            - self.store.edge_mean[None, None, :]
        ) / self.store.edge_std[None, None, :]
        node_history = np.transpose(node_history, (1, 0, 2))
        edge_history = np.transpose(edge_history, (1, 0, 2))

        return {
            "node_history": torch.from_numpy(node_history.astype(np.float32)),
            "edge_history": torch.from_numpy(edge_history.astype(np.float32)),
            "target_depth": torch.from_numpy(
                self._normalize_output("depth", self.values.target_depth[item])
            ),
            "target_volume": torch.from_numpy(
                self._normalize_output("volume", self.values.target_volume[item])
            ),
            "target_flow": torch.from_numpy(
                self._normalize_output(
                    "flow", self.values.target_flow_average[item]
                )
            ),
            "target_source": torch.from_numpy(
                self._normalize_output(
                    "source", self.values.target_source_average[item]
                )
            ),
            "current_volume_physical": torch.from_numpy(
                self.store.volume[anchor].astype(np.float32)
            ),
            "current_depth_physical": torch.from_numpy(
                self.store.depth[anchor].astype(np.float32)
            ),
            "last_depth_physical": torch.from_numpy(
                self.store.depth[anchor].astype(np.float32)
            ),
            "last_volume_physical": torch.from_numpy(
                self.store.volume[anchor].astype(np.float32)
            ),
            "last_flow_physical": torch.from_numpy(
                self.store.flow[anchor].astype(np.float32)
            ),
            "last_source_physical": torch.from_numpy(
                self.store.source[anchor].astype(np.float32)
            ),
            "target_overflow_physical": torch.from_numpy(
                self.values.target_overflow[item].astype(np.float32)
            ),
            "delta_t": torch.tensor(
                self.values.total_delta_t[item], dtype=torch.float32
            ),
            "target_index": torch.tensor(target, dtype=torch.long),
            "anchor_index": torch.tensor(anchor, dtype=torch.long),
            "horizon_steps": torch.tensor(
                self.store.horizon_steps, dtype=torch.long
            ),
            "timestamp": str(self.store.timestamps[target]),
            "anchor_timestamp": str(self.store.timestamps[anchor]),
        }
