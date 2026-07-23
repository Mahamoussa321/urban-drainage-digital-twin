from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader

from urban_drainage_dt.graph.models import GraphForecastNetwork


def _rmse(error: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(error))))


def _mae(error: np.ndarray) -> float:
    return float(np.mean(np.abs(error)))


def _mass_residual(
    incidence: np.ndarray,
    volume: np.ndarray,
    flow: np.ndarray,
    source: np.ndarray,
    current_volume: np.ndarray,
    delta_t: np.ndarray,
) -> np.ndarray:
    internal = np.einsum("ne,be->bn", incidence, flow)
    return volume - current_volume - delta_t[:, None] * (internal + source)


def _denormalize(values: np.ndarray, stats: tuple[float, float]) -> np.ndarray:
    mean, std = stats
    return values * std + mean


@torch.no_grad()
def evaluate_graph_model(
    model: GraphForecastNetwork | None,
    loader: DataLoader,
    *,
    incidence: Tensor,
    output_stats: dict[str, tuple[float, float]],
    device: str,
    persistence: bool = False,
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """Evaluate a learned model or the physical persistence baseline."""
    torch_device = torch.device(device)
    if model is not None:
        model = model.to(torch_device)
        model.eval()

    collected: dict[str, list[np.ndarray]] = defaultdict(list)
    timestamps: list[str] = []

    for raw_batch in loader:
        batch = {
            key: value.to(torch_device) if isinstance(value, Tensor) else value
            for key, value in raw_batch.items()
        }
        if persistence:
            predicted = {
                "depth": batch["last_depth_physical"],
                "volume": batch["last_volume_physical"],
                "flow": batch["last_flow_physical"],
                "source": batch["last_source_physical"],
            }
        else:
            if model is None:
                raise ValueError("A model is required unless persistence=True")
            output = model(
                batch["node_history"],
                batch["edge_history"],
                batch["current_volume_physical"],
                batch["delta_t"],
            )
            predicted = {
                "depth": output.depth_physical,
                "volume": output.volume_physical,
                "flow": output.flow_physical,
                "source": output.source_physical,
            }

        targets = {
            "depth": torch.as_tensor(
                _denormalize(
                    batch["target_depth"].cpu().numpy(), output_stats["depth"]
                ),
                device=torch_device,
            ),
            "volume": torch.as_tensor(
                _denormalize(
                    batch["target_volume"].cpu().numpy(), output_stats["volume"]
                ),
                device=torch_device,
            ),
            "flow": torch.as_tensor(
                _denormalize(
                    batch["target_flow"].cpu().numpy(), output_stats["flow"]
                ),
                device=torch_device,
            ),
            "source": torch.as_tensor(
                _denormalize(
                    batch["target_source"].cpu().numpy(), output_stats["source"]
                ),
                device=torch_device,
            ),
        }

        for name in predicted:
            collected[f"pred_{name}"].append(predicted[name].detach().cpu().numpy())
            collected[f"true_{name}"].append(targets[name].detach().cpu().numpy())
        collected["current_volume"].append(
            batch["current_volume_physical"].cpu().numpy()
        )
        collected["delta_t"].append(batch["delta_t"].cpu().numpy())
        batch_timestamps = raw_batch["timestamp"]
        timestamps.extend([str(value) for value in batch_timestamps])

    arrays = {
        key: np.concatenate(values, axis=0) for key, values in collected.items()
    }
    arrays["timestamps"] = np.asarray(timestamps, dtype="U19")
    incidence_np = incidence.cpu().numpy()
    mass = _mass_residual(
        incidence_np,
        arrays["pred_volume"],
        arrays["pred_flow"],
        arrays["pred_source"],
        arrays["current_volume"],
        arrays["delta_t"],
    )
    arrays["mass_residual"] = mass

    metrics: dict[str, float] = {}
    for name in ["depth", "volume", "flow", "source"]:
        error = arrays[f"pred_{name}"] - arrays[f"true_{name}"]
        metrics[f"rmse_{name}"] = _rmse(error)
        metrics[f"mae_{name}"] = _mae(error)
    metrics["mass_residual_mean_abs"] = float(np.mean(np.abs(mass)))
    metrics["mass_residual_max_abs"] = float(np.max(np.abs(mass)))
    metrics["peak_depth_true"] = float(np.max(arrays["true_depth"]))
    metrics["peak_depth_predicted"] = float(np.max(arrays["pred_depth"]))
    metrics["peak_depth_absolute_error"] = abs(
        metrics["peak_depth_predicted"] - metrics["peak_depth_true"]
    )
    metrics["n_test_windows"] = int(arrays["true_depth"].shape[0])
    return metrics, arrays
