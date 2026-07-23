from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import time
from typing import Any, Iterable

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader

from urban_drainage_dt.graph.models import GraphForecastNetwork


def _rmse(error: np.ndarray) -> float:
    values = np.asarray(error, dtype=np.float64)
    if values.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean(np.square(values))))


def _mae(error: np.ndarray) -> float:
    values = np.asarray(error, dtype=np.float64)
    if values.size == 0:
        return float("nan")
    return float(np.mean(np.abs(values)))


def _denormalize(values: np.ndarray, stats: tuple[float, float]) -> np.ndarray:
    mean, std = stats
    return values * std + mean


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


def metrics_from_arrays(
    arrays: dict[str, np.ndarray],
    *,
    incidence: np.ndarray,
) -> dict[str, float]:
    mass = _mass_residual(
        incidence,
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
    return metrics


@torch.no_grad()
def evaluate_model_extended(
    model: GraphForecastNetwork | None,
    loader: DataLoader,
    *,
    incidence: Tensor,
    output_stats: dict[str, tuple[float, float]],
    device: str,
    persistence: bool = False,
) -> tuple[dict[str, float], dict[str, np.ndarray], dict[str, float]]:
    """Evaluate one direct-horizon model and retain event-analysis arrays."""
    torch_device = torch.device(device)
    if model is not None:
        model = model.to(torch_device)
        model.eval()

    collected: dict[str, list[np.ndarray]] = defaultdict(list)
    timestamps: list[str] = []
    anchor_timestamps: list[str] = []
    started = time.perf_counter()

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
            name: torch.as_tensor(
                _denormalize(batch[f"target_{name}"].cpu().numpy(), output_stats[name]),
                device=torch_device,
            )
            for name in ["depth", "volume", "flow", "source"]
        }
        for name in predicted:
            collected[f"pred_{name}"].append(predicted[name].detach().cpu().numpy())
            collected[f"true_{name}"].append(targets[name].detach().cpu().numpy())

        for key in [
            "current_volume_physical",
            "current_depth_physical",
            "target_overflow_physical",
            "delta_t",
            "target_index",
            "anchor_index",
        ]:
            collected_key = {
                "current_volume_physical": "current_volume",
                "current_depth_physical": "current_depth",
                "target_overflow_physical": "true_overflow",
            }.get(key, key)
            collected[collected_key].append(batch[key].detach().cpu().numpy())

        timestamps.extend([str(value) for value in raw_batch["timestamp"]])
        anchor_timestamps.extend(
            [str(value) for value in raw_batch["anchor_timestamp"]]
        )

    elapsed = time.perf_counter() - started
    arrays = {
        key: np.concatenate(values, axis=0) for key, values in collected.items()
    }
    arrays["timestamps"] = np.asarray(timestamps, dtype="U19")
    arrays["anchor_timestamps"] = np.asarray(anchor_timestamps, dtype="U19")
    incidence_np = incidence.detach().cpu().numpy()
    metrics = metrics_from_arrays(arrays, incidence=incidence_np)
    runtime = {
        "inference_elapsed_seconds": float(elapsed),
        "n_windows": int(len(timestamps)),
        "windows_per_second": float(len(timestamps) / max(elapsed, 1e-12)),
    }
    return metrics, arrays, runtime


def exact_project_numpy(
    *,
    volume: np.ndarray,
    flow: np.ndarray,
    source: np.ndarray,
    current_volume: np.ndarray,
    delta_t: np.ndarray,
    incidence: np.ndarray,
    output_stats: dict[str, tuple[float, float]],
    batch_size: int = 1024,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Weighted exact projection used for the post-hoc projection ablation."""
    volume = np.asarray(volume, dtype=np.float64)
    flow = np.asarray(flow, dtype=np.float64)
    source = np.asarray(source, dtype=np.float64)
    current_volume = np.asarray(current_volume, dtype=np.float64)
    delta_t = np.asarray(delta_t, dtype=np.float64).reshape(-1)
    incidence = np.asarray(incidence, dtype=np.float64)
    n_samples = volume.shape[0]
    n_nodes, n_edges = incidence.shape

    inv_weight = np.concatenate(
        [
            np.repeat(output_stats["volume"][1] ** 2, n_nodes),
            np.repeat(output_stats["flow"][1] ** 2, n_edges),
            np.repeat(output_stats["source"][1] ** 2, n_nodes),
        ]
    ).astype(np.float64)

    projected_volume = np.empty_like(volume)
    projected_flow = np.empty_like(flow)
    projected_source = np.empty_like(source)
    identity = np.eye(n_nodes, dtype=np.float64)
    started = time.perf_counter()

    for start in range(0, n_samples, batch_size):
        stop = min(start + batch_size, n_samples)
        size = stop - start
        dt = delta_t[start:stop]
        a = np.concatenate(
            [
                np.broadcast_to(identity, (size, n_nodes, n_nodes)),
                -dt[:, None, None]
                * np.broadcast_to(incidence, (size, n_nodes, n_edges)),
                -dt[:, None, None]
                * np.broadcast_to(identity, (size, n_nodes, n_nodes)),
            ],
            axis=2,
        )
        z_raw = np.concatenate(
            [volume[start:stop], flow[start:stop], source[start:stop]], axis=1
        )
        winv_at = inv_weight[None, :, None] * np.swapaxes(a, 1, 2)
        schur = np.matmul(a, winv_at)
        residual = np.matmul(a, z_raw[..., None]) - current_volume[start:stop, :, None]
        dual = np.linalg.solve(schur, residual)
        correction = np.matmul(winv_at, dual)[..., 0]
        projected = z_raw - correction
        projected_volume[start:stop] = projected[:, :n_nodes]
        projected_flow[start:stop] = projected[:, n_nodes : n_nodes + n_edges]
        projected_source[start:stop] = projected[:, n_nodes + n_edges :]

    elapsed = time.perf_counter() - started
    return (
        projected_volume.astype(np.float32),
        projected_flow.astype(np.float32),
        projected_source.astype(np.float32),
        float(elapsed),
    )


def posthoc_project_arrays(
    arrays: dict[str, np.ndarray],
    *,
    incidence: np.ndarray,
    output_stats: dict[str, tuple[float, float]],
) -> tuple[dict[str, np.ndarray], float]:
    result = {key: np.array(value, copy=True) for key, value in arrays.items()}
    volume, flow, source, elapsed = exact_project_numpy(
        volume=arrays["pred_volume"],
        flow=arrays["pred_flow"],
        source=arrays["pred_source"],
        current_volume=arrays["current_volume"],
        delta_t=arrays["delta_t"],
        incidence=incidence,
        output_stats=output_stats,
    )
    result["pred_volume"] = volume
    result["pred_flow"] = flow
    result["pred_source"] = source
    result["mass_residual"] = _mass_residual(
        incidence,
        volume,
        flow,
        source,
        result["current_volume"],
        result["delta_t"],
    )
    return result, elapsed


def _classification_metrics(true: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    true = np.asarray(true, dtype=bool)
    predicted = np.asarray(predicted, dtype=bool)
    tp = int(np.sum(true & predicted))
    fp = int(np.sum(~true & predicted))
    fn = int(np.sum(true & ~predicted))
    tn = int(np.sum(~true & ~predicted))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    specificity = tn / max(tn + fp, 1)
    return {
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "true_negative": tn,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "specificity": float(specificity),
        "prevalence": float(np.mean(true)),
    }


def _masked_error_row(
    *,
    model: str,
    condition: str,
    variable: str,
    predicted: np.ndarray,
    truth: np.ndarray,
    mask: np.ndarray,
) -> dict[str, float | str | int]:
    mask = np.asarray(mask, dtype=bool)
    error = np.asarray(predicted)[mask] - np.asarray(truth)[mask]
    return {
        "model": model,
        "condition": condition,
        "variable": variable,
        "rmse": _rmse(error),
        "mae": _mae(error),
        "n_values": int(error.size),
    }


def _merge_event_mask(mask: np.ndarray, *, max_gap: int = 6) -> list[tuple[int, int]]:
    mask = np.asarray(mask, dtype=bool).copy()
    true_indices = np.flatnonzero(mask)
    if len(true_indices) == 0:
        return []
    for left, right in zip(true_indices[:-1], true_indices[1:]):
        if 1 < right - left <= max_gap + 1:
            mask[left : right + 1] = True
    indices = np.flatnonzero(mask)
    starts = [int(indices[0])]
    stops: list[int] = []
    for previous, current in zip(indices[:-1], indices[1:]):
        if current != previous + 1:
            stops.append(int(previous + 1))
            starts.append(int(current))
    stops.append(int(indices[-1] + 1))
    return list(zip(starts, stops))


@dataclass(frozen=True)
class ConditionDefinitions:
    extreme_depth_threshold: np.ndarray
    rapid_rise_threshold: np.ndarray
    high_flow_threshold: np.ndarray
    network_event_threshold: float


def condition_definitions(calibration_arrays: dict[str, np.ndarray]) -> ConditionDefinitions:
    rise = calibration_arrays["true_depth"] - calibration_arrays["current_depth"]
    return ConditionDefinitions(
        extreme_depth_threshold=np.quantile(
            calibration_arrays["true_depth"], 0.90, axis=0, method="higher"
        ),
        rapid_rise_threshold=np.maximum(
            np.quantile(rise, 0.90, axis=0, method="higher"), 0.0
        ),
        high_flow_threshold=np.quantile(
            np.abs(calibration_arrays["true_flow"]),
            0.90,
            axis=0,
            method="higher",
        ),
        network_event_threshold=float(
            np.quantile(
                np.max(calibration_arrays["true_depth"], axis=1),
                0.90,
                method="higher",
            )
        ),
    )


def event_and_condition_analysis(
    *,
    model: str,
    arrays: dict[str, np.ndarray],
    definitions: ConditionDefinitions,
    full_depth: np.ndarray,
    interval_minutes: float,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    true_depth = arrays["true_depth"]
    predicted_depth = arrays["pred_depth"]
    rise = true_depth - arrays["current_depth"]
    full_depth = np.asarray(full_depth, dtype=np.float64).reshape(1, -1)
    valid_depth = np.isfinite(full_depth) & (full_depth > 0)

    masks = {
        "all": np.ones_like(true_depth, dtype=bool),
        "extreme_depth_q90": true_depth >= definitions.extreme_depth_threshold[None, :],
        "rising_limb": rise > 0,
        "rapid_rise_q90": rise >= definitions.rapid_rise_threshold[None, :],
        "observed_overflow": arrays["true_overflow"] > 1e-8,
        "surcharge": valid_depth & (true_depth >= full_depth),
    }
    rows: list[dict[str, Any]] = []
    for condition, mask in masks.items():
        rows.append(
            _masked_error_row(
                model=model,
                condition=condition,
                variable="depth",
                predicted=predicted_depth,
                truth=true_depth,
                mask=mask,
            )
        )
        rows.append(
            _masked_error_row(
                model=model,
                condition=condition,
                variable="volume",
                predicted=arrays["pred_volume"],
                truth=arrays["true_volume"],
                mask=mask,
            )
        )

    high_flow = np.abs(arrays["true_flow"]) >= definitions.high_flow_threshold[None, :]
    rows.append(
        _masked_error_row(
            model=model,
            condition="high_flow_q90",
            variable="flow",
            predicted=arrays["pred_flow"],
            truth=arrays["true_flow"],
            mask=high_flow,
        )
    )

    true_surcharge = valid_depth & (true_depth >= full_depth)
    predicted_surcharge = valid_depth & (predicted_depth >= full_depth)
    classification = _classification_metrics(true_surcharge, predicted_surcharge)
    classification["model"] = model

    network_max_true = np.max(true_depth, axis=1)
    network_max_predicted = np.max(predicted_depth, axis=1)
    time_event_mask = (
        np.any(arrays["true_overflow"] > 1e-8, axis=1)
        | np.any(true_surcharge, axis=1)
        | (network_max_true >= definitions.network_event_threshold)
    )
    events = _merge_event_mask(time_event_mask, max_gap=6)
    event_rows: list[dict[str, Any]] = []
    for event_id, (start, stop) in enumerate(events, start=1):
        true_series = network_max_true[start:stop]
        predicted_series = network_max_predicted[start:stop]
        true_peak_position = int(np.argmax(true_series))
        predicted_peak_position = int(np.argmax(predicted_series))
        event_rows.append(
            {
                "model": model,
                "event_id": event_id,
                "start_index": start,
                "stop_index_exclusive": stop,
                "n_windows": stop - start,
                "true_peak_depth": float(np.max(true_series)),
                "predicted_peak_depth": float(np.max(predicted_series)),
                "peak_depth_absolute_error": float(
                    abs(np.max(predicted_series) - np.max(true_series))
                ),
                "time_to_peak_absolute_error_minutes": float(
                    abs(predicted_peak_position - true_peak_position)
                    * interval_minutes
                ),
                "event_network_depth_rmse": _rmse(
                    predicted_series - true_series
                ),
            }
        )

    return rows, classification, event_rows


def conformal_conditional_coverage(
    *,
    calibration_arrays: dict[str, np.ndarray],
    test_arrays: dict[str, np.ndarray],
    definitions: ConditionDefinitions,
    full_depth: np.ndarray,
    nominal_levels: Iterable[float] = (0.90, 0.95, 0.99),
) -> list[dict[str, Any]]:
    calibration_error = np.abs(
        calibration_arrays["pred_depth"] - calibration_arrays["true_depth"]
    ).reshape(-1)
    test_error = np.abs(
        test_arrays["pred_depth"] - test_arrays["true_depth"]
    )
    rise = test_arrays["true_depth"] - test_arrays["current_depth"]
    full_depth = np.asarray(full_depth, dtype=np.float64).reshape(1, -1)
    valid_depth = np.isfinite(full_depth) & (full_depth > 0)
    conditions = {
        "all": np.ones_like(test_error, dtype=bool),
        "extreme_depth_q90": test_arrays["true_depth"]
        >= definitions.extreme_depth_threshold[None, :],
        "rising_limb": rise > 0,
        "rapid_rise_q90": rise >= definitions.rapid_rise_threshold[None, :],
        "observed_overflow": test_arrays["true_overflow"] > 1e-8,
        "surcharge": valid_depth & (test_arrays["true_depth"] >= full_depth),
    }
    rows: list[dict[str, Any]] = []
    for nominal in nominal_levels:
        quantile = float(np.quantile(calibration_error, nominal, method="higher"))
        for condition, mask in conditions.items():
            n_values = int(np.sum(mask))
            coverage = (
                float(np.mean(test_error[mask] <= quantile))
                if n_values > 0
                else float("nan")
            )
            rows.append(
                {
                    "nominal_coverage": float(nominal),
                    "condition": condition,
                    "absolute_error_quantile": quantile,
                    "interval_width": 2.0 * quantile,
                    "observed_coverage": coverage,
                    "n_values": n_values,
                }
            )
    return rows
