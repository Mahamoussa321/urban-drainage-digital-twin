from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from urban_drainage_dt.graph.models import GraphForecastNetwork


def _to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        key: value.to(device) if isinstance(value, Tensor) else value
        for key, value in batch.items()
    }


def _prediction_loss(output, batch: dict[str, Any]) -> tuple[Tensor, dict[str, float]]:
    losses = {
        "depth": nn.functional.mse_loss(output.depth_norm, batch["target_depth"]),
        "volume": nn.functional.mse_loss(output.volume_norm, batch["target_volume"]),
        "flow": nn.functional.mse_loss(output.flow_norm, batch["target_flow"]),
        "source": nn.functional.mse_loss(output.source_norm, batch["target_source"]),
    }
    total = sum(losses.values()) / len(losses)
    return total, {name: float(value.detach().item()) for name, value in losses.items()}


def _run_epoch(
    model: GraphForecastNetwork,
    loader: DataLoader,
    *,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    soft_mass_weight: float,
    volume_scale: float,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    totals = {
        "objective": 0.0,
        "predictive": 0.0,
        "mass_penalty": 0.0,
        "depth": 0.0,
        "volume": 0.0,
        "flow": 0.0,
        "source": 0.0,
    }
    count = 0

    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for raw_batch in loader:
            batch = _to_device(raw_batch, device)
            if training:
                optimizer.zero_grad(set_to_none=True)

            output = model(
                batch["node_history"],
                batch["edge_history"],
                batch["current_volume_physical"],
                batch["delta_t"],
            )
            predictive, components = _prediction_loss(output, batch)
            mass_penalty = torch.mean(
                (output.raw_mass_residual_physical / max(volume_scale, 1e-8)).square()
            )
            objective = predictive + soft_mass_weight * mass_penalty

            if not torch.isfinite(objective):
                raise FloatingPointError("Non-finite graph-model objective")
            if training:
                objective.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

            batch_size = int(batch["node_history"].shape[0])
            totals["objective"] += float(objective.detach().item()) * batch_size
            totals["predictive"] += float(predictive.detach().item()) * batch_size
            totals["mass_penalty"] += float(mass_penalty.detach().item()) * batch_size
            for name, value in components.items():
                totals[name] += value * batch_size
            count += batch_size

    return {name: value / max(count, 1) for name, value in totals.items()}


def train_graph_model(
    model: GraphForecastNetwork,
    *,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    output_dir: Path,
    model_name: str,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    patience: int,
    soft_mass_weight: float,
    volume_scale: float,
    device: str = "cpu",
) -> tuple[GraphForecastNetwork, pd.DataFrame, dict[str, Any]]:
    """Train one graph model with locked validation early stopping."""
    output_dir.mkdir(parents=True, exist_ok=True)
    torch_device = torch.device(device)
    model = model.to(torch_device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    best_state = copy.deepcopy(model.state_dict())
    best_validation = float("inf")
    best_epoch = 0
    no_improvement = 0
    history: list[dict[str, float | int]] = []
    started = time.perf_counter()

    for epoch in range(1, epochs + 1):
        train_metrics = _run_epoch(
            model,
            train_loader,
            device=torch_device,
            optimizer=optimizer,
            soft_mass_weight=soft_mass_weight,
            volume_scale=volume_scale,
        )
        validation_metrics = _run_epoch(
            model,
            validation_loader,
            device=torch_device,
            optimizer=None,
            soft_mass_weight=soft_mass_weight,
            volume_scale=volume_scale,
        )
        row: dict[str, float | int] = {"epoch": epoch}
        row.update({f"train_{key}": value for key, value in train_metrics.items()})
        row.update(
            {f"validation_{key}": value for key, value in validation_metrics.items()}
        )
        history.append(row)

        selection = validation_metrics["predictive"]
        if selection < best_validation - 1e-8:
            best_validation = selection
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improvement = 0
        else:
            no_improvement += 1

        if epoch == 1 or epoch % 5 == 0:
            print(
                f"{model_name}: epoch={epoch:03d} "
                f"train={train_metrics['predictive']:.6e} "
                f"validation={validation_metrics['predictive']:.6e} "
                f"mass={validation_metrics['mass_penalty']:.6e}"
            )
        if no_improvement >= patience:
            print(f"{model_name}: early stopping at epoch {epoch}")
            break

    model.load_state_dict(best_state)
    history_frame = pd.DataFrame(history)
    history_file = output_dir / f"{model_name}_history.csv"
    history_frame.to_csv(history_file, index=False)

    checkpoint_file = output_dir / f"{model_name}.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_name": model_name,
            "best_epoch": best_epoch,
            "best_validation_predictive": best_validation,
        },
        checkpoint_file,
    )
    summary = {
        "model_name": model_name,
        "best_epoch": best_epoch,
        "best_validation_predictive": best_validation,
        "epochs_completed": int(len(history_frame)),
        "elapsed_seconds": time.perf_counter() - started,
        "soft_mass_weight": soft_mass_weight,
        "device": str(torch_device),
        "checkpoint": str(checkpoint_file),
        "history": str(history_file),
    }
    (output_dir / f"{model_name}_training_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return model, history_frame, summary
