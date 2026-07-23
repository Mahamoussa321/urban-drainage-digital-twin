from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import shutil
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from _bootstrap import add_src_to_path

ROOT = add_src_to_path()

from urban_drainage_dt.evaluation.strengthening import (
    condition_definitions,
    conformal_conditional_coverage,
    evaluate_model_extended,
    event_and_condition_analysis,
    metrics_from_arrays,
    posthoc_project_arrays,
)
from urban_drainage_dt.graph.models import GraphForecastNetwork
from urban_drainage_dt.graph.multihorizon import (
    MultiHorizonGraphDataset,
    MultiHorizonGraphStore,
)
from urban_drainage_dt.training.graph_training import train_graph_model
from urban_drainage_dt.utils.seed import set_global_seed


def _device(requested: str) -> str:
    if requested.lower() == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return requested


def _loader(
    dataset,
    *,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    seed: int,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        generator=torch.Generator().manual_seed(seed),
        pin_memory=torch.cuda.is_available(),
    )


def _build_model(
    config: dict[str, Any],
    dataset: MultiHorizonGraphDataset,
    projection_mode: str,
) -> GraphForecastNetwork:
    model_config = config["model"]
    return GraphForecastNetwork(
        history_steps=int(config["forecast"]["history_steps"]),
        node_input_dim=int(dataset.node_values.shape[2]),
        edge_input_dim=int(dataset.edge_values.shape[2]),
        node_static=dataset.node_static,
        edge_static=dataset.edge_static,
        incidence=dataset.incidence,
        hidden_dim=int(model_config["hidden_dim"]),
        message_layers=int(model_config["message_layers"]),
        dropout=float(model_config["dropout"]),
        output_stats=dataset.output_stats,
        projection_mode=projection_mode,
    )


def _parameter_count(model: torch.nn.Module) -> int:
    return int(sum(parameter.numel() for parameter in model.parameters()))


def _save_arrays(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def _load_full_depth(path: Path, n_nodes: int) -> np.ndarray:
    frame = pd.read_csv(path).sort_values("node_index")
    if len(frame) != n_nodes:
        raise ValueError(
            f"Node metadata contains {len(frame)} rows but graph has {n_nodes} nodes"
        )
    if "full_depth" not in frame:
        raise KeyError(f"full_depth is missing from {path}")
    values = pd.to_numeric(frame["full_depth"], errors="coerce").to_numpy(float)
    return values


def _make_run_figures(
    output_dir: Path,
    comparison: pd.DataFrame,
    condition_table: pd.DataFrame,
) -> None:
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    for metric, ylabel, filename, logarithmic in [
        ("rmse_depth", "Depth RMSE", "model_depth_rmse.png", False),
        ("rmse_volume", "Volume RMSE", "model_volume_rmse.png", False),
        ("rmse_flow", "Interval-average flow RMSE", "model_flow_rmse.png", False),
        (
            "mass_residual_max_abs",
            "Maximum absolute integrated continuity residual",
            "model_mass_residual.png",
            True,
        ),
    ]:
        plt.figure(figsize=(9, 5))
        values = comparison[metric].to_numpy(float)
        if logarithmic:
            values = np.maximum(values, 1e-14)
        plt.bar(comparison["model"], values)
        if logarithmic:
            plt.yscale("log")
        plt.ylabel(ylabel)
        plt.xticks(rotation=20, ha="right")
        plt.tight_layout()
        plt.savefig(figure_dir / filename, dpi=220)
        plt.close()

    rapid = condition_table[
        (condition_table["condition"] == "rapid_rise_q90")
        & (condition_table["variable"] == "depth")
    ]
    if not rapid.empty:
        plt.figure(figsize=(9, 5))
        plt.bar(rapid["model"], rapid["rmse"])
        plt.ylabel("Rapid-rise depth RMSE")
        plt.xticks(rotation=20, ha="right")
        plt.tight_layout()
        plt.savefig(figure_dir / "rapid_rise_depth_rmse.png", dpi=220)
        plt.close()


def _completion_is_valid(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return payload.get("status") == "passed"


def _run_one(
    *,
    config: dict[str, Any],
    horizon_minutes: int,
    seed: int,
    force: bool,
) -> dict[str, Any]:
    paths = config["paths"]
    output_root = ROOT / paths["output_dir"]
    run_dir = output_root / f"horizon_{horizon_minutes:03d}min" / f"seed_{seed}"
    completion_file = run_dir / "metrics" / "completion.json"
    if not force and _completion_is_valid(completion_file):
        print(
            f"SKIP horizon={horizon_minutes} min seed={seed}: "
            "validated completion marker exists"
        )
        return json.loads(completion_file.read_text(encoding="utf-8"))

    if force and run_dir.exists():
        shutil.rmtree(run_dir)
    for name in ["checkpoints", "metrics", "tables", "predictions", "figures"]:
        (run_dir / name).mkdir(parents=True, exist_ok=True)

    report_interval_minutes = int(config["forecast"]["report_interval_minutes"])
    if horizon_minutes % report_interval_minutes != 0:
        raise ValueError(
            f"Horizon {horizon_minutes} is not divisible by report interval "
            f"{report_interval_minutes}"
        )
    horizon_steps = horizon_minutes // report_interval_minutes
    max_windows = config["training"].get("max_windows_per_split")
    store = MultiHorizonGraphStore(
        ROOT / paths["base_model_data"],
        history_steps=int(config["forecast"]["history_steps"]),
        horizon_steps=horizon_steps,
        node_input_features=list(config["forecast"]["node_input_features"]),
        max_windows_per_split=max_windows,
    )
    target_residual = store.integrated_target_residual("test")
    target_residual_max = float(np.max(np.abs(target_residual)))
    target_tolerance = float(config["verification"]["target_mass_tolerance"])
    if target_residual_max > target_tolerance:
        raise RuntimeError(
            "Integrated multi-horizon targets do not close mass balance: "
            f"{target_residual_max} > {target_tolerance}"
        )

    datasets = {
        split: MultiHorizonGraphDataset(store, split=split)
        for split in ["train", "validation", "calibration", "test"]
    }
    training = config["training"]
    batch_size = int(training["batch_size"])
    num_workers = int(training["num_workers"])
    device = _device(str(training["device"]))
    loaders = {
        split: _loader(
            datasets[split],
            batch_size=batch_size,
            shuffle=split == "train",
            num_workers=num_workers,
            seed=seed,
        )
        for split in datasets
    }

    print("\n" + "=" * 72)
    print(f"PUBLICATION EXPERIMENT: horizon={horizon_minutes} min, seed={seed}")
    print("=" * 72)
    print(f"Device: {device}")
    print(f"Split sizes: {store.split_sizes()}")
    print(f"Integrated target residual max: {target_residual_max:.6e}")

    full_depth = _load_full_depth(
        ROOT / paths["node_metadata"], store.depth.shape[1]
    )
    comparison_rows: list[dict[str, Any]] = []
    runtime_rows: list[dict[str, Any]] = []
    prediction_arrays: dict[str, dict[str, np.ndarray]] = {}
    training_summaries: dict[str, dict[str, Any]] = {}
    trained_models: dict[str, GraphForecastNetwork] = {}

    persistence_metrics, persistence_arrays, persistence_runtime = (
        evaluate_model_extended(
            None,
            loaders["test"],
            incidence=datasets["test"].incidence,
            output_stats=datasets["test"].output_stats,
            device=device,
            persistence=True,
        )
    )
    comparison_rows.append({"model": "persistence", **persistence_metrics})
    runtime_rows.append({"model": "persistence", **persistence_runtime})
    prediction_arrays["persistence"] = persistence_arrays

    specifications = [
        ("unconstrained_gnn", "none", 0.0),
        (
            "soft_conservation_gnn",
            "none",
            float(training["soft_mass_weight"]),
        ),
        ("exact_conservation_gnn", "exact", 0.0),
    ]
    volume_scale = datasets["train"].output_stats["volume"][1]
    for name, projection_mode, soft_weight in specifications:
        set_global_seed(seed)
        model = _build_model(config, datasets["train"], projection_mode)
        parameter_count = _parameter_count(model)
        model, history, training_summary = train_graph_model(
            model,
            train_loader=loaders["train"],
            validation_loader=loaders["validation"],
            output_dir=run_dir / "checkpoints",
            model_name=name,
            epochs=int(training["epochs"]),
            learning_rate=float(training["learning_rate"]),
            weight_decay=float(training["weight_decay"]),
            patience=int(training["patience"]),
            soft_mass_weight=soft_weight,
            volume_scale=volume_scale,
            device=device,
        )
        metrics, arrays, runtime = evaluate_model_extended(
            model,
            loaders["test"],
            incidence=datasets["test"].incidence,
            output_stats=datasets["test"].output_stats,
            device=device,
        )
        comparison_rows.append({"model": name, **metrics})
        runtime_rows.append(
            {
                "model": name,
                "parameter_count": parameter_count,
                "training_elapsed_seconds": training_summary["elapsed_seconds"],
                **runtime,
            }
        )
        prediction_arrays[name] = arrays
        training_summaries[name] = training_summary
        trained_models[name] = model
        history.to_csv(
            run_dir / "tables" / f"{name}_training_history.csv", index=False
        )

    unconstrained_projected, projection_elapsed = posthoc_project_arrays(
        prediction_arrays["unconstrained_gnn"],
        incidence=datasets["test"].incidence.numpy(),
        output_stats=datasets["test"].output_stats,
    )
    projected_name = "unconstrained_posthoc_exact_projection"
    projected_metrics = metrics_from_arrays(
        unconstrained_projected,
        incidence=datasets["test"].incidence.numpy(),
    )
    comparison_rows.append({"model": projected_name, **projected_metrics})
    runtime_rows.append(
        {
            "model": projected_name,
            "projection_elapsed_seconds": projection_elapsed,
            "n_windows": int(len(unconstrained_projected["timestamps"])),
            "projection_windows_per_second": float(
                len(unconstrained_projected["timestamps"])
                / max(projection_elapsed, 1e-12)
            ),
        }
    )
    prediction_arrays[projected_name] = unconstrained_projected

    comparison = pd.DataFrame(comparison_rows)
    comparison.insert(0, "seed", seed)
    comparison.insert(0, "horizon_minutes", horizon_minutes)
    comparison.to_csv(
        run_dir / "tables" / "locked_test_model_comparison.csv", index=False
    )
    runtime_table = pd.DataFrame(runtime_rows)
    runtime_table.insert(0, "seed", seed)
    runtime_table.insert(0, "horizon_minutes", horizon_minutes)
    runtime_table.to_csv(run_dir / "tables" / "runtime_analysis.csv", index=False)

    exact_model = trained_models["exact_conservation_gnn"]
    _, exact_calibration_arrays, exact_calibration_runtime = evaluate_model_extended(
        exact_model,
        loaders["calibration"],
        incidence=datasets["calibration"].incidence,
        output_stats=datasets["calibration"].output_stats,
        device=device,
    )
    definitions = condition_definitions(exact_calibration_arrays)

    condition_rows: list[dict[str, Any]] = []
    classification_rows: list[dict[str, Any]] = []
    event_rows: list[dict[str, Any]] = []
    for model_name, arrays in prediction_arrays.items():
        rows, classification, events = event_and_condition_analysis(
            model=model_name,
            arrays=arrays,
            definitions=definitions,
            full_depth=full_depth,
            interval_minutes=float(report_interval_minutes),
        )
        condition_rows.extend(rows)
        classification_rows.append(classification)
        event_rows.extend(events)
        _save_arrays(run_dir / "predictions" / f"{model_name}.npz", arrays)

    condition_table = pd.DataFrame(condition_rows)
    condition_table.insert(0, "seed", seed)
    condition_table.insert(0, "horizon_minutes", horizon_minutes)
    condition_table.to_csv(
        run_dir / "tables" / "conditional_error_metrics.csv", index=False
    )
    classification_table = pd.DataFrame(classification_rows)
    classification_table.insert(0, "seed", seed)
    classification_table.insert(0, "horizon_minutes", horizon_minutes)
    classification_table.to_csv(
        run_dir / "tables" / "surcharge_detection_metrics.csv", index=False
    )
    event_table = pd.DataFrame(event_rows)
    if not event_table.empty:
        event_table.insert(0, "seed", seed)
        event_table.insert(0, "horizon_minutes", horizon_minutes)
    event_table.to_csv(run_dir / "tables" / "event_peak_metrics.csv", index=False)

    conformal_rows = conformal_conditional_coverage(
        calibration_arrays=exact_calibration_arrays,
        test_arrays=prediction_arrays["exact_conservation_gnn"],
        definitions=definitions,
        full_depth=full_depth,
    )
    conformal_table = pd.DataFrame(conformal_rows)
    conformal_table.insert(0, "model", "exact_conservation_gnn")
    conformal_table.insert(0, "seed", seed)
    conformal_table.insert(0, "horizon_minutes", horizon_minutes)
    conformal_table.to_csv(
        run_dir / "tables" / "conditional_conformal_coverage.csv", index=False
    )

    _make_run_figures(run_dir, comparison, condition_table)

    exact_row = comparison[
        comparison["model"] == "exact_conservation_gnn"
    ].iloc[0]
    exact_tolerance = float(config["verification"]["exact_mass_tolerance"])
    if float(exact_row["mass_residual_max_abs"]) > exact_tolerance:
        raise RuntimeError(
            "Exact model failed integrated mass tolerance: "
            f"{exact_row['mass_residual_max_abs']} > {exact_tolerance}"
        )

    completion = {
        "status": "passed",
        "horizon_minutes": horizon_minutes,
        "horizon_steps": horizon_steps,
        "seed": seed,
        "device": device,
        "split_sizes": store.split_sizes(),
        "split_time_ranges": store.split_time_ranges(),
        "integrated_target_mass_residual_max_abs": target_residual_max,
        "exact_model_mass_residual_max_abs": float(
            exact_row["mass_residual_max_abs"]
        ),
        "exact_mass_tolerance": exact_tolerance,
        "output_stats": {
            key: [float(value[0]), float(value[1])]
            for key, value in store.output_stats.items()
        },
        "training": training_summaries,
        "exact_calibration_runtime": exact_calibration_runtime,
        "tables": {
            "comparison": str(
                run_dir / "tables" / "locked_test_model_comparison.csv"
            ),
            "conditional_errors": str(
                run_dir / "tables" / "conditional_error_metrics.csv"
            ),
            "surcharge_detection": str(
                run_dir / "tables" / "surcharge_detection_metrics.csv"
            ),
            "event_peaks": str(run_dir / "tables" / "event_peak_metrics.csv"),
            "conditional_conformal": str(
                run_dir / "tables" / "conditional_conformal_coverage.csv"
            ),
            "runtime": str(run_dir / "tables" / "runtime_analysis.csv"),
        },
    }
    completion_file.write_text(json.dumps(completion, indent=2), encoding="utf-8")

    print("\nLocked-test multi-horizon comparison")
    print(comparison.to_string(index=False))
    print(
        f"PUBLICATION EXPERIMENT PASSED: horizon={horizon_minutes} min, seed={seed}"
    )

    del trained_models, prediction_arrays, datasets, loaders, store
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return completion


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--only-horizon", type=int)
    parser.add_argument("--only-seed", type=int)
    args = parser.parse_args()

    config_path = ROOT / args.config
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    training = config["training"]
    torch.set_num_threads(
        max(1, int(training.get("cpu_threads", min(4, os.cpu_count() or 1))))
    )
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    base_seed = int(config["seed"])
    horizons = [int(value) for value in config["forecast"]["horizons_minutes"]]
    robustness_horizon = int(config["robustness"]["horizon_minutes"])
    robustness_seeds = [int(value) for value in config["robustness"]["seeds"]]

    experiments = {(horizon, base_seed) for horizon in horizons}
    experiments.update((robustness_horizon, seed) for seed in robustness_seeds)
    if args.only_horizon is not None:
        experiments = {
            item for item in experiments if item[0] == args.only_horizon
        }
    if args.only_seed is not None:
        experiments = {item for item in experiments if item[1] == args.only_seed}
    if not experiments:
        raise ValueError("No experiments match the requested filters")

    completed: list[dict[str, Any]] = []
    for horizon, seed in sorted(experiments):
        completed.append(
            _run_one(
                config=config,
                horizon_minutes=horizon,
                seed=seed,
                force=args.force,
            )
        )

    output_root = ROOT / config["paths"]["output_dir"]
    (output_root / "metrics").mkdir(parents=True, exist_ok=True)
    plan_summary = {
        "status": "passed",
        "config": str(config_path),
        "n_experiments": len(completed),
        "experiments": [
            {
                "horizon_minutes": item["horizon_minutes"],
                "seed": item["seed"],
                "status": item["status"],
            }
            for item in completed
        ],
    }
    (output_root / "metrics" / "experiment_plan_completion.json").write_text(
        json.dumps(plan_summary, indent=2), encoding="utf-8"
    )
    print("\nALL REQUESTED PUBLICATION-STRENGTHENING TRAINING RUNS PASSED")


if __name__ == "__main__":
    main()
