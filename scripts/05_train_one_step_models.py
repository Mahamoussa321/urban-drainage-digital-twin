from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from _bootstrap import add_src_to_path

ROOT = add_src_to_path()

from urban_drainage_dt.evaluation.graph_metrics import evaluate_graph_model
from urban_drainage_dt.graph.data import HydraulicGraphDataset
from urban_drainage_dt.graph.models import GraphForecastNetwork
from urban_drainage_dt.training.graph_training import train_graph_model
from urban_drainage_dt.utils.seed import set_global_seed


def _device(requested: str) -> str:
    if requested.lower() == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return requested


def _loader(dataset, *, batch_size: int, shuffle: bool, num_workers: int, seed: int):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        generator=torch.Generator().manual_seed(seed),
        pin_memory=torch.cuda.is_available(),
    )


def _build_model(config, dataset, projection_mode: str) -> GraphForecastNetwork:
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


def _make_figures(
    output_dir: Path,
    comparison: pd.DataFrame,
    histories: dict[str, pd.DataFrame],
    prediction_arrays: dict[str, dict[str, np.ndarray]],
) -> None:
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(9, 5))
    plt.bar(comparison["model"], comparison["rmse_depth"])
    plt.xticks(rotation=20, ha="right")
    plt.ylabel("Locked-test node-depth RMSE")
    plt.tight_layout()
    plt.savefig(figure_dir / "locked_test_depth_rmse.png", dpi=220)
    plt.close()

    plt.figure(figsize=(9, 5))
    values = np.maximum(comparison["mass_residual_mean_abs"].to_numpy(), 1e-14)
    plt.bar(comparison["model"], values)
    plt.yscale("log")
    plt.xticks(rotation=20, ha="right")
    plt.ylabel("Mean absolute continuity residual")
    plt.tight_layout()
    plt.savefig(figure_dir / "locked_test_mass_residual.png", dpi=220)
    plt.close()

    plt.figure(figsize=(9, 5))
    for name, history in histories.items():
        plt.plot(
            history["epoch"],
            history["validation_predictive"],
            label=name,
        )
    plt.yscale("log")
    plt.xlabel("Epoch")
    plt.ylabel("Validation predictive loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figure_dir / "training_validation_loss.png", dpi=220)
    plt.close()

    reference = prediction_arrays["exact_conservation_gnn"]
    flat_location = int(np.argmax(reference["true_depth"]))
    _, critical_node = np.unravel_index(flat_location, reference["true_depth"].shape)
    limit = min(500, reference["true_depth"].shape[0])
    plt.figure(figsize=(11, 5))
    plt.plot(
        reference["true_depth"][:limit, critical_node],
        label="SWMM target",
        linewidth=2,
    )
    for name, arrays in prediction_arrays.items():
        plt.plot(arrays["pred_depth"][:limit, critical_node], label=name)
    plt.xlabel("Locked-test window")
    plt.ylabel("Depth")
    plt.legend(ncol=2)
    plt.tight_layout()
    plt.savefig(figure_dir / "critical_node_depth_hydrograph.png", dpi=220)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config_path = ROOT / args.config
    config = yaml.safe_load(config_path.read_text())
    seed = int(config["seed"])
    set_global_seed(seed)

    model_data_file = (
        ROOT / config["paths"]["model_data_dir"] / "graph_model_data.npz"
    )
    history_steps = int(config["forecast"]["history_steps"])
    datasets = {
        split: HydraulicGraphDataset(
            model_data_file,
            split=split,
            history_steps=history_steps,
        )
        for split in ["train", "validation", "calibration", "test"]
    }

    training = config["training"]
    cpu_threads = int(training.get("cpu_threads", min(4, os.cpu_count() or 1)))
    torch.set_num_threads(max(1, cpu_threads))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    batch_size = int(training["batch_size"])
    num_workers = int(training["num_workers"])
    device = _device(str(training["device"]))
    loaders = {
        "train": _loader(
            datasets["train"],
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            seed=seed,
        ),
        "validation": _loader(
            datasets["validation"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            seed=seed,
        ),
        "calibration": _loader(
            datasets["calibration"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            seed=seed,
        ),
        "test": _loader(
            datasets["test"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            seed=seed,
        ),
    }

    output_dir = ROOT / config["paths"]["output_dir"]
    checkpoint_dir = output_dir / "checkpoints"
    metrics_dir = output_dir / "metrics"
    tables_dir = output_dir / "tables"
    prediction_dir = output_dir / "predictions"
    for directory in [checkpoint_dir, metrics_dir, tables_dir, prediction_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    comparison_rows: list[dict[str, float | str]] = []
    prediction_arrays: dict[str, dict[str, np.ndarray]] = {}
    histories: dict[str, pd.DataFrame] = {}
    training_summaries: dict[str, dict] = {}

    persistence_metrics, persistence_arrays = evaluate_graph_model(
        None,
        loaders["test"],
        incidence=datasets["test"].incidence,
        output_stats=datasets["test"].output_stats,
        device=device,
        persistence=True,
    )
    comparison_rows.append({"model": "persistence", **persistence_metrics})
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
    trained_models: dict[str, GraphForecastNetwork] = {}
    for model_offset, (name, projection_mode, soft_weight) in enumerate(specifications):
        set_global_seed(seed)  # identical raw initialization for fair comparison
        model = _build_model(config, datasets["train"], projection_mode)
        model, history, training_summary = train_graph_model(
            model,
            train_loader=loaders["train"],
            validation_loader=loaders["validation"],
            output_dir=checkpoint_dir,
            model_name=name,
            epochs=int(training["epochs"]),
            learning_rate=float(training["learning_rate"]),
            weight_decay=float(training["weight_decay"]),
            patience=int(training["patience"]),
            soft_mass_weight=soft_weight,
            volume_scale=volume_scale,
            device=device,
        )
        metrics, arrays = evaluate_graph_model(
            model,
            loaders["test"],
            incidence=datasets["test"].incidence,
            output_stats=datasets["test"].output_stats,
            device=device,
        )
        comparison_rows.append({"model": name, **metrics})
        prediction_arrays[name] = arrays
        histories[name] = history
        training_summaries[name] = training_summary
        trained_models[name] = model

    comparison = pd.DataFrame(comparison_rows)
    comparison.to_csv(tables_dir / "locked_test_model_comparison.csv", index=False)

    exact_model = trained_models["exact_conservation_gnn"]
    _, calibration_arrays = evaluate_graph_model(
        exact_model,
        loaders["calibration"],
        incidence=datasets["calibration"].incidence,
        output_stats=datasets["calibration"].output_stats,
        device=device,
    )
    calibration_error = np.abs(
        calibration_arrays["pred_depth"] - calibration_arrays["true_depth"]
    ).reshape(-1)
    test_error = np.abs(
        prediction_arrays["exact_conservation_gnn"]["pred_depth"]
        - prediction_arrays["exact_conservation_gnn"]["true_depth"]
    ).reshape(-1)
    conformal = {}
    for nominal in [0.90, 0.95, 0.99]:
        quantile = float(np.quantile(calibration_error, nominal, method="higher"))
        coverage = float(np.mean(test_error <= quantile))
        conformal[str(nominal)] = {
            "absolute_error_quantile": quantile,
            "locked_test_marginal_coverage": coverage,
            "interval_width": 2.0 * quantile,
        }
    (metrics_dir / "depth_conformal_calibration.json").write_text(
        json.dumps(conformal, indent=2), encoding="utf-8"
    )

    reference = prediction_arrays["exact_conservation_gnn"]
    flat_location = int(np.argmax(reference["true_depth"]))
    _, critical_node = np.unravel_index(flat_location, reference["true_depth"].shape)
    prediction_table = pd.DataFrame(
        {
            "timestamp": reference["timestamps"],
            "true_depth": reference["true_depth"][:, critical_node],
            **{
                f"{name}_depth": arrays["pred_depth"][:, critical_node]
                for name, arrays in prediction_arrays.items()
            },
        }
    )
    prediction_table.to_csv(
        prediction_dir / "critical_node_locked_test_predictions.csv", index=False
    )

    _make_figures(output_dir, comparison, histories, prediction_arrays)
    run_summary = {
        "status": "passed",
        "config": str(config_path),
        "device": device,
        "history_steps": history_steps,
        "dataset_sizes": {name: len(dataset) for name, dataset in datasets.items()},
        "models": list(comparison["model"]),
        "critical_node_index": int(critical_node),
        "training": training_summaries,
        "comparison_table": str(tables_dir / "locked_test_model_comparison.csv"),
        "conformal_calibration": str(
            metrics_dir / "depth_conformal_calibration.json"
        ),
    }
    (metrics_dir / "graph_model_run_summary.json").write_text(
        json.dumps(run_summary, indent=2), encoding="utf-8"
    )

    print("\nLocked-test comparison")
    print(comparison.to_string(index=False))
    print("\nASTLINGEN GRAPH MODEL TRAINING AND EVALUATION PASSED")


if __name__ == "__main__":
    main()
