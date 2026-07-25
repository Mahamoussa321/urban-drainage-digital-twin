#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from _bootstrap import add_src_to_path

ROOT = add_src_to_path()

from urban_drainage_dt.evaluation.strengthening import (  # noqa: E402
    condition_definitions,
    evaluate_model_extended,
    event_and_condition_analysis,
    metrics_from_arrays,
    posthoc_project_arrays,
)
from urban_drainage_dt.graph.baselines import (  # noqa: E402
    GCNGRUBaseline,
    TemporalGRUBaseline,
)
from urban_drainage_dt.graph.multihorizon import (  # noqa: E402
    MultiHorizonGraphDataset,
    MultiHorizonGraphStore,
)
from urban_drainage_dt.training.graph_training import train_graph_model  # noqa: E402
from urban_drainage_dt.utils.seed import set_global_seed  # noqa: E402


def _device(requested: str) -> str:
    if requested.lower() == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return requested


def _loader(dataset, *, batch_size: int, shuffle: bool, workers: int, seed: int):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        generator=torch.Generator().manual_seed(seed),
        pin_memory=torch.cuda.is_available(),
    )


def _load_full_depth(path: Path, n_nodes: int) -> np.ndarray:
    frame = pd.read_csv(path).sort_values("node_index")
    values = pd.to_numeric(frame["full_depth"], errors="coerce").to_numpy(float)
    if values.size != n_nodes:
        raise ValueError("Node metadata size does not match graph model data")
    return values


def _save_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def _parameter_count(model: torch.nn.Module) -> int:
    return int(sum(parameter.numel() for parameter in model.parameters()))


def _build_baseline(
    name: str,
    config: dict[str, Any],
    dataset: MultiHorizonGraphDataset,
) -> torch.nn.Module:
    common = {
        "history_steps": int(config["forecast"]["history_steps"]),
        "node_input_dim": int(dataset.node_values.shape[2]),
        "edge_input_dim": int(dataset.edge_values.shape[2]),
        "node_static": dataset.node_static,
        "edge_static": dataset.edge_static,
        "incidence": dataset.incidence,
        "output_stats": dataset.output_stats,
    }
    baseline = config["publication_upgrade"]["baseline_study"]
    if name == "temporal_gru":
        model_config = baseline["temporal_gru"]
        return TemporalGRUBaseline(
            **common,
            hidden_dim=int(model_config["hidden_dim"]),
            dropout=float(model_config["dropout"]),
        )
    if name == "gcn_gru":
        model_config = baseline["gcn_gru"]
        return GCNGRUBaseline(
            **common,
            hidden_dim=int(model_config["hidden_dim"]),
            graph_layers=int(model_config["graph_layers"]),
            dropout=float(model_config["dropout"]),
        )
    raise KeyError(name)


def _run_seed(
    *,
    config: dict[str, Any],
    horizon_minutes: int,
    seed: int,
    force: bool,
) -> dict[str, Any]:
    upgrade = config["publication_upgrade"]
    paths = upgrade["paths"]
    output_root = ROOT / paths["output_dir"] / "baselines"
    run_dir = output_root / f"horizon_{horizon_minutes:03d}min" / f"seed_{seed}"
    completion_file = run_dir / "metrics" / "completion.json"
    if completion_file.exists() and not force:
        payload = json.loads(completion_file.read_text(encoding="utf-8"))
        if payload.get("status") == "passed":
            print(f"SKIP baseline seed {seed}: validated completion exists")
            return payload
    if force and run_dir.exists():
        shutil.rmtree(run_dir)
    for name in ("checkpoints", "metrics", "tables", "predictions"):
        (run_dir / name).mkdir(parents=True, exist_ok=True)

    set_global_seed(seed)
    report_interval = int(config["forecast"]["report_interval_minutes"])
    horizon_steps = horizon_minutes // report_interval
    base_data = ROOT / paths["base_model_data"]
    maximums = config["training"].get("max_windows_per_split")
    store = MultiHorizonGraphStore(
        base_data,
        history_steps=int(config["forecast"]["history_steps"]),
        horizon_steps=horizon_steps,
        node_input_features=list(config["forecast"]["node_input_features"]),
        max_windows_per_split=maximums,
    )
    datasets = {
        split: MultiHorizonGraphDataset(store, split=split)
        for split in ("train", "validation", "calibration", "test")
    }

    training = upgrade["baseline_study"]["training"]
    device = _device(str(training["device"]))
    torch.set_num_threads(int(training.get("cpu_threads", 4)))
    loaders = {
        split: _loader(
            datasets[split],
            batch_size=int(training["batch_size"]),
            shuffle=split == "train",
            workers=int(training["num_workers"]),
            seed=seed,
        )
        for split in datasets
    }
    full_depth = _load_full_depth(
        ROOT / paths["node_metadata"], store.depth.shape[1]
    )

    metric_rows: list[dict[str, Any]] = []
    runtime_rows: list[dict[str, Any]] = []
    conditional_rows: list[dict[str, Any]] = []
    classification_rows: list[dict[str, Any]] = []
    event_rows: list[dict[str, Any]] = []
    calibration_reference: dict[str, np.ndarray] | None = None

    for model_name in ("temporal_gru", "gcn_gru"):
        set_global_seed(seed)
        model = _build_baseline(model_name, config, datasets["train"])
        parameter_count = _parameter_count(model)
        model, history, summary = train_graph_model(
            model,
            train_loader=loaders["train"],
            validation_loader=loaders["validation"],
            output_dir=run_dir / "checkpoints",
            model_name=model_name,
            epochs=int(training["epochs"]),
            learning_rate=float(training["learning_rate"]),
            weight_decay=float(training["weight_decay"]),
            patience=int(training["patience"]),
            soft_mass_weight=0.0,
            volume_scale=float(datasets["train"].output_stats["volume"][1]),
            device=device,
        )
        history.to_csv(run_dir / "tables" / f"{model_name}_history.csv", index=False)
        test_metrics, test_arrays, test_runtime = evaluate_model_extended(
            model,
            loaders["test"],
            incidence=datasets["test"].incidence,
            output_stats=datasets["test"].output_stats,
            device=device,
        )
        _, calibration_arrays, _ = evaluate_model_extended(
            model,
            loaders["calibration"],
            incidence=datasets["calibration"].incidence,
            output_stats=datasets["calibration"].output_stats,
            device=device,
        )
        if calibration_reference is None:
            calibration_reference = calibration_arrays
        metric_rows.append({"model": model_name, **test_metrics})
        runtime_rows.append(
            {
                "model": model_name,
                "parameter_count": parameter_count,
                "training_elapsed_seconds": summary["elapsed_seconds"],
                **test_runtime,
            }
        )
        _save_npz(run_dir / "predictions" / f"{model_name}.npz", test_arrays)
        _save_npz(
            run_dir / "predictions" / f"{model_name}_calibration.npz",
            calibration_arrays,
        )

        projected, projection_elapsed = posthoc_project_arrays(
            test_arrays,
            incidence=datasets["test"].incidence.numpy(),
            output_stats=datasets["test"].output_stats,
        )
        projected_name = f"{model_name}_posthoc_exact_projection"
        projected_metrics = metrics_from_arrays(
            projected, incidence=datasets["test"].incidence.numpy()
        )
        metric_rows.append({"model": projected_name, **projected_metrics})
        runtime_rows.append(
            {
                "model": projected_name,
                "parameter_count": parameter_count,
                "projection_elapsed_seconds": projection_elapsed,
                "n_windows": int(projected["true_depth"].shape[0]),
            }
        )
        _save_npz(run_dir / "predictions" / f"{projected_name}.npz", projected)
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if calibration_reference is None:
        raise RuntimeError("No calibration predictions were created")
    definitions = condition_definitions(calibration_reference)
    for file in sorted((run_dir / "predictions").glob("*.npz")):
        if file.stem.endswith("_calibration"):
            continue
        with np.load(file, allow_pickle=False) as payload:
            arrays = {key: payload[key] for key in payload.files}
        rows, classification, events = event_and_condition_analysis(
            model=file.stem,
            arrays=arrays,
            definitions=definitions,
            full_depth=full_depth,
            interval_minutes=float(report_interval),
        )
        conditional_rows.extend(rows)
        classification_rows.append(classification)
        event_rows.extend(events)

    for rows in (
        metric_rows,
        runtime_rows,
        conditional_rows,
        classification_rows,
        event_rows,
    ):
        for row in rows:
            row["horizon_minutes"] = horizon_minutes
            row["seed"] = seed

    pd.DataFrame(metric_rows).to_csv(
        run_dir / "tables" / "baseline_model_comparison.csv", index=False
    )
    pd.DataFrame(runtime_rows).to_csv(
        run_dir / "tables" / "baseline_runtime.csv", index=False
    )
    pd.DataFrame(conditional_rows).to_csv(
        run_dir / "tables" / "baseline_conditional_errors.csv", index=False
    )
    pd.DataFrame(classification_rows).to_csv(
        run_dir / "tables" / "baseline_surcharge_detection.csv", index=False
    )
    pd.DataFrame(event_rows).to_csv(
        run_dir / "tables" / "baseline_event_peaks.csv", index=False
    )

    completion = {
        "status": "passed",
        "horizon_minutes": horizon_minutes,
        "seed": seed,
        "device": device,
        "split_sizes": store.split_sizes(),
        "split_time_ranges": store.split_time_ranges(),
        "models": [row["model"] for row in metric_rows],
    }
    completion_file.write_text(json.dumps(completion, indent=2), encoding="utf-8")
    print(f"BASELINE STUDY PASSED: horizon={horizon_minutes}, seed={seed}")
    return completion


def _aggregate(config: dict[str, Any], seeds: list[int]) -> None:
    upgrade = config["publication_upgrade"]
    output_root = ROOT / upgrade["paths"]["output_dir"] / "baselines"
    horizon = int(upgrade["baseline_study"]["horizon_minutes"])
    frames = []
    for seed in seeds:
        file = (
            output_root
            / f"horizon_{horizon:03d}min"
            / f"seed_{seed}"
            / "tables"
            / "baseline_model_comparison.csv"
        )
        if file.exists():
            frames.append(pd.read_csv(file))
    if not frames:
        raise FileNotFoundError("No baseline comparison tables were created")
    runs = pd.concat(frames, ignore_index=True)
    publication = output_root / "publication_tables"
    publication.mkdir(parents=True, exist_ok=True)
    runs.to_csv(publication / "baseline_seed_runs.csv", index=False)

    numeric = [
        column
        for column in runs.select_dtypes(include=[np.number]).columns
        if column not in {"seed", "horizon_minutes", "n_test_windows"}
    ]
    summary_rows = []
    for model, group in runs.groupby("model", sort=False):
        row: dict[str, Any] = {"model": model, "n_seeds": group["seed"].nunique()}
        for column in numeric:
            values = pd.to_numeric(group[column], errors="coerce").dropna()
            row[f"{column}_mean"] = float(values.mean())
            row[f"{column}_std"] = float(values.std(ddof=1)) if len(values) > 1 else float("nan")
            row[f"{column}_ci95_half_width"] = (
                float(1.96 * values.std(ddof=1) / np.sqrt(len(values)))
                if len(values) > 1
                else float("nan")
            )
        summary_rows.append(row)
    pd.DataFrame(summary_rows).to_csv(
        publication / "baseline_seed_summary.csv", index=False
    )

    current_file = (
        ROOT
        / upgrade["paths"]["multihorizon_output"]
        / "publication_tables"
        / "primary_horizon_seed_summary.csv"
    )
    combined = pd.DataFrame(summary_rows)
    if current_file.exists():
        current = pd.read_csv(current_file)
        combined = pd.concat([current, combined], ignore_index=True, sort=False)
    combined.to_csv(publication / "combined_60min_model_summary.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--mode", choices=("quick", "full"), default="quick")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    upgrade_path = ROOT / args.config
    upgrade = yaml.safe_load(upgrade_path.read_text(encoding="utf-8"))
    base_path = ROOT / upgrade["paths"]["base_config"]
    base = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    base["publication_upgrade"] = upgrade
    seeds = [
        int(value)
        for value in upgrade["baseline_study"][f"{args.mode}_seeds"]
    ]
    horizon = int(upgrade["baseline_study"]["horizon_minutes"])
    for seed in seeds:
        _run_seed(config=base, horizon_minutes=horizon, seed=seed, force=args.force)
    _aggregate(base, seeds)
    print(f"PUBLICATION BASELINE PACKAGE PASSED ({args.mode})")


if __name__ == "__main__":
    main()
