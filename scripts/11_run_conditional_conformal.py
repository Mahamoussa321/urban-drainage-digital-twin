from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from _bootstrap import add_src_to_path

ROOT = add_src_to_path()

from urban_drainage_dt.evaluation.conditional_conformal import (
    construct_intervals,
    diagnostic_conditions,
    evaluate_intervals,
)
from urban_drainage_dt.evaluation.strengthening import evaluate_model_extended
from urban_drainage_dt.graph.models import GraphForecastNetwork
from urban_drainage_dt.graph.multihorizon import MultiHorizonGraphDataset, MultiHorizonGraphStore


def _device(requested: str) -> str:
    return "cuda" if requested.lower() == "auto" and torch.cuda.is_available() else (
        "cpu" if requested.lower() == "auto" else requested
    )


def _loader(dataset, batch_size: int) -> DataLoader:
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)


def _build_model(config: dict[str, Any], dataset: MultiHorizonGraphDataset) -> GraphForecastNetwork:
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
        projection_mode="exact",
    )


def _load_full_depth(path: Path, n_nodes: int) -> np.ndarray:
    frame = pd.read_csv(path).sort_values("node_index")
    values = pd.to_numeric(frame["full_depth"], errors="coerce").to_numpy(float)
    if values.size != n_nodes:
        raise ValueError("Node metadata size does not match graph data")
    return values


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as payload:
        return {key: payload[key] for key in payload.files}


def _save_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def _discover_runs(output_root: Path) -> list[tuple[int, int, Path]]:
    runs: list[tuple[int, int, Path]] = []
    for completion in sorted(output_root.glob("horizon_*min/seed_*/metrics/completion.json")):
        payload = json.loads(completion.read_text(encoding="utf-8"))
        if payload.get("status") == "passed":
            runs.append((int(payload["horizon_minutes"]), int(payload["seed"]), completion.parents[1]))
    if not runs:
        raise FileNotFoundError(f"No completed publication-strengthening runs found in {output_root}")
    return runs


def _plot_coverage(table: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for condition in ["all", "surcharge", "observed_overflow", "rapid_rise_q90"]:
        subset = table[(table["condition"] == condition) & (table["nominal_coverage"] == 0.95)]
        if subset.empty:
            continue
        grouped = subset.groupby(["horizon_minutes", "method"], as_index=False)["observed_coverage"].mean()
        pivot = grouped.pivot(index="horizon_minutes", columns="method", values="observed_coverage")
        ax = pivot.plot(marker="o", figsize=(9, 5))
        ax.axhline(0.95, linestyle="--", linewidth=1)
        ax.set_ylim(0.0, 1.02)
        ax.set_ylabel("Observed coverage")
        ax.set_xlabel("Forecast horizon (minutes)")
        ax.set_title(f"95% depth-interval coverage: {condition.replace('_', ' ')}")
        ax.figure.tight_layout()
        ax.figure.savefig(output_dir / f"coverage_95_{condition}.png", dpi=220)
        plt.close(ax.figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    config_path = ROOT / args.config
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    base_output = ROOT / config["paths"]["output_dir"]
    cc = config["conditional_conformal"]
    output_root = ROOT / cc["output_dir"]
    table_dir = output_root / "publication_tables"
    figure_dir = output_root / "publication_figures"
    metric_dir = output_root / "metrics"
    for path in [table_dir, figure_dir, metric_dir]:
        path.mkdir(parents=True, exist_ok=True)

    device = _device(str(config["training"]["device"]))
    torch.set_num_threads(int(config["training"].get("cpu_threads", 4)))
    nominal_levels = [float(value) for value in cc["nominal_levels"]]
    methods = list(cc["methods"])
    risk_quantiles = tuple(float(value) for value in cc["risk_quantiles"])
    min_group_size = int(cc["min_group_size"])

    all_rows: list[dict[str, Any]] = []
    detail_rows: list[dict[str, Any]] = []
    run_summaries: list[dict[str, Any]] = []

    for horizon, seed, run_dir in _discover_runs(base_output):
        run_output = output_root / f"horizon_{horizon:03d}min" / f"seed_{seed}"
        completion_file = run_output / "metrics" / "completion.json"
        if completion_file.exists() and not args.force:
            prior = json.loads(completion_file.read_text(encoding="utf-8"))
            if prior.get("status") == "passed":
                table = pd.read_csv(run_output / "tables" / "conditional_conformal_comparison.csv")
                detail = pd.read_csv(run_output / "tables" / "conditional_conformal_calibration_details.csv")
                all_rows.extend(table.to_dict("records"))
                detail_rows.extend(detail.to_dict("records"))
                run_summaries.append(prior)
                print(f"SKIP horizon={horizon} seed={seed}: completed conditional-conformal analysis exists")
                continue

        report_interval = int(config["forecast"]["report_interval_minutes"])
        store = MultiHorizonGraphStore(
            ROOT / config["paths"]["base_model_data"],
            history_steps=int(config["forecast"]["history_steps"]),
            horizon_steps=horizon // report_interval,
            node_input_features=list(config["forecast"]["node_input_features"]),
            max_windows_per_split=config["training"].get("max_windows_per_split"),
        )
        calibration_dataset = MultiHorizonGraphDataset(store, split="calibration")
        model = _build_model(config, calibration_dataset)
        checkpoint = run_dir / "checkpoints" / "exact_conservation_gnn.pt"
        if not checkpoint.exists():
            raise FileNotFoundError(f"Missing exact-model checkpoint: {checkpoint}")
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(payload["model_state_dict"])
        _, calibration_arrays, calibration_runtime = evaluate_model_extended(
            model,
            _loader(calibration_dataset, int(config["training"]["batch_size"])),
            incidence=calibration_dataset.incidence,
            output_stats=calibration_dataset.output_stats,
            device=device,
        )
        calibration_prediction_file = run_output / "predictions" / "exact_conservation_calibration.npz"
        _save_npz(calibration_prediction_file, calibration_arrays)

        test_file = run_dir / "predictions" / "exact_conservation_gnn.npz"
        if not test_file.exists():
            raise FileNotFoundError(f"Missing saved exact-model test predictions: {test_file}")
        test_arrays = _load_npz(test_file)
        full_depth = _load_full_depth(ROOT / config["paths"]["node_metadata"], test_arrays["true_depth"].shape[1])

        run_rows: list[dict[str, Any]] = []
        run_details: list[dict[str, Any]] = []
        for nominal in nominal_levels:
            for method in methods:
                lower, upper, details, risk_calibration = construct_intervals(
                    calibration_arrays=calibration_arrays,
                    test_arrays=test_arrays,
                    full_depth=full_depth,
                    nominal=nominal,
                    method=method,
                    min_group_size=min_group_size,
                    risk_quantiles=risk_quantiles,
                )
                conditions = diagnostic_conditions(
                    calibration_arrays, test_arrays, full_depth, risk_calibration
                )
                rows = evaluate_intervals(
                    lower=lower,
                    upper=upper,
                    truth=test_arrays["true_depth"],
                    conditions=conditions,
                    method=method,
                    nominal=nominal,
                )
                for row in rows:
                    row.update({"horizon_minutes": horizon, "seed": seed})
                for detail in details:
                    detail.update({"horizon_minutes": horizon, "seed": seed, "nominal_coverage": nominal})
                run_rows.extend(rows)
                run_details.extend(details)

        run_table_dir = run_output / "tables"
        run_metric_dir = run_output / "metrics"
        run_table_dir.mkdir(parents=True, exist_ok=True)
        run_metric_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(run_rows).to_csv(run_table_dir / "conditional_conformal_comparison.csv", index=False)
        pd.DataFrame(run_details).to_csv(run_table_dir / "conditional_conformal_calibration_details.csv", index=False)
        run_summary = {
            "status": "passed",
            "horizon_minutes": horizon,
            "seed": seed,
            "n_calibration_windows": int(calibration_arrays["true_depth"].shape[0]),
            "n_test_windows": int(test_arrays["true_depth"].shape[0]),
            "calibration_inference_seconds": float(calibration_runtime["inference_elapsed_seconds"]),
            "methods": methods,
            "nominal_levels": nominal_levels,
            "calibration_predictions": str(calibration_prediction_file),
        }
        completion_file.write_text(json.dumps(run_summary, indent=2), encoding="utf-8")
        all_rows.extend(run_rows)
        detail_rows.extend(run_details)
        run_summaries.append(run_summary)
        print(f"CONDITIONAL CONFORMAL PASSED: horizon={horizon} min seed={seed}")

    comparison = pd.DataFrame(all_rows)
    details = pd.DataFrame(detail_rows)
    comparison.to_csv(table_dir / "conditional_conformal_method_comparison.csv", index=False)
    details.to_csv(table_dir / "conditional_conformal_calibration_details.csv", index=False)

    seed_summary = (
        comparison.groupby(["horizon_minutes", "method", "nominal_coverage", "condition"], as_index=False)
        .agg(
            observed_coverage_mean=("observed_coverage", "mean"),
            observed_coverage_sd=("observed_coverage", "std"),
            mean_interval_width=("mean_interval_width", "mean"),
            n_values=("n_values", "first"),
            n_seeds=("seed", "nunique"),
        )
    )
    seed_summary.to_csv(table_dir / "conditional_conformal_seed_summary.csv", index=False)
    _plot_coverage(comparison, figure_dir)

    baseline = comparison[(comparison["method"] == "marginal_symmetric") & (comparison["nominal_coverage"] == 0.95)]
    adaptive = comparison[(comparison["method"] == "nodewise_risk_asymmetric") & (comparison["nominal_coverage"] == 0.95)]
    merged = baseline.merge(adaptive, on=["horizon_minutes", "seed", "condition"], suffixes=("_baseline", "_adaptive"))
    merged["coverage_improvement"] = merged["observed_coverage_adaptive"] - merged["observed_coverage_baseline"]
    merged.to_csv(table_dir / "conditional_conformal_95_improvement.csv", index=False)

    surcharge = adaptive[adaptive["condition"] == "surcharge"]
    mean_surcharge = float(surcharge["observed_coverage"].mean()) if not surcharge.empty else float("nan")
    minimum_surcharge = float(surcharge["observed_coverage"].min()) if not surcharge.empty else float("nan")
    retain_risk_title = bool(np.isfinite(mean_surcharge) and mean_surcharge >= 0.93 and minimum_surcharge >= 0.90)
    recommendation = {
        "status": "passed",
        "n_runs": len(run_summaries),
        "methods": methods,
        "nominal_levels": nominal_levels,
        "adaptive_95_surcharge_coverage_mean": mean_surcharge,
        "adaptive_95_surcharge_coverage_min": minimum_surcharge,
        "retain_risk_calibrated_in_title": retain_risk_title,
        "recommendation": (
            "Conditional calibration is sufficiently close to nominal across completed runs."
            if retain_risk_title
            else "Keep risk calibration as a secondary analysis or limitation; do not use risk-calibrated in the title."
        ),
    }
    (metric_dir / "conditional_conformal_recommendation.json").write_text(json.dumps(recommendation, indent=2), encoding="utf-8")
    (metric_dir / "conditional_conformal_completion.json").write_text(json.dumps({"status": "passed", "runs": run_summaries}, indent=2), encoding="utf-8")

    summary_lines = [
        "# Conditional Conformal Calibration",
        "",
        f"Completed runs: {len(run_summaries)}",
        f"Adaptive 95% surcharge coverage mean: {mean_surcharge:.6f}",
        f"Adaptive 95% surcharge coverage minimum: {minimum_surcharge:.6f}",
        f"Retain 'risk-calibrated' in title: {retain_risk_title}",
        "",
        recommendation["recommendation"],
        "",
        "The nodewise-risk method uses only current and predicted depth for regime assignment; future surcharge labels are used only for diagnostic evaluation.",
    ]
    (output_root / "CONDITIONAL_CONFORMAL_SUMMARY.md").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    print("ALL CONDITIONAL-CONFORMAL ANALYSES PASSED")


if __name__ == "__main__":
    main()
