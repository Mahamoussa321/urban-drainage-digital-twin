from __future__ import annotations

import argparse
import json

import pandas as pd
import yaml

from _bootstrap import add_src_to_path

ROOT = add_src_to_path()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config = yaml.safe_load((ROOT / args.config).read_text())
    output_dir = ROOT / config["paths"]["output_dir"]
    simulation_dir = ROOT / config["paths"]["simulation_dir"]
    model_data_dir = ROOT / config["paths"]["model_data_dir"]

    required = [
        simulation_dir / "hydraulic_arrays.npz",
        simulation_dir / "graph_nodes.csv",
        simulation_dir / "graph_edges.csv",
        simulation_dir / "simulation_summary.json",
        model_data_dir / "graph_model_data.npz",
        model_data_dir / "graph_dataset_manifest.json",
        output_dir / "tables" / "locked_test_model_comparison.csv",
        output_dir / "metrics" / "graph_model_run_summary.json",
        output_dir / "metrics" / "depth_conformal_calibration.json",
        output_dir / "predictions" / "critical_node_locked_test_predictions.csv",
        output_dir / "figures" / "locked_test_depth_rmse.png",
        output_dir / "figures" / "locked_test_mass_residual.png",
        output_dir / "figures" / "training_validation_loss.png",
        output_dir / "figures" / "critical_node_depth_hydrograph.png",
    ]
    missing = [str(path.relative_to(ROOT)) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required outputs: {missing}")

    comparison = pd.read_csv(
        output_dir / "tables" / "locked_test_model_comparison.csv"
    )
    required_models = set(config["verification"]["require_models"])
    observed_models = set(comparison["model"].astype(str))
    if not required_models.issubset(observed_models):
        raise AssertionError(
            f"Missing models: {sorted(required_models - observed_models)}"
        )
    if comparison.isna().any().any():
        raise AssertionError("Comparison table contains missing values")

    exact = comparison.loc[
        comparison["model"] == "exact_conservation_gnn"
    ].iloc[0]
    tolerance = float(config["verification"]["exact_mass_tolerance"])
    if float(exact["mass_residual_max_abs"]) > tolerance:
        raise AssertionError(
            f"Exact model mass residual {exact['mass_residual_max_abs']} "
            f"exceeds tolerance {tolerance}"
        )

    simulation = json.loads(
        (simulation_dir / "simulation_summary.json").read_text()
    )
    dataset = json.loads(
        (model_data_dir / "graph_dataset_manifest.json").read_text()
    )
    result = {
        "status": "passed",
        "mode": config["mode"],
        "n_nodes": simulation["n_nodes"],
        "n_links": simulation["n_links"],
        "n_hydraulic_records": simulation["n_records"],
        "splits": dataset["splits"],
        "models": sorted(observed_models),
        "exact_mass_residual_max_abs": float(exact["mass_residual_max_abs"]),
        "exact_mass_tolerance": tolerance,
    }
    verification_file = output_dir / "metrics" / "stage_verification.json"
    verification_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print("ALL ASTLINGEN GRAPH-MODEL STAGE CHECKS PASSED")


if __name__ == "__main__":
    main()
