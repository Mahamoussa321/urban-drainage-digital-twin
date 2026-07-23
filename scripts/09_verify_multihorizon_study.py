from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from _bootstrap import add_src_to_path

ROOT = add_src_to_path()


def _require(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config_path = ROOT / args.config
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    output_root = ROOT / config["paths"]["output_dir"]
    base_seed = int(config["seed"])
    horizons = [int(value) for value in config["forecast"]["horizons_minutes"]]
    robustness_horizon = int(config["robustness"]["horizon_minutes"])
    robustness_seeds = [int(value) for value in config["robustness"]["seeds"]]
    tolerance = float(config["verification"]["exact_mass_tolerance"])

    experiment_pairs = {(horizon, base_seed) for horizon in horizons}
    experiment_pairs.update((robustness_horizon, seed) for seed in robustness_seeds)
    verification_rows = []
    for horizon, seed in sorted(experiment_pairs):
        run = output_root / f"horizon_{horizon:03d}min" / f"seed_{seed}"
        completion_path = run / "metrics" / "completion.json"
        comparison_path = run / "tables" / "locked_test_model_comparison.csv"
        conditional_path = run / "tables" / "conditional_error_metrics.csv"
        conformal_path = run / "tables" / "conditional_conformal_coverage.csv"
        event_path = run / "tables" / "event_peak_metrics.csv"
        runtime_path = run / "tables" / "runtime_analysis.csv"
        for path in [
            completion_path,
            comparison_path,
            conditional_path,
            conformal_path,
            event_path,
            runtime_path,
        ]:
            _require(path)

        completion = json.loads(completion_path.read_text(encoding="utf-8"))
        if completion.get("status") != "passed":
            raise RuntimeError(f"Run is not passed: {completion_path}")
        comparison = pd.read_csv(comparison_path)
        required_models = {
            "persistence",
            "unconstrained_gnn",
            "soft_conservation_gnn",
            "exact_conservation_gnn",
            "unconstrained_posthoc_exact_projection",
        }
        if set(comparison["model"]) != required_models:
            raise RuntimeError(
                f"Unexpected model set for horizon={horizon}, seed={seed}: "
                f"{set(comparison['model'])}"
            )
        numeric = comparison.select_dtypes(include=[np.number])
        if not np.isfinite(numeric.to_numpy()).all():
            raise RuntimeError(f"Non-finite comparison values: {comparison_path}")
        exact = comparison[comparison["model"] == "exact_conservation_gnn"].iloc[0]
        posthoc = comparison[
            comparison["model"] == "unconstrained_posthoc_exact_projection"
        ].iloc[0]
        if float(exact["mass_residual_max_abs"]) > tolerance:
            raise RuntimeError(
                f"Exact residual exceeds tolerance at {horizon} min seed {seed}"
            )
        if float(posthoc["mass_residual_max_abs"]) > tolerance:
            raise RuntimeError(
                f"Posthoc residual exceeds tolerance at {horizon} min seed {seed}"
            )
        verification_rows.append(
            {
                "horizon_minutes": horizon,
                "seed": seed,
                "exact_mass_residual_max_abs": float(
                    exact["mass_residual_max_abs"]
                ),
                "posthoc_mass_residual_max_abs": float(
                    posthoc["mass_residual_max_abs"]
                ),
                "n_test_windows": int(exact["n_test_windows"]),
            }
        )

    table_dir = output_root / "publication_tables"
    figure_dir = output_root / "publication_figures"
    required_tables = [
        "multi_horizon_model_comparison.csv",
        "multi_horizon_conditional_errors.csv",
        "multi_horizon_surcharge_detection.csv",
        "multi_horizon_event_peaks.csv",
        "multi_horizon_conditional_conformal.csv",
        "multi_horizon_runtime.csv",
        "primary_horizon_seed_runs.csv",
        "primary_horizon_seed_summary.csv",
    ]
    required_figures = [
        "depth_rmse_by_horizon.png",
        "volume_rmse_by_horizon.png",
        "flow_rmse_by_horizon.png",
        "mass_residual_by_horizon.png",
        "rapid_rise_depth_rmse_by_horizon.png",
        "surcharge_f1_by_horizon.png",
        "primary_horizon_seed_robustness.png",
    ]
    for name in required_tables:
        _require(table_dir / name)
    for name in required_figures:
        _require(figure_dir / name)
    _require(output_root / "PUBLICATION_STRENGTHENING_SUMMARY.md")
    _require(output_root / "metrics" / "publication_aggregation.json")

    verification = {
        "status": "passed",
        "config": str(config_path),
        "n_experiments": len(verification_rows),
        "horizons_minutes": horizons,
        "robustness_horizon_minutes": robustness_horizon,
        "robustness_seeds": robustness_seeds,
        "exact_mass_tolerance": tolerance,
        "experiments": verification_rows,
        "publication_tables": required_tables,
        "publication_figures": required_figures,
    }
    output_file = output_root / "metrics" / "strengthening_verification.json"
    output_file.write_text(json.dumps(verification, indent=2), encoding="utf-8")
    print(json.dumps(verification, indent=2))
    print("ALL PUBLICATION-STRENGTHENING CHECKS PASSED")


if __name__ == "__main__":
    main()
