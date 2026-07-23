from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

from _bootstrap import add_src_to_path

ROOT = add_src_to_path()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config_path = ROOT / args.config
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    output_root = ROOT / config["paths"]["output_dir"]
    completion_file = output_root / "metrics" / "bound_preserving_completion.json"
    if not completion_file.exists():
        raise FileNotFoundError(completion_file)
    completion = json.loads(completion_file.read_text(encoding="utf-8"))
    if completion.get("status") != "passed":
        raise RuntimeError("Bound-preserving completion marker is not passed")

    table_dir = output_root / "publication_tables"
    comparison = pd.read_csv(table_dir / "bound_preserving_model_comparison.csv")
    states = pd.read_csv(table_dir / "bound_preserving_state_diagnostics.csv")
    corrections = pd.read_csv(table_dir / "bound_preserving_correction_cost.csv")
    seed_summary = pd.read_csv(table_dir / "bound_preserving_60min_seed_summary.csv")
    expected_runs = int(completion["n_model_runs"])
    after = states[states["variant"] == "bound_preserving_exact"]
    if len(after) != expected_runs:
        raise RuntimeError(f"Expected {expected_runs} repaired rows, found {len(after)}")
    nonnegative_tolerance = float(config["verification"]["nonnegative_tolerance"])
    if float(after["minimum_depth"].min()) < -nonnegative_tolerance:
        raise RuntimeError("Negative depth remains after repair")
    if float(after["minimum_volume"].min()) < -nonnegative_tolerance:
        raise RuntimeError("Negative storage remains after repair")
    repaired_metrics = comparison[comparison["variant"] == "bound_preserving_exact"]
    mass_tolerance = float(config["verification"]["mass_residual_tolerance"])
    worst_mass = float(repaired_metrics["mass_residual_max_abs"].max())
    if worst_mass > mass_tolerance:
        raise RuntimeError(f"Mass residual {worst_mass} exceeds {mass_tolerance}")
    if len(corrections) != expected_runs:
        raise RuntimeError("Correction-cost table has unexpected row count")
    if seed_summary["n_seeds"].min() < 5:
        raise RuntimeError("Primary 60-minute robustness summary has fewer than five seeds")
    expected_horizons = set(config["verification"]["expected_horizons_minutes"])
    found_horizons = set(int(value) for value in repaired_metrics["horizon_minutes"].unique())
    if found_horizons != expected_horizons:
        raise RuntimeError(f"Horizon mismatch: {found_horizons} != {expected_horizons}")

    verification = {
        "status": "passed",
        "n_model_runs": expected_runs,
        "horizons_minutes": sorted(found_horizons),
        "models": sorted(repaired_metrics["base_model"].unique().tolist()),
        "worst_repaired_mass_residual": worst_mass,
        "minimum_repaired_depth": float(after["minimum_depth"].min()),
        "minimum_repaired_volume": float(after["minimum_volume"].min()),
        "negative_depth_count_after": int(after["negative_depth_count"].sum()),
        "negative_volume_count_after": int(after["negative_volume_count"].sum()),
        "five_seed_rows": int(len(seed_summary)),
        "recommendation": (
            "Use 'mass-conserving with nonnegative state predictions'. "
            "Do not claim complete hydraulic feasibility."
        ),
    }
    verification_path = output_root / "metrics" / "bound_preserving_verification.json"
    verification_path.write_text(json.dumps(verification, indent=2), encoding="utf-8")
    print(json.dumps(verification, indent=2))
    print("ALL BOUND-PRESERVING CHECKS PASSED")


if __name__ == "__main__":
    main()
