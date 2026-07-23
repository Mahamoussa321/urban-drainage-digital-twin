from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from _bootstrap import add_src_to_path

ROOT = add_src_to_path()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    output = ROOT / config["conditional_conformal"]["output_dir"]
    comparison_file = output / "publication_tables" / "conditional_conformal_method_comparison.csv"
    recommendation_file = output / "metrics" / "conditional_conformal_recommendation.json"
    completion_file = output / "metrics" / "conditional_conformal_completion.json"
    required = [comparison_file, recommendation_file, completion_file, output / "CONDITIONAL_CONFORMAL_SUMMARY.md"]
    for path in required:
        if not path.exists():
            raise FileNotFoundError(path)

    table = pd.read_csv(comparison_file)
    expected_methods = set(config["conditional_conformal"]["methods"])
    if set(table["method"].unique()) != expected_methods:
        raise RuntimeError("Conditional conformal method set is incomplete")
    if not {"all", "surcharge", "observed_overflow", "rapid_rise_q90"}.issubset(set(table["condition"].unique())):
        raise RuntimeError("Required diagnostic conditions are missing")
    all_rows = table[table["condition"] == "all"]
    if all_rows.empty or not np.isfinite(all_rows["observed_coverage"]).all():
        raise RuntimeError("Overall coverage is missing or non-finite")
    marginal = all_rows[all_rows["method"] == "marginal_symmetric"]
    if (marginal["observed_coverage"] < marginal["nominal_coverage"] - 0.03).any():
        raise RuntimeError("Marginal split-conformal coverage is more than 3 percentage points below nominal")
    if (table["mean_interval_width"] < 0).any():
        raise RuntimeError("Negative interval width detected")

    recommendation = json.loads(recommendation_file.read_text(encoding="utf-8"))
    verification = {
        "status": "passed",
        "n_rows": int(len(table)),
        "n_runs": int(table[["horizon_minutes", "seed"]].drop_duplicates().shape[0]),
        "horizons_minutes": sorted(int(v) for v in table["horizon_minutes"].unique()),
        "methods": sorted(expected_methods),
        "recommendation": recommendation,
    }
    target = output / "metrics" / "conditional_conformal_verification.json"
    target.write_text(json.dumps(verification, indent=2), encoding="utf-8")
    print(json.dumps(verification, indent=2))
    print("ALL CONDITIONAL-CONFORMAL CHECKS PASSED")


if __name__ == "__main__":
    main()
