#!/usr/bin/env python3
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
    parser.add_argument("--mode", choices=("diagnostics", "quick", "full"), default="diagnostics")
    args = parser.parse_args()
    config = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    output = ROOT / config["paths"]["output_dir"]
    diagnostics = output / "metrics" / "saved_prediction_diagnostics_completion.json"
    if not diagnostics.exists():
        raise FileNotFoundError(diagnostics)
    diagnostic_payload = json.loads(diagnostics.read_text(encoding="utf-8"))
    if diagnostic_payload.get("status") != "passed":
        raise RuntimeError("Saved-prediction diagnostics did not pass")
    minimum = int(config["verification"]["minimum_main_figures"])
    if int(diagnostic_payload["n_png"]) < minimum or int(diagnostic_payload["n_pdf"]) < minimum:
        raise RuntimeError("Too few publication-upgrade figures were created")

    depth_volume = pd.read_csv(output / "publication_tables" / "depth_volume_consistency.csv")
    thinning = pd.read_csv(output / "publication_tables" / "thinned_conformal_sensitivity.csv")
    for frame, name in ((depth_volume, "depth-volume"), (thinning, "thinning")):
        numeric = frame.select_dtypes(include=[np.number])
        if numeric.empty or not np.isfinite(numeric.to_numpy()).all():
            raise RuntimeError(f"{name} table contains missing or non-finite numeric values")

    verification = {
        "status": "passed",
        "mode": args.mode,
        "diagnostic_figures": int(diagnostic_payload["n_png"]),
    }
    if args.mode != "diagnostics":
        baseline_dir = output / "baselines" / "publication_tables"
        runs = pd.read_csv(baseline_dir / "baseline_seed_runs.csv")
        expected = set(config["verification"]["required_baseline_models"])
        observed = set(runs["model"].astype(str))
        if not expected.issubset(observed):
            raise RuntimeError(f"Missing baseline models: {sorted(expected - observed)}")
        if not np.isfinite(runs.select_dtypes(include=[np.number]).to_numpy()).all():
            raise RuntimeError("Baseline table contains non-finite numeric values")
        verification["baseline_models"] = sorted(observed)
        verification["baseline_seeds"] = sorted(int(value) for value in runs["seed"].unique())
    metric_dir = output / "metrics"
    metric_dir.mkdir(parents=True, exist_ok=True)
    (metric_dir / "publication_upgrade_verification.json").write_text(
        json.dumps(verification, indent=2), encoding="utf-8"
    )
    print(json.dumps(verification, indent=2))
    print("PUBLICATION UPGRADE VERIFICATION PASSED")


if __name__ == "__main__":
    main()
