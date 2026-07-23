from __future__ import annotations

import argparse
import json

import yaml

from _bootstrap import add_src_to_path

ROOT = add_src_to_path()

from urban_drainage_dt.swmm.array_runner import run_swmm_to_arrays


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config = yaml.safe_load((ROOT / args.config).read_text())
    prepared = ROOT / config["paths"]["prepared_dir"] / "Astlingen_prepared.inp"
    output_dir = ROOT / config["paths"]["simulation_dir"]
    simulation = config["simulation"]
    summary = run_swmm_to_arrays(
        prepared,
        output_dir=output_dir,
        record_interval_seconds=int(simulation["record_interval_seconds"]),
        save_engine_output=bool(simulation["save_engine_output"]),
    )
    print(json.dumps(summary, indent=2))
    print("ASTLINGEN HYDRAULIC ARRAY SIMULATION PASSED")


if __name__ == "__main__":
    main()
