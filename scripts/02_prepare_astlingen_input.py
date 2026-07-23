from __future__ import annotations

import argparse
import json

import yaml

from _bootstrap import add_src_to_path

ROOT = add_src_to_path()

from urban_drainage_dt.swmm.astlingen import prepare_astlingen_input


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config = yaml.safe_load((ROOT / args.config).read_text())
    source_dir = ROOT / config["paths"]["source_dir"]
    prepared_dir = ROOT / config["paths"]["prepared_dir"]
    simulation = config["simulation"]
    result = prepare_astlingen_input(
        source_dir / "Astlingen_SWMM.inp",
        prepared_dir / "Astlingen_prepared.inp",
        start_date=str(simulation["start_date"]),
        end_date=str(simulation["end_date"]),
        report_step=str(simulation["report_step"]),
        routing_step=str(simulation["routing_step"]),
        threads=int(simulation["threads"]),
    )
    print(json.dumps(result, indent=2))
    print("ASTLINGEN INPUT PREPARATION PASSED")


if __name__ == "__main__":
    main()
