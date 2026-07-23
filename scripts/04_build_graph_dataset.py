from __future__ import annotations

import argparse
import json

import yaml

from _bootstrap import add_src_to_path

ROOT = add_src_to_path()

from urban_drainage_dt.graph.data import prepare_graph_model_data


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config = yaml.safe_load((ROOT / args.config).read_text())
    simulation_dir = ROOT / config["paths"]["simulation_dir"]
    output_dir = ROOT / config["paths"]["model_data_dir"]
    forecast = config["forecast"]
    prepared = prepare_graph_model_data(
        simulation_dir / "hydraulic_arrays.npz",
        simulation_dir / "graph_nodes.csv",
        simulation_dir / "graph_edges.csv",
        output_dir=output_dir,
        history_steps=int(forecast["history_steps"]),
        node_input_features=list(forecast["node_input_features"]),
        edge_input_features=list(forecast["edge_input_features"]),
        train_fraction=float(forecast["train_fraction"]),
        validation_fraction=float(forecast["validation_fraction"]),
        calibration_fraction=float(forecast["calibration_fraction"]),
        purge_steps=int(forecast["purge_steps"]),
        max_windows=(
            None
            if forecast.get("max_windows_per_split") is None
            else int(forecast["max_windows_per_split"])
        ),
        seed=int(config["seed"]),
    )
    print(json.dumps(prepared.manifest, indent=2))
    print("ASTLINGEN GRAPH DATASET PREPARATION PASSED")


if __name__ == "__main__":
    main()
