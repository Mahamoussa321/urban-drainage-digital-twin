from __future__ import annotations

import json
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from urban_drainage_dt.swmm.astlingen import parse_coordinates


NODE_FEATURE_NAMES = [
    "depth",
    "head",
    "volume",
    "total_inflow",
    "total_outflow",
    "overflow",
]
LINK_FEATURE_NAMES = [
    "flow",
    "depth",
    "volume",
    "setting",
    "froude",
]


@contextmanager
def _working_directory(path: Path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def _import_toolkit():
    try:
        from swmm.toolkit import solver
        from swmm.toolkit.shared_enum import (
            LinkProperty,
            LinkResult,
            NodeProperty,
            NodeResult,
            ObjectType,
        )
    except ImportError as exc:
        raise RuntimeError(
            "swmm-toolkit is not installed. Run the PowerShell stage script."
        ) from exc
    return solver, ObjectType, NodeProperty, LinkProperty, NodeResult, LinkResult


def _timestamp_string(solver) -> str:
    year, month, day, hour, minute, second = solver.simulation_get_current_datetime()
    return (
        f"{int(year):04d}-{int(month):02d}-{int(day):02d}T"
        f"{int(hour):02d}:{int(minute):02d}:{int(second):02d}"
    )


def run_swmm_to_arrays(
    input_file: Path,
    *,
    output_dir: Path,
    record_interval_seconds: int = 300,
    save_engine_output: bool = False,
) -> dict[str, Any]:
    """Run SWMM and store compact fixed-interval node/link arrays.

    The simulator may take variable routing steps. A record is written whenever
    the simulated time reaches the next requested fixed interval.
    """
    if record_interval_seconds < 1:
        raise ValueError("record_interval_seconds must be positive")
    input_file = input_file.resolve()
    if not input_file.exists():
        raise FileNotFoundError(input_file)

    (
        solver,
        ObjectType,
        NodeProperty,
        LinkProperty,
        NodeResult,
        LinkResult,
    ) = _import_toolkit()

    output_dir.mkdir(parents=True, exist_ok=True)
    report_file = output_dir / "astlingen.rpt"
    binary_output = output_dir / "astlingen.out"

    opened = False
    started = False
    timestamps: list[str] = []
    elapsed_seconds_records: list[float] = []
    node_records: list[np.ndarray] = []
    link_records: list[np.ndarray] = []
    mass_balance: list[float] | None = None

    with _working_directory(input_file.parent):
        try:
            solver.swmm_open(str(input_file), str(report_file), str(binary_output))
            opened = True
            version = int(solver.swmm_get_version())
            n_nodes = int(solver.project_get_count(ObjectType.NODE))
            n_links = int(solver.project_get_count(ObjectType.LINK))
            node_ids = [
                str(solver.project_get_id(ObjectType.NODE, index))
                for index in range(n_nodes)
            ]
            link_ids = [
                str(solver.project_get_id(ObjectType.LINK, index))
                for index in range(n_links)
            ]

            coordinates = parse_coordinates(input_file)
            node_meta_rows: list[dict[str, Any]] = []
            for index, node_id in enumerate(node_ids):
                x, y = coordinates.get(node_id, (float("nan"), float("nan")))
                node_meta_rows.append(
                    {
                        "node_index": index,
                        "node_id": node_id,
                        "node_type": str(solver.node_get_type(index).name),
                        "invert_elevation": float(
                            solver.node_get_parameter(index, NodeProperty.INVERT_ELEVATION)
                        ),
                        "full_depth": float(
                            solver.node_get_parameter(index, NodeProperty.FULL_DEPTH)
                        ),
                        "surcharge_depth": float(
                            solver.node_get_parameter(index, NodeProperty.SURCHARGE_DEPTH)
                        ),
                        "ponded_area": float(
                            solver.node_get_parameter(index, NodeProperty.POND_AREA)
                        ),
                        "x": x,
                        "y": y,
                    }
                )

            link_meta_rows: list[dict[str, Any]] = []
            for index, link_id in enumerate(link_ids):
                source_index, target_index = solver.link_get_connections(index)
                link_meta_rows.append(
                    {
                        "link_index": index,
                        "link_id": link_id,
                        "link_type": str(solver.link_get_type(index).name),
                        "source_node_index": int(source_index),
                        "target_node_index": int(target_index),
                        "source_node_id": node_ids[int(source_index)],
                        "target_node_id": node_ids[int(target_index)],
                        "direction": int(solver.link_get_direction(index)),
                        "inlet_offset": float(
                            solver.link_get_parameter(index, LinkProperty.OFFSET_1)
                        ),
                        "outlet_offset": float(
                            solver.link_get_parameter(index, LinkProperty.OFFSET_2)
                        ),
                        "flow_limit": float(
                            solver.link_get_parameter(index, LinkProperty.FLOW_LIMIT)
                        ),
                    }
                )

            solver.swmm_start(1)
            started = True
            next_record_seconds = 0.0
            simulation_steps = 0

            while True:
                elapsed_days = float(solver.swmm_step())
                elapsed_seconds = max(0.0, elapsed_days * 86400.0)
                is_finished = elapsed_days <= 0

                if elapsed_seconds + 1e-6 >= next_record_seconds or is_finished:
                    node_matrix = np.empty(
                        (n_nodes, len(NODE_FEATURE_NAMES)), dtype=np.float32
                    )
                    for index in range(n_nodes):
                        node_matrix[index] = [
                            solver.node_get_result(index, NodeResult.DEPTH),
                            solver.node_get_result(index, NodeResult.HEAD),
                            solver.node_get_result(index, NodeResult.VOLUME),
                            solver.node_get_result(index, NodeResult.TOTAL_INFLOW),
                            solver.node_get_result(index, NodeResult.TOTAL_OUTFLOW),
                            solver.node_get_result(index, NodeResult.FLOOD),
                        ]

                    link_matrix = np.empty(
                        (n_links, len(LINK_FEATURE_NAMES)), dtype=np.float32
                    )
                    for index in range(n_links):
                        link_matrix[index] = [
                            solver.link_get_result(index, LinkResult.FLOW),
                            solver.link_get_result(index, LinkResult.DEPTH),
                            solver.link_get_result(index, LinkResult.VOLUME),
                            solver.link_get_result(index, LinkResult.SETTING),
                            solver.link_get_result(index, LinkResult.FROUDE),
                        ]

                    timestamps.append(_timestamp_string(solver))
                    elapsed_seconds_records.append(elapsed_seconds)
                    node_records.append(node_matrix)
                    link_records.append(link_matrix)
                    while next_record_seconds <= elapsed_seconds + 1e-6:
                        next_record_seconds += record_interval_seconds

                simulation_steps += 1
                if is_finished:
                    break

            solver.swmm_end()
            started = False
            mass_balance = [float(value) for value in solver.swmm_get_mass_balance()]
            solver.swmm_report()

        finally:
            if started:
                try:
                    solver.swmm_end()
                except Exception:
                    pass
            if opened:
                try:
                    solver.swmm_close()
                except Exception:
                    pass

    node_array = np.stack(node_records, axis=0)
    link_array = np.stack(link_records, axis=0)
    elapsed_array = np.asarray(elapsed_seconds_records, dtype=np.float64)
    timestamp_array = np.asarray(timestamps, dtype="U19")

    np.savez_compressed(
        output_dir / "hydraulic_arrays.npz",
        timestamps=timestamp_array,
        elapsed_seconds=elapsed_array,
        node_values=node_array,
        link_values=link_array,
        node_feature_names=np.asarray(NODE_FEATURE_NAMES, dtype="U32"),
        link_feature_names=np.asarray(LINK_FEATURE_NAMES, dtype="U32"),
        node_ids=np.asarray(node_ids, dtype="U64"),
        link_ids=np.asarray(link_ids, dtype="U64"),
    )
    pd.DataFrame(node_meta_rows).to_csv(output_dir / "graph_nodes.csv", index=False)
    pd.DataFrame(link_meta_rows).to_csv(output_dir / "graph_edges.csv", index=False)

    summary = {
        "status": "passed",
        "input_file": str(input_file),
        "swmm_version_integer": version,
        "n_nodes": n_nodes,
        "n_links": n_links,
        "simulation_steps": simulation_steps,
        "n_records": int(node_array.shape[0]),
        "record_interval_seconds": record_interval_seconds,
        "peak_node_depth": float(np.nanmax(node_array[:, :, 0])),
        "peak_node_overflow": float(np.nanmax(node_array[:, :, 5])),
        "peak_absolute_link_flow": float(np.nanmax(np.abs(link_array[:, :, 0]))),
        "runoff_mass_balance_error_percent": mass_balance[0],
        "flow_routing_mass_balance_error_percent": mass_balance[1],
        "quality_routing_mass_balance_error_percent": mass_balance[2],
        "files": {
            "arrays": "hydraulic_arrays.npz",
            "nodes": "graph_nodes.csv",
            "edges": "graph_edges.csv",
        },
    }
    (output_dir / "simulation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    if not save_engine_output:
        report_file.unlink(missing_ok=True)
        binary_output.unlink(missing_ok=True)
    return summary
