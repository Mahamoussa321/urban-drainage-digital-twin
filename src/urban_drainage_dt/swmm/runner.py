from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class SwmmRunResult:
    node_timeseries: pd.DataFrame
    link_timeseries: pd.DataFrame
    node_metadata: pd.DataFrame
    link_metadata: pd.DataFrame
    summary: dict[str, Any]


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
            "swmm-toolkit is not installed. Run RUN_SWMM_STAGE.ps1."
        ) from exc

    return (
        solver,
        ObjectType,
        NodeProperty,
        LinkProperty,
        NodeResult,
        LinkResult,
    )


def run_swmm_simulation(
    input_file: Path,
    *,
    work_dir: Path,
    scenario_id: str,
    rainfall_multiplier: float,
    split: str,
    sample_every_steps: int = 5,
    save_engine_output: bool = False,
) -> SwmmRunResult:
    """Run one SWMM model and extract node/link hydraulic trajectories."""
    if sample_every_steps < 1:
        raise ValueError("sample_every_steps must be at least one")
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

    work_dir.mkdir(parents=True, exist_ok=True)
    report_file = work_dir / f"{scenario_id}.rpt"
    output_file = work_dir / f"{scenario_id}.out"

    opened = False
    started = False
    node_rows: list[dict[str, Any]] = []
    link_rows: list[dict[str, Any]] = []
    mass_balance: list[float] | None = None

    try:
        solver.swmm_open(
            str(input_file),
            str(report_file),
            str(output_file),
        )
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

        node_meta_rows = []
        for index, node_id in enumerate(node_ids):
            node_meta_rows.append(
                {
                    "node_index": index,
                    "node_id": node_id,
                    "node_type": str(solver.node_get_type(index).name),
                    "invert_elevation": float(
                        solver.node_get_parameter(
                            index,
                            NodeProperty.INVERT_ELEVATION,
                        )
                    ),
                    "full_depth": float(
                        solver.node_get_parameter(
                            index,
                            NodeProperty.FULL_DEPTH,
                        )
                    ),
                    "surcharge_depth": float(
                        solver.node_get_parameter(
                            index,
                            NodeProperty.SURCHARGE_DEPTH,
                        )
                    ),
                    "ponded_area": float(
                        solver.node_get_parameter(
                            index,
                            NodeProperty.POND_AREA,
                        )
                    ),
                }
            )

        link_meta_rows = []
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
                        solver.link_get_parameter(
                            index,
                            LinkProperty.OFFSET_1,
                        )
                    ),
                    "outlet_offset": float(
                        solver.link_get_parameter(
                            index,
                            LinkProperty.OFFSET_2,
                        )
                    ),
                    "flow_limit": float(
                        solver.link_get_parameter(
                            index,
                            LinkProperty.FLOW_LIMIT,
                        )
                    ),
                }
            )

        solver.swmm_start(1)
        started = True
        step_index = 0

        while True:
            elapsed_days = float(solver.swmm_step())
            should_record = (
                step_index % sample_every_steps == 0
                or elapsed_days <= 0
            )

            if should_record:
                year, month, day, hour, minute, second = (
                    solver.simulation_get_current_datetime()
                )
                timestamp = (
                    f"{int(year):04d}-{int(month):02d}-{int(day):02d} "
                    f"{int(hour):02d}:{int(minute):02d}:{int(second):02d}"
                )

                for index, node_id in enumerate(node_ids):
                    node_rows.append(
                        {
                            "scenario_id": scenario_id,
                            "split": split,
                            "rainfall_multiplier": rainfall_multiplier,
                            "step_index": step_index,
                            "elapsed_days": elapsed_days,
                            "timestamp": timestamp,
                            "node_index": index,
                            "node_id": node_id,
                            "depth": float(
                                solver.node_get_result(
                                    index,
                                    NodeResult.DEPTH,
                                )
                            ),
                            "head": float(
                                solver.node_get_result(
                                    index,
                                    NodeResult.HEAD,
                                )
                            ),
                            "volume": float(
                                solver.node_get_result(
                                    index,
                                    NodeResult.VOLUME,
                                )
                            ),
                            "total_inflow": float(
                                solver.node_get_result(
                                    index,
                                    NodeResult.TOTAL_INFLOW,
                                )
                            ),
                            "total_outflow": float(
                                solver.node_get_result(
                                    index,
                                    NodeResult.TOTAL_OUTFLOW,
                                )
                            ),
                            "overflow": float(
                                solver.node_get_result(
                                    index,
                                    NodeResult.FLOOD,
                                )
                            ),
                        }
                    )

                for index, link_id in enumerate(link_ids):
                    link_rows.append(
                        {
                            "scenario_id": scenario_id,
                            "split": split,
                            "rainfall_multiplier": rainfall_multiplier,
                            "step_index": step_index,
                            "elapsed_days": elapsed_days,
                            "timestamp": timestamp,
                            "link_index": index,
                            "link_id": link_id,
                            "flow": float(
                                solver.link_get_result(
                                    index,
                                    LinkResult.FLOW,
                                )
                            ),
                            "depth": float(
                                solver.link_get_result(
                                    index,
                                    LinkResult.DEPTH,
                                )
                            ),
                            "volume": float(
                                solver.link_get_result(
                                    index,
                                    LinkResult.VOLUME,
                                )
                            ),
                            "setting": float(
                                solver.link_get_result(
                                    index,
                                    LinkResult.SETTING,
                                )
                            ),
                            "froude": float(
                                solver.link_get_result(
                                    index,
                                    LinkResult.FROUDE,
                                )
                            ),
                        }
                    )

            step_index += 1
            if elapsed_days <= 0:
                break

        solver.swmm_end()
        started = False
        mass_balance = [
            float(value)
            for value in solver.swmm_get_mass_balance()
        ]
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

    node_frame = pd.DataFrame(node_rows)
    link_frame = pd.DataFrame(link_rows)
    node_metadata = pd.DataFrame(node_meta_rows)
    link_metadata = pd.DataFrame(link_meta_rows)

    summary = {
        "scenario_id": scenario_id,
        "split": split,
        "rainfall_multiplier": float(rainfall_multiplier),
        "swmm_version_integer": version,
        "n_nodes": n_nodes,
        "n_links": n_links,
        "simulation_steps": step_index,
        "sample_every_steps": sample_every_steps,
        "node_rows": int(node_frame.shape[0]),
        "link_rows": int(link_frame.shape[0]),
        "peak_node_depth": float(node_frame["depth"].max()),
        "peak_node_overflow": float(node_frame["overflow"].max()),
        "total_sampled_overflow": float(node_frame["overflow"].sum()),
        "peak_absolute_link_flow": float(link_frame["flow"].abs().max()),
        "runoff_mass_balance_error_percent": mass_balance[0],
        "flow_routing_mass_balance_error_percent": mass_balance[1],
        "quality_routing_mass_balance_error_percent": mass_balance[2],
    }

    if not save_engine_output:
        report_file.unlink(missing_ok=True)
        output_file.unlink(missing_ok=True)

    return SwmmRunResult(
        node_timeseries=node_frame,
        link_timeseries=link_frame,
        node_metadata=node_metadata,
        link_metadata=link_metadata,
        summary=summary,
    )
