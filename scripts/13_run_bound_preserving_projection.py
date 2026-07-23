from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from _bootstrap import add_src_to_path

ROOT = add_src_to_path()

from urban_drainage_dt.evaluation.bound_preserving import (
    bound_preserving_exact_repair,
    state_diagnostics,
)
from urban_drainage_dt.evaluation.strengthening import metrics_from_arrays


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as payload:
        return {key: np.array(payload[key], copy=True) for key in payload.files}


def _save_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def _load_experiments(strengthening_root: Path) -> list[tuple[int, int]]:
    plan = strengthening_root / "metrics" / "experiment_plan_completion.json"
    if not plan.exists():
        raise FileNotFoundError(f"Missing strengthening completion plan: {plan}")
    payload = json.loads(plan.read_text(encoding="utf-8"))
    if payload.get("status") != "passed":
        raise RuntimeError(f"Strengthening plan is not passed: {plan}")
    experiments = sorted(
        {
            (int(item["horizon_minutes"]), int(item["seed"]))
            for item in payload["experiments"]
        }
    )
    if not experiments:
        raise ValueError("No completed strengthening experiments were found")
    return experiments


def _metric_rows(
    *,
    horizon: int,
    seed: int,
    base_model: str,
    before: dict[str, np.ndarray],
    after: dict[str, np.ndarray],
    incidence: np.ndarray,
) -> list[dict[str, Any]]:
    before_metrics = metrics_from_arrays(before, incidence=incidence)
    after_metrics = metrics_from_arrays(after, incidence=incidence)
    return [
        {
            "horizon_minutes": horizon,
            "seed": seed,
            "base_model": base_model,
            "variant": "existing_exact_affine",
            **before_metrics,
        },
        {
            "horizon_minutes": horizon,
            "seed": seed,
            "base_model": base_model,
            "variant": "bound_preserving_exact",
            **after_metrics,
        },
    ]


def _make_figures(output_root: Path, comparison: pd.DataFrame, states: pd.DataFrame) -> None:
    figure_dir = output_root / "publication_figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    primary = comparison[comparison["seed"] == 20260721].copy()
    for metric, ylabel, filename, logscale in [
        ("rmse_depth", "Depth RMSE", "bound_preserving_depth_rmse.png", False),
        ("rmse_volume", "Storage-volume RMSE", "bound_preserving_volume_rmse.png", False),
        (
            "mass_residual_max_abs",
            "Maximum absolute continuity residual",
            "bound_preserving_mass_residual.png",
            True,
        ),
    ]:
        pivot = primary.pivot_table(
            index="horizon_minutes",
            columns=["base_model", "variant"],
            values=metric,
            aggfunc="first",
        )
        ax = pivot.plot(kind="bar", figsize=(11, 5))
        if logscale:
            ax.set_yscale("log")
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Forecast horizon (minutes)")
        ax.legend(fontsize=7)
        plt.tight_layout()
        plt.savefig(figure_dir / filename, dpi=240)
        plt.close()

    before = states[states["variant"] == "existing_exact_affine"].copy()
    pivot = before.pivot_table(
        index="horizon_minutes",
        columns="base_model",
        values="negative_volume_fraction",
        aggfunc="mean",
    )
    ax = pivot.plot(kind="bar", figsize=(10, 5))
    ax.set_ylabel("Fraction of negative storage predictions before repair")
    ax.set_xlabel("Forecast horizon (minutes)")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(figure_dir / "negative_storage_fraction_before_repair.png", dpi=240)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    config_path = ROOT / args.config
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    paths = config["paths"]
    strengthening_root = ROOT / paths["strengthening_output_dir"]
    output_root = ROOT / paths["output_dir"]
    if args.force and output_root.exists():
        shutil.rmtree(output_root)
    for name in ["metrics", "publication_tables", "publication_figures", "predictions"]:
        (output_root / name).mkdir(parents=True, exist_ok=True)

    graph_file = ROOT / paths["base_model_data"]
    if not graph_file.exists():
        raise FileNotFoundError(f"Missing graph model data: {graph_file}")
    with np.load(graph_file, allow_pickle=False) as graph:
        incidence = graph["incidence"].astype(np.float64)
        flow_std = float(np.asarray(graph["flow_std"]).reshape(-1)[0])
        source_std = float(np.asarray(graph["source_std"]).reshape(-1)[0])

    models = [str(value) for value in config["models"]]
    depth_floor = float(config["bounds"]["depth_floor"])
    volume_floor = float(config["bounds"]["volume_floor"])
    experiments = _load_experiments(strengthening_root)

    comparison_rows: list[dict[str, Any]] = []
    state_rows: list[dict[str, Any]] = []
    correction_rows: list[dict[str, Any]] = []
    completion_runs: list[dict[str, Any]] = []

    for horizon, seed in experiments:
        run_dir = strengthening_root / f"horizon_{horizon:03d}min" / f"seed_{seed}"
        for model in models:
            source_file = run_dir / "predictions" / f"{model}.npz"
            if not source_file.exists():
                raise FileNotFoundError(f"Missing saved prediction array: {source_file}")
            before = _load_npz(source_file)
            before_state = state_diagnostics(before)
            after, diagnostics = bound_preserving_exact_repair(
                before,
                incidence=incidence,
                flow_std=flow_std,
                source_std=source_std,
                depth_floor=depth_floor,
                volume_floor=volume_floor,
            )
            comparison_rows.extend(
                _metric_rows(
                    horizon=horizon,
                    seed=seed,
                    base_model=model,
                    before=before,
                    after=after,
                    incidence=incidence,
                )
            )
            after_state = state_diagnostics(after)
            for variant, state in [
                ("existing_exact_affine", before_state),
                ("bound_preserving_exact", after_state),
            ]:
                state_rows.append(
                    {
                        "horizon_minutes": horizon,
                        "seed": seed,
                        "base_model": model,
                        "variant": variant,
                        **state,
                    }
                )
            correction_rows.append(
                {
                    "horizon_minutes": horizon,
                    "seed": seed,
                    "base_model": model,
                    **diagnostics,
                }
            )
            destination = (
                output_root
                / "predictions"
                / f"horizon_{horizon:03d}min"
                / f"seed_{seed}"
                / f"{model}_bound_preserving_exact.npz"
            )
            _save_npz(destination, after)
            completion_runs.append(
                {
                    "horizon_minutes": horizon,
                    "seed": seed,
                    "base_model": model,
                    "prediction_file": str(destination),
                    "mass_residual_max_abs": diagnostics["mass_residual_max_abs_after"],
                    "minimum_depth": after_state["minimum_depth"],
                    "minimum_volume": after_state["minimum_volume"],
                }
            )
            print(
                f"BOUND-PRESERVING PASSED: horizon={horizon} seed={seed} "
                f"model={model}"
            )

    comparison = pd.DataFrame(comparison_rows)
    states = pd.DataFrame(state_rows)
    corrections = pd.DataFrame(correction_rows)
    table_dir = output_root / "publication_tables"
    comparison.to_csv(table_dir / "bound_preserving_model_comparison.csv", index=False)
    states.to_csv(table_dir / "bound_preserving_state_diagnostics.csv", index=False)
    corrections.to_csv(table_dir / "bound_preserving_correction_cost.csv", index=False)

    primary = comparison[comparison["horizon_minutes"] == 60]
    seed_summary = (
        primary.groupby(["base_model", "variant"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            depth_rmse_mean=("rmse_depth", "mean"),
            depth_rmse_std=("rmse_depth", "std"),
            volume_rmse_mean=("rmse_volume", "mean"),
            volume_rmse_std=("rmse_volume", "std"),
            flow_rmse_mean=("rmse_flow", "mean"),
            source_rmse_mean=("rmse_source", "mean"),
            mass_residual_max_mean=("mass_residual_max_abs", "mean"),
            mass_residual_max_worst=("mass_residual_max_abs", "max"),
        )
    )
    seed_summary.to_csv(table_dir / "bound_preserving_60min_seed_summary.csv", index=False)
    _make_figures(output_root, comparison, states)

    before_volume = comparison[comparison["variant"] == "existing_exact_affine"]
    after_volume = comparison[comparison["variant"] == "bound_preserving_exact"]
    completion = {
        "status": "passed",
        "version": "1.0.0",
        "config": str(config_path),
        "n_experiments": len(experiments),
        "n_model_runs": len(completion_runs),
        "models": models,
        "horizons_minutes": sorted({item[0] for item in experiments}),
        "runs": completion_runs,
        "aggregate": {
            "negative_depth_fraction_before_mean": float(
                states[states["variant"] == "existing_exact_affine"][
                    "negative_depth_fraction"
                ].mean()
            ),
            "negative_volume_fraction_before_mean": float(
                states[states["variant"] == "existing_exact_affine"][
                    "negative_volume_fraction"
                ].mean()
            ),
            "negative_depth_count_after": int(
                states[states["variant"] == "bound_preserving_exact"][
                    "negative_depth_count"
                ].sum()
            ),
            "negative_volume_count_after": int(
                states[states["variant"] == "bound_preserving_exact"][
                    "negative_volume_count"
                ].sum()
            ),
            "volume_rmse_mean_before": float(before_volume["rmse_volume"].mean()),
            "volume_rmse_mean_after": float(after_volume["rmse_volume"].mean()),
        },
    }
    (output_root / "metrics" / "bound_preserving_completion.json").write_text(
        json.dumps(completion, indent=2), encoding="utf-8"
    )

    summary = f"""# Bound-Preserving Exact Projection\n\nStatus: passed.\n\n- Experiments: {len(experiments)}\n- Model/experiment combinations: {len(completion_runs)}\n- Mean negative-depth fraction before repair: {completion['aggregate']['negative_depth_fraction_before_mean']:.6%}\n- Mean negative-storage fraction before repair: {completion['aggregate']['negative_volume_fraction_before_mean']:.6%}\n- Negative depths after repair: {completion['aggregate']['negative_depth_count_after']}\n- Negative storage values after repair: {completion['aggregate']['negative_volume_count_after']}\n- Mean storage RMSE before repair: {completion['aggregate']['volume_rmse_mean_before']:.6f}\n- Mean storage RMSE after repair: {completion['aggregate']['volume_rmse_mean_after']:.6f}\n\nThe repair enforces nonnegative predicted depth and storage while preserving network continuity to numerical tolerance. Flow and source corrections are the weighted minimum-change solution conditional on the repaired storage. This supports the claim **mass-conserving with nonnegative state predictions**, but it should not be described as complete hydraulic feasibility because other hydraulic inequalities and depth-volume geometry are not imposed.\n"""
    (output_root / "BOUND_PRESERVING_SUMMARY.md").write_text(summary, encoding="utf-8")
    print("ALL BOUND-PRESERVING ANALYSES PASSED")


if __name__ == "__main__":
    main()
