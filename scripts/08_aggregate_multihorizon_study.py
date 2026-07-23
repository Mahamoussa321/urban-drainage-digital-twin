from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from _bootstrap import add_src_to_path

ROOT = add_src_to_path()


def _read_required(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def _run_dir(output_root: Path, horizon: int, seed: int) -> Path:
    return output_root / f"horizon_{horizon:03d}min" / f"seed_{seed}"


def _ci95(values: pd.Series) -> float:
    finite = pd.to_numeric(values, errors="coerce").dropna()
    if len(finite) < 2:
        return float("nan")
    return float(1.96 * finite.std(ddof=1) / np.sqrt(len(finite)))


def _aggregate_seed_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    metric_columns = [
        column
        for column in frame.columns
        if column
        not in {
            "horizon_minutes",
            "seed",
            "model",
            "n_test_windows",
        }
        and pd.api.types.is_numeric_dtype(frame[column])
    ]
    rows: list[dict[str, Any]] = []
    for model, group in frame.groupby("model", sort=False):
        row: dict[str, Any] = {
            "model": model,
            "n_seeds": int(group["seed"].nunique()),
        }
        for metric in metric_columns:
            values = pd.to_numeric(group[metric], errors="coerce")
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_std"] = float(values.std(ddof=1))
            row[f"{metric}_ci95_half_width"] = _ci95(values)
        rows.append(row)
    return pd.DataFrame(rows)


def _make_figures(
    figure_dir: Path,
    multi_horizon: pd.DataFrame,
    conditional: pd.DataFrame,
    surcharge: pd.DataFrame,
    robustness_summary: pd.DataFrame,
) -> None:
    figure_dir.mkdir(parents=True, exist_ok=True)
    model_order = [
        "persistence",
        "unconstrained_gnn",
        "soft_conservation_gnn",
        "exact_conservation_gnn",
        "unconstrained_posthoc_exact_projection",
    ]

    for metric, ylabel, filename, logarithmic in [
        ("rmse_depth", "Locked-test depth RMSE", "depth_rmse_by_horizon.png", False),
        (
            "rmse_volume",
            "Locked-test volume RMSE",
            "volume_rmse_by_horizon.png",
            False,
        ),
        ("rmse_flow", "Interval-average flow RMSE", "flow_rmse_by_horizon.png", False),
        (
            "mass_residual_max_abs",
            "Maximum integrated continuity residual",
            "mass_residual_by_horizon.png",
            True,
        ),
    ]:
        plt.figure(figsize=(9, 5))
        for model in model_order:
            subset = multi_horizon[multi_horizon["model"] == model].sort_values(
                "horizon_minutes"
            )
            if subset.empty:
                continue
            values = subset[metric].to_numpy(float)
            if logarithmic:
                values = np.maximum(values, 1e-14)
            plt.plot(
                subset["horizon_minutes"],
                values,
                marker="o",
                label=model,
            )
        if logarithmic:
            plt.yscale("log")
        plt.xlabel("Forecast horizon (minutes)")
        plt.ylabel(ylabel)
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(figure_dir / filename, dpi=240)
        plt.close()

    rapid = conditional[
        (conditional["condition"] == "rapid_rise_q90")
        & (conditional["variable"] == "depth")
    ]
    if not rapid.empty:
        plt.figure(figsize=(9, 5))
        for model in model_order:
            subset = rapid[rapid["model"] == model].sort_values("horizon_minutes")
            if subset.empty:
                continue
            plt.plot(
                subset["horizon_minutes"],
                subset["rmse"],
                marker="o",
                label=model,
            )
        plt.xlabel("Forecast horizon (minutes)")
        plt.ylabel("Rapid-rise depth RMSE")
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(figure_dir / "rapid_rise_depth_rmse_by_horizon.png", dpi=240)
        plt.close()

    if not surcharge.empty:
        plt.figure(figsize=(9, 5))
        for model in model_order:
            subset = surcharge[surcharge["model"] == model].sort_values(
                "horizon_minutes"
            )
            if subset.empty:
                continue
            plt.plot(
                subset["horizon_minutes"],
                subset["f1"],
                marker="o",
                label=model,
            )
        plt.xlabel("Forecast horizon (minutes)")
        plt.ylabel("Surcharge-detection F1")
        plt.ylim(0, 1.02)
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(figure_dir / "surcharge_f1_by_horizon.png", dpi=240)
        plt.close()

    if not robustness_summary.empty and "rmse_depth_mean" in robustness_summary:
        plt.figure(figsize=(10, 5))
        x = np.arange(len(robustness_summary))
        error = robustness_summary["rmse_depth_ci95_half_width"].fillna(0.0)
        plt.bar(x, robustness_summary["rmse_depth_mean"], yerr=error, capsize=4)
        plt.xticks(x, robustness_summary["model"], rotation=20, ha="right")
        plt.ylabel("Mean depth RMSE with 95% CI")
        plt.tight_layout()
        plt.savefig(figure_dir / "primary_horizon_seed_robustness.png", dpi=240)
        plt.close()


def _markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "(no rows)"
    columns = [str(column) for column in frame.columns]
    rows = []
    rows.append("| " + " | ".join(columns) + " |")
    rows.append("| " + " | ".join(["---"] * len(columns)) + " |")
    for values in frame.itertuples(index=False, name=None):
        formatted = []
        for value in values:
            if isinstance(value, float):
                formatted.append(f"{value:.6g}" if np.isfinite(value) else "NA")
            else:
                formatted.append(str(value))
        rows.append("| " + " | ".join(formatted) + " |")
    return "\n".join(rows)


def _write_markdown_summary(
    path: Path,
    *,
    config: dict[str, Any],
    multi_horizon: pd.DataFrame,
    robustness: pd.DataFrame,
    conditional: pd.DataFrame,
    conformal: pd.DataFrame,
) -> None:
    exact = multi_horizon[multi_horizon["model"] == "exact_conservation_gnn"]
    persistence = multi_horizon[multi_horizon["model"] == "persistence"]
    soft = multi_horizon[multi_horizon["model"] == "soft_conservation_gnn"]
    lines = [
        "# Publication-strengthening experiment summary",
        "",
        "## Design",
        "",
        f"- Direct horizons: {config['forecast']['horizons_minutes']} minutes",
        f"- Primary robustness horizon: {config['robustness']['horizon_minutes']} minutes",
        f"- Robustness seeds: {config['robustness']['seeds']}",
        "- Exact conservation uses interval-averaged flow and external source.",
        "- Event analyses use calibration-derived thresholds and a locked test set.",
        "",
        "## Exact-conservation feasibility",
        "",
    ]
    if not exact.empty:
        for row in exact.sort_values("horizon_minutes").itertuples(index=False):
            lines.append(
                f"- {int(row.horizon_minutes)} min: maximum integrated residual "
                f"= {row.mass_residual_max_abs:.6e}."
            )
    lines.extend(["", "## Predictive comparisons", ""])
    for horizon in sorted(multi_horizon["horizon_minutes"].unique()):
        subset = multi_horizon[multi_horizon["horizon_minutes"] == horizon]
        if subset.empty:
            continue
        best_depth = subset.loc[subset["rmse_depth"].idxmin()]
        best_volume = subset.loc[subset["rmse_volume"].idxmin()]
        best_flow = subset.loc[subset["rmse_flow"].idxmin()]
        lines.extend(
            [
                f"### {int(horizon)} minutes",
                "",
                f"- Best depth RMSE: {best_depth['model']} ({best_depth['rmse_depth']:.6g}).",
                f"- Best volume RMSE: {best_volume['model']} ({best_volume['rmse_volume']:.6g}).",
                f"- Best flow RMSE: {best_flow['model']} ({best_flow['rmse_flow']:.6g}).",
                "",
            ]
        )
    lines.extend(["## Robustness", ""])
    if robustness.empty:
        lines.append("Robustness aggregation was not available.")
    else:
        lines.append(_markdown_table(robustness))
    lines.extend(["", "## Event-focused results", ""])
    rapid = conditional[
        (conditional["condition"] == "rapid_rise_q90")
        & (conditional["variable"] == "depth")
    ]
    if rapid.empty:
        lines.append("No rapid-rise rows were available.")
    else:
        for horizon in sorted(rapid["horizon_minutes"].unique()):
            subset = rapid[rapid["horizon_minutes"] == horizon]
            best = subset.loc[subset["rmse"].idxmin()]
            lines.append(
                f"- {int(horizon)} min rapid-rise depth RMSE leader: "
                f"{best['model']} ({best['rmse']:.6g})."
            )
    lines.extend(["", "## Conditional conformal coverage", ""])
    if conformal.empty:
        lines.append("No conformal rows were available.")
    else:
        selected = conformal[
            (conformal["nominal_coverage"] == 0.95)
            & (conformal["condition"].isin(["all", "rapid_rise_q90", "surcharge"]))
        ]
        lines.append(_markdown_table(selected))
    lines.extend(
        [
            "",
            "## Interpretation rule",
            "",
            "Claims should distinguish predictive accuracy from physical feasibility. "
            "The exact model may be preferred when integrated continuity and storage "
            "consistency are engineering requirements, even when another method has "
            "lower error for a specific variable or horizon.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config_path = ROOT / args.config
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    output_root = ROOT / config["paths"]["output_dir"]
    table_dir = output_root / "publication_tables"
    figure_dir = output_root / "publication_figures"
    metrics_dir = output_root / "metrics"
    for directory in [table_dir, figure_dir, metrics_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    base_seed = int(config["seed"])
    horizons = [int(value) for value in config["forecast"]["horizons_minutes"]]
    robustness_horizon = int(config["robustness"]["horizon_minutes"])
    robustness_seeds = [int(value) for value in config["robustness"]["seeds"]]

    comparison_frames = []
    conditional_frames = []
    surcharge_frames = []
    event_frames = []
    conformal_frames = []
    runtime_frames = []
    for horizon in horizons:
        run = _run_dir(output_root, horizon, base_seed)
        comparison_frames.append(
            _read_required(run / "tables" / "locked_test_model_comparison.csv")
        )
        conditional_frames.append(
            _read_required(run / "tables" / "conditional_error_metrics.csv")
        )
        surcharge_frames.append(
            _read_required(run / "tables" / "surcharge_detection_metrics.csv")
        )
        event_path = run / "tables" / "event_peak_metrics.csv"
        if event_path.exists() and event_path.stat().st_size > 1:
            event_frames.append(pd.read_csv(event_path))
        conformal_frames.append(
            _read_required(run / "tables" / "conditional_conformal_coverage.csv")
        )
        runtime_frames.append(
            _read_required(run / "tables" / "runtime_analysis.csv")
        )

    multi_horizon = pd.concat(comparison_frames, ignore_index=True)
    conditional = pd.concat(conditional_frames, ignore_index=True)
    surcharge = pd.concat(surcharge_frames, ignore_index=True)
    events = (
        pd.concat(event_frames, ignore_index=True)
        if event_frames
        else pd.DataFrame()
    )
    conformal = pd.concat(conformal_frames, ignore_index=True)
    runtime = pd.concat(runtime_frames, ignore_index=True)

    robustness_frames = []
    for seed in robustness_seeds:
        run = _run_dir(output_root, robustness_horizon, seed)
        robustness_frames.append(
            _read_required(run / "tables" / "locked_test_model_comparison.csv")
        )
    robustness_raw = pd.concat(robustness_frames, ignore_index=True)
    robustness_summary = _aggregate_seed_metrics(robustness_raw)
    robustness_summary.insert(0, "horizon_minutes", robustness_horizon)

    multi_horizon.to_csv(
        table_dir / "multi_horizon_model_comparison.csv", index=False
    )
    conditional.to_csv(
        table_dir / "multi_horizon_conditional_errors.csv", index=False
    )
    surcharge.to_csv(
        table_dir / "multi_horizon_surcharge_detection.csv", index=False
    )
    events.to_csv(table_dir / "multi_horizon_event_peaks.csv", index=False)
    conformal.to_csv(
        table_dir / "multi_horizon_conditional_conformal.csv", index=False
    )
    runtime.to_csv(table_dir / "multi_horizon_runtime.csv", index=False)
    robustness_raw.to_csv(
        table_dir / "primary_horizon_seed_runs.csv", index=False
    )
    robustness_summary.to_csv(
        table_dir / "primary_horizon_seed_summary.csv", index=False
    )

    _make_figures(
        figure_dir,
        multi_horizon,
        conditional,
        surcharge,
        robustness_summary,
    )
    _write_markdown_summary(
        output_root / "PUBLICATION_STRENGTHENING_SUMMARY.md",
        config=config,
        multi_horizon=multi_horizon,
        robustness=robustness_summary,
        conditional=conditional,
        conformal=conformal,
    )

    summary = {
        "status": "passed",
        "config": str(config_path),
        "horizons_minutes": horizons,
        "base_seed": base_seed,
        "robustness_horizon_minutes": robustness_horizon,
        "robustness_seeds": robustness_seeds,
        "n_multi_horizon_rows": int(len(multi_horizon)),
        "n_conditional_rows": int(len(conditional)),
        "n_event_rows": int(len(events)),
        "publication_tables": str(table_dir),
        "publication_figures": str(figure_dir),
    }
    (metrics_dir / "publication_aggregation.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("PUBLICATION-STRENGTHENING AGGREGATION PASSED")
    print(f"Tables:  {table_dir}")
    print(f"Figures: {figure_dir}")


if __name__ == "__main__":
    main()
