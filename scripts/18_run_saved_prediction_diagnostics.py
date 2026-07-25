#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from _bootstrap import add_src_to_path

ROOT = add_src_to_path()

from urban_drainage_dt.evaluation.conditional_conformal import (  # noqa: E402
    build_risk_calibration,
    construct_intervals,
    diagnostic_conditions,
)
from urban_drainage_dt.evaluation.publication_upgrade import (  # noqa: E402
    empirical_depth_volume_consistency,
    thinned_conformal_sensitivity,
)

MODEL_LABELS = {
    "persistence": "Persistence",
    "unconstrained_gnn": "Unconstrained GNN",
    "soft_conservation_gnn": "Soft-conservation GNN",
    "exact_conservation_gnn": "Exact-conservation GNN",
    "unconstrained_posthoc_exact_projection": "Post-hoc exact projection",
    "temporal_gru": "Temporal GRU",
    "temporal_gru_posthoc_exact_projection": "Temporal GRU + projection",
    "gcn_gru": "GCN-GRU",
    "gcn_gru_posthoc_exact_projection": "GCN-GRU + projection",
}


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as payload:
        return {key: payload[key] for key in payload.files}


def _save(fig: plt.Figure, output: Path, stem: str) -> None:
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / f"{stem}.png", dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(output / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _clean(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(alpha=0.25)


def _pareto_figure(table: pd.DataFrame, output: Path, seed: int) -> None:
    data = table[table["seed"] == seed].copy()
    fig, ax = plt.subplots(figsize=(8.2, 5.4), constrained_layout=True)
    horizons = sorted(data["horizon_minutes"].unique())
    markers = ["o", "s", "D", "^"]
    for marker, horizon in zip(markers, horizons):
        subset = data[data["horizon_minutes"] == horizon]
        ax.scatter(
            np.maximum(subset["mass_residual_max_abs"], 1e-8),
            subset["rmse_depth"],
            s=72,
            marker=marker,
            label=f"{int(horizon)} min",
        )
        for _, row in subset.iterrows():
            ax.annotate(
                MODEL_LABELS.get(str(row["model"]), str(row["model"])),
                (max(float(row["mass_residual_max_abs"]), 1e-8), float(row["rmse_depth"])),
                xytext=(4, 4),
                textcoords="offset points",
                fontsize=6.8,
                alpha=0.88,
            )
    ax.set_xscale("log")
    ax.set_xlabel("Maximum integrated continuity residual (m³, log scale)")
    ax.set_ylabel("Locked-test depth RMSE (m)")
    ax.set_title("Accuracy-conservation trade-off")
    _clean(ax)
    ax.legend(frameon=False, title="Forecast horizon")
    _save(fig, output, "Figure_U1_accuracy_conservation_pareto")


def _event_peak_figure(table: pd.DataFrame, output: Path, seed: int) -> None:
    data = table[
        (table["seed"] == seed)
        & (table["model"].isin(["persistence", "unconstrained_gnn", "exact_conservation_gnn"]))
    ].copy()
    fig, ax = plt.subplots(figsize=(7.1, 5.5), constrained_layout=True)
    for model, group in data.groupby("model", sort=False):
        ax.scatter(
            group["true_peak_depth"],
            group["predicted_peak_depth"],
            s=25,
            alpha=0.6,
            label=MODEL_LABELS.get(model, model),
        )
    limit = float(max(data["true_peak_depth"].max(), data["predicted_peak_depth"].max()))
    ax.plot([0, limit], [0, limit], linestyle="--", linewidth=1.2, label="Identity")
    ax.set_xlim(0, limit * 1.03)
    ax.set_ylim(0, limit * 1.03)
    ax.set_xlabel("Observed event peak depth (m)")
    ax.set_ylabel("Predicted event peak depth (m)")
    ax.set_title("Storm-event peak-depth fidelity")
    _clean(ax)
    ax.legend(frameon=False)
    _save(fig, output, "Figure_U2_event_peak_scatter")


def _correction_figure(table: pd.DataFrame, output: Path, seed: int) -> None:
    data = table[table["seed"] == seed].copy()
    metrics = [
        "depth_correction_rmse",
        "volume_correction_rmse",
        "flow_correction_rmse",
        "source_correction_rmse",
    ]
    labels = ["Depth", "Storage volume", "Link flow", "External source"]
    long = data.melt(
        id_vars=["horizon_minutes", "base_model"],
        value_vars=metrics,
        var_name="quantity",
        value_name="correction_rmse",
    )
    long["quantity"] = long["quantity"].map(dict(zip(metrics, labels)))
    fig, ax = plt.subplots(figsize=(8.2, 5.4), constrained_layout=True)
    x = np.arange(len(labels))
    horizons = sorted(long["horizon_minutes"].unique())
    width = 0.18
    for index, horizon in enumerate(horizons):
        subset = long[
            (long["horizon_minutes"] == horizon)
            & (long["base_model"] == "exact_conservation_gnn")
        ].set_index("quantity").reindex(labels)
        ax.bar(
            x + (index - (len(horizons) - 1) / 2) * width,
            subset["correction_rmse"],
            width=width,
            label=f"{int(horizon)} min",
        )
    ax.set_yscale("log")
    ax.set_xticks(x, labels, rotation=15, ha="right")
    ax.set_ylabel("Bound-preserving correction RMSE (physical units, log scale)")
    ax.set_title("Where the admissibility repair changes the forecast")
    _clean(ax)
    ax.legend(frameon=False, title="Forecast horizon")
    _save(fig, output, "Figure_U3_projection_correction_attribution")


def _coverage_heatmap(table: pd.DataFrame, output: Path, seed: int) -> None:
    conditions = ["all", "rapid_rise_q90", "extreme_depth_q90", "surcharge", "observed_overflow"]
    labels = ["All", "Rapid rise", "Extreme depth", "Surcharge", "Observed overflow"]
    data = table[
        (table["seed"] == seed)
        & (table["nominal_coverage"] == 0.95)
        & (table["method"] == "nodewise_risk_asymmetric")
    ].copy()
    pivot = data.pivot_table(
        index="condition", columns="horizon_minutes", values="observed_coverage", aggfunc="mean"
    ).reindex(conditions)
    fig, ax = plt.subplots(figsize=(7.4, 4.5), constrained_layout=True)
    image = ax.imshow(pivot.to_numpy(), vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(np.arange(len(pivot.columns)), [f"{int(value)} min" for value in pivot.columns])
    ax.set_yticks(np.arange(len(labels)), labels)
    for row in range(pivot.shape[0]):
        for column in range(pivot.shape[1]):
            value = pivot.iloc[row, column]
            text = "NA" if not np.isfinite(value) else f"{value:.2f}"
            ax.text(column, row, text, ha="center", va="center", fontsize=9)
    ax.set_title("Observed coverage of nominal 95% risk-adaptive intervals")
    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label("Observed coverage")
    _save(fig, output, "Figure_U4_conditional_coverage_heatmap")


def _depth_volume_diagnostic(
    *,
    config: dict[str, Any],
    output: Path,
    table_dir: Path,
) -> pd.DataFrame:
    paths = config["paths"]
    primary_seed = int(config["diagnostics"]["primary_seed"])
    graph_file = ROOT / paths["base_model_data"]
    with np.load(graph_file, allow_pickle=False) as graph:
        train_index = graph["train_indices"].astype(int)
        train_depth = graph["depth"][train_index]
        train_volume = graph["volume"][train_index]
    rows = []
    for horizon in config["diagnostics"]["horizons_minutes"]:
        run = (
            ROOT
            / paths["multihorizon_output"]
            / f"horizon_{int(horizon):03d}min"
            / f"seed_{primary_seed}"
            / "predictions"
        )
        for model in ("persistence", "unconstrained_gnn", "exact_conservation_gnn", "unconstrained_posthoc_exact_projection"):
            file = run / f"{model}.npz"
            if not file.exists():
                continue
            arrays = _load_npz(file)
            metrics = empirical_depth_volume_consistency(
                train_depth=train_depth,
                train_volume=train_volume,
                predicted_depth=arrays["pred_depth"],
                predicted_volume=arrays["pred_volume"],
                n_quantile_bins=int(config["diagnostics"]["depth_volume_quantile_bins"]),
            )
            rows.append({
                "horizon_minutes": int(horizon),
                "seed": primary_seed,
                "model": model,
                **metrics,
            })
    result = pd.DataFrame(rows)
    result.to_csv(table_dir / "depth_volume_consistency.csv", index=False)
    if not result.empty:
        fig, ax = plt.subplots(figsize=(8.1, 5.2), constrained_layout=True)
        for model, group in result.groupby("model", sort=False):
            group = group.sort_values("horizon_minutes")
            ax.plot(
                group["horizon_minutes"],
                group["consistency_rmse"],
                marker="o",
                label=MODEL_LABELS.get(model, model),
            )
        ax.set_xlabel("Forecast horizon (minutes)")
        ax.set_ylabel("Depth-storage consistency RMSE (m³)")
        ax.set_title("Consistency with empirical SWMM depth-storage curves")
        _clean(ax)
        ax.legend(frameon=False)
        _save(fig, output, "Figure_U5_depth_storage_consistency")
    return result


def _thinned_conformal(
    *,
    config: dict[str, Any],
    output: Path,
    table_dir: Path,
) -> pd.DataFrame:
    paths = config["paths"]
    diagnostics = config["diagnostics"]
    primary_seed = int(diagnostics["primary_seed"])
    report_interval = int(diagnostics["report_interval_minutes"])
    history_steps = int(diagnostics["history_steps"])
    node_frame = pd.read_csv(ROOT / paths["node_metadata"]).sort_values("node_index")
    full_depth = pd.to_numeric(node_frame["full_depth"], errors="coerce").to_numpy(float)
    rows = []
    for horizon in diagnostics["horizons_minutes"]:
        horizon = int(horizon)
        run = (
            ROOT
            / paths["multihorizon_output"]
            / f"horizon_{horizon:03d}min"
            / f"seed_{primary_seed}"
        )
        test_arrays = _load_npz(run / "predictions" / "exact_conservation_gnn.npz")
        cal_file = (
            ROOT
            / paths["conditional_conformal_output"]
            / f"horizon_{horizon:03d}min"
            / f"seed_{primary_seed}"
            / "predictions"
            / "exact_conservation_calibration.npz"
        )
        calibration_arrays = _load_npz(cal_file)
        calibration = build_risk_calibration(calibration_arrays, full_depth)
        conditions = diagnostic_conditions(
            calibration_arrays, test_arrays, full_depth, calibration
        )
        base_stride = max(history_steps, horizon // report_interval)
        strides = [1] + [
            base_stride * int(multiplier)
            for multiplier in diagnostics["thinning_multipliers"]
        ]
        horizon_rows = thinned_conformal_sensitivity(
            calibration_arrays=calibration_arrays,
            test_arrays=test_arrays,
            nominal=float(diagnostics["nominal_coverage"]),
            strides=strides,
            conditions=conditions,
        )
        for row in horizon_rows:
            row["horizon_minutes"] = horizon
            row["seed"] = primary_seed
        rows.extend(horizon_rows)
    result = pd.DataFrame(rows)
    result.to_csv(table_dir / "thinned_conformal_sensitivity.csv", index=False)
    all_rows = result[result["condition"] == "all"].copy()
    if not all_rows.empty:
        fig, ax = plt.subplots(figsize=(7.6, 5.0), constrained_layout=True)
        for horizon, group in all_rows.groupby("horizon_minutes", sort=True):
            group = group.sort_values("stride_windows")
            ax.plot(
                group["stride_windows"],
                group["coverage_phase_mean"],
                marker="o",
                label=f"{int(horizon)} min",
            )
            ax.fill_between(
                group["stride_windows"],
                group["coverage_phase_min"],
                group["coverage_phase_max"],
                alpha=0.12,
            )
        ax.axhline(float(diagnostics["nominal_coverage"]), linestyle="--", linewidth=1.2)
        ax.set_xlabel("Thinning stride (forecast windows)")
        ax.set_ylabel("Observed coverage")
        ax.set_ylim(0.0, 1.02)
        ax.set_title("Dependence sensitivity of nominal 95% coverage")
        _clean(ax)
        ax.legend(frameon=False, title="Forecast horizon")
        _save(fig, output, "Figure_U6_thinned_conformal_sensitivity")
    return result


def _event_hydrograph(config: dict[str, Any], output: Path) -> None:
    paths = config["paths"]
    diagnostics = config["diagnostics"]
    seed = int(diagnostics["primary_seed"])
    horizon = 60
    run = (
        ROOT
        / paths["multihorizon_output"]
        / f"horizon_{horizon:03d}min"
        / f"seed_{seed}"
    )
    event_table = pd.read_csv(run / "tables" / "event_peak_metrics.csv")
    exact_events = event_table[event_table["model"] == "exact_conservation_gnn"]
    selected = exact_events.sort_values("true_peak_depth", ascending=False).iloc[0]
    start = int(selected["start_index"])
    stop = int(selected["stop_index_exclusive"])
    exact = _load_npz(run / "predictions" / "exact_conservation_gnn.npz")
    persistence = _load_npz(run / "predictions" / "persistence.npz")
    unconstrained = _load_npz(run / "predictions" / "unconstrained_gnn.npz")
    true_segment = exact["true_depth"][start:stop]
    peak_flat = int(np.argmax(true_segment))
    _, node = np.unravel_index(peak_flat, true_segment.shape)

    cal = _load_npz(
        ROOT
        / paths["conditional_conformal_output"]
        / f"horizon_{horizon:03d}min"
        / f"seed_{seed}"
        / "predictions"
        / "exact_conservation_calibration.npz"
    )
    node_frame = pd.read_csv(ROOT / paths["node_metadata"]).sort_values("node_index")
    full_depth = pd.to_numeric(node_frame["full_depth"], errors="coerce").to_numpy(float)
    lower, upper, _, _ = construct_intervals(
        calibration_arrays=cal,
        test_arrays=exact,
        full_depth=full_depth,
        nominal=0.95,
        method="nodewise_risk_asymmetric",
        min_group_size=100,
    )
    timestamps = pd.to_datetime(exact["timestamps"][start:stop])
    fig, ax = plt.subplots(figsize=(9.0, 5.2), constrained_layout=True)
    ax.fill_between(
        timestamps,
        lower[start:stop, node],
        upper[start:stop, node],
        alpha=0.22,
        label="Exact GNN 95% interval",
    )
    ax.plot(timestamps, exact["true_depth"][start:stop, node], linewidth=2.2, label="SWMM target")
    ax.plot(timestamps, persistence["pred_depth"][start:stop, node], label="Persistence")
    ax.plot(timestamps, unconstrained["pred_depth"][start:stop, node], label="Unconstrained GNN")
    ax.plot(timestamps, exact["pred_depth"][start:stop, node], label="Exact-conservation GNN")
    if np.isfinite(full_depth[node]) and full_depth[node] > 0:
        ax.axhline(full_depth[node], linestyle="--", linewidth=1.2, label="Surcharge depth")
    ax.set_xlabel("Locked-test time")
    ax.set_ylabel("Node depth (m)")
    ax.set_title(f"Representative high-severity event at node {node} ({horizon}-min forecast)")
    _clean(ax)
    ax.legend(frameon=False, ncol=2)
    _save(fig, output, "Figure_U7_high_severity_event_hydrograph")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    paths = config["paths"]
    output_root = ROOT / paths["output_dir"]
    figure_dir = output_root / "publication_figures"
    table_dir = output_root / "publication_tables"
    metric_dir = output_root / "metrics"
    for path in (figure_dir, table_dir, metric_dir):
        path.mkdir(parents=True, exist_ok=True)

    multihorizon = pd.read_csv(
        ROOT / paths["multihorizon_output"] / "publication_tables" / "multi_horizon_model_comparison.csv"
    )
    events = pd.read_csv(
        ROOT / paths["multihorizon_output"] / "publication_tables" / "multi_horizon_event_peaks.csv"
    )
    correction = pd.read_csv(
        ROOT / paths["bound_preserving_output"] / "publication_tables" / "bound_preserving_correction_cost.csv"
    )
    conformal = pd.read_csv(
        ROOT / paths["conditional_conformal_output"] / "publication_tables" / "conditional_conformal_method_comparison.csv"
    )
    seed = int(config["diagnostics"]["primary_seed"])
    _pareto_figure(multihorizon, figure_dir, seed)
    _event_peak_figure(events, figure_dir, seed)
    _correction_figure(correction, figure_dir, seed)
    _coverage_heatmap(conformal, figure_dir, seed)
    depth_volume = _depth_volume_diagnostic(config=config, output=figure_dir, table_dir=table_dir)
    thinned = _thinned_conformal(config=config, output=figure_dir, table_dir=table_dir)
    _event_hydrograph(config, figure_dir)

    completion = {
        "status": "passed",
        "n_png": len(list(figure_dir.glob("*.png"))),
        "n_pdf": len(list(figure_dir.glob("*.pdf"))),
        "depth_volume_rows": int(len(depth_volume)),
        "thinned_conformal_rows": int(len(thinned)),
    }
    (metric_dir / "saved_prediction_diagnostics_completion.json").write_text(
        json.dumps(completion, indent=2), encoding="utf-8"
    )
    print(json.dumps(completion, indent=2))
    print("SAVED-PREDICTION DIAGNOSTICS PASSED")


if __name__ == "__main__":
    main()
