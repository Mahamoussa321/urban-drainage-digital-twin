#!/usr/bin/env python3
"""Generate publication-quality figures from the verified Astlingen result tables.

This script performs no hydraulic simulation and no model fitting. It reads only
final CSV tables produced by the verified multi-horizon, conditional-conformal, and bound-preserving analyses.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

VERSION = "1.0.0"
PRIMARY_SEED = 20260721
HORIZONS = [15, 30, 60, 120]

MODEL_ORDER = [
    "persistence",
    "unconstrained_gnn",
    "soft_conservation_gnn",
    "exact_conservation_gnn",
    "unconstrained_posthoc_exact_projection",
]
MODEL_LABELS = {
    "persistence": "Persistence",
    "unconstrained_gnn": "Unconstrained GNN",
    "soft_conservation_gnn": "Soft-conservation GNN",
    "exact_conservation_gnn": "Exact-conservation GNN",
    "unconstrained_posthoc_exact_projection": "Post-hoc exact projection",
}
MODEL_COLORS = {
    "persistence": "#4D4D4D",
    "unconstrained_gnn": "#0072B2",
    "soft_conservation_gnn": "#E69F00",
    "exact_conservation_gnn": "#009E73",
    "unconstrained_posthoc_exact_projection": "#CC79A7",
}
MODEL_MARKERS = {
    "persistence": "o",
    "unconstrained_gnn": "s",
    "soft_conservation_gnn": "^",
    "exact_conservation_gnn": "D",
    "unconstrained_posthoc_exact_projection": "P",
}

BOUND_BASE_ORDER = [
    "exact_conservation_gnn",
    "unconstrained_posthoc_exact_projection",
]
BOUND_BASE_LABELS = {
    "exact_conservation_gnn": "Trained exact GNN",
    "unconstrained_posthoc_exact_projection": "Post-hoc exact projection",
}
BOUND_VARIANT_ORDER = ["existing_exact_affine", "bound_preserving_exact"]
BOUND_VARIANT_LABELS = {
    "existing_exact_affine": "Affine exact",
    "bound_preserving_exact": "Bound-preserving exact",
}
BOUND_STYLE = {
    ("exact_conservation_gnn", "existing_exact_affine"): ("#009E73", "--", "D"),
    ("exact_conservation_gnn", "bound_preserving_exact"): ("#009E73", "-", "o"),
    ("unconstrained_posthoc_exact_projection", "existing_exact_affine"): ("#CC79A7", "--", "P"),
    ("unconstrained_posthoc_exact_projection", "bound_preserving_exact"): ("#CC79A7", "-", "s"),
}

CONFORMAL_METHOD_ORDER = [
    "marginal_symmetric",
    "nodewise_symmetric",
    "nodewise_risk_asymmetric",
]
CONFORMAL_LABELS = {
    "marginal_symmetric": "Marginal symmetric",
    "nodewise_symmetric": "Nodewise symmetric",
    "nodewise_risk_asymmetric": "Nodewise risk-adaptive",
}
CONFORMAL_COLORS = {
    "marginal_symmetric": "#0072B2",
    "nodewise_symmetric": "#E69F00",
    "nodewise_risk_asymmetric": "#009E73",
}


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 9,
            "axes.labelsize": 10,
            "axes.titlesize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8,
            "axes.linewidth": 0.8,
            "lines.linewidth": 1.8,
            "lines.markersize": 5.5,
            "grid.linewidth": 0.5,
            "grid.alpha": 0.28,
            "savefig.dpi": 600,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def require_file(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Required result table was not found: {path}")
    return path


def require_columns(df: pd.DataFrame, required: Iterable[str], name: str) -> None:
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def save_figure(fig: plt.Figure, output_dir: Path, stem: str) -> list[str]:
    generated: list[str] = []
    for ext in ("png", "pdf"):
        path = output_dir / f"{stem}.{ext}"
        fig.savefig(path, format=ext, facecolor="white")
        generated.append(path.name)
    plt.close(fig)
    return generated


def clean_axis(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y")
    ax.set_xticks(HORIZONS)
    ax.set_xlim(10, 125)


def primary_seed_rows(df: pd.DataFrame, table_name: str) -> pd.DataFrame:
    rows = df[df["seed"] == PRIMARY_SEED].copy()
    expected = {(h, m) for h in HORIZONS for m in MODEL_ORDER}
    found = set(zip(rows["horizon_minutes"].astype(int), rows["model"]))
    missing = sorted(expected - found)
    if missing:
        raise ValueError(f"{table_name} lacks primary-seed horizon/model rows: {missing}")
    return rows


def plot_metric_by_horizon(
    df: pd.DataFrame,
    metric: str,
    ylabel: str,
    output_dir: Path,
    stem: str,
    log_y: bool = False,
    tolerance: float | None = None,
) -> list[str]:
    fig, ax = plt.subplots(figsize=(7.1, 4.5), constrained_layout=True)
    for model in MODEL_ORDER:
        d = df[df["model"] == model].sort_values("horizon_minutes")
        ax.plot(
            d["horizon_minutes"],
            d[metric],
            label=MODEL_LABELS[model],
            color=MODEL_COLORS[model],
            marker=MODEL_MARKERS[model],
        )
    if log_y:
        ax.set_yscale("log")
    if tolerance is not None:
        ax.axhline(tolerance, color="#D55E00", linestyle=":", linewidth=1.5, label=f"Tolerance ({tolerance:g})")
    ax.set_xlabel("Forecast horizon (minutes)")
    ax.set_ylabel(ylabel)
    clean_axis(ax)
    ax.legend(frameon=False, ncol=2, loc="best")
    return save_figure(fig, output_dir, stem)


def plot_rapid_rise(df: pd.DataFrame, output_dir: Path) -> list[str]:
    d = df[
        (df["seed"] == PRIMARY_SEED)
        & (df["condition"] == "rapid_rise_q90")
        & (df["variable"] == "depth")
    ].copy()
    expected = {(h, m) for h in HORIZONS for m in MODEL_ORDER}
    found = set(zip(d["horizon_minutes"].astype(int), d["model"]))
    missing = sorted(expected - found)
    if missing:
        raise ValueError(f"Conditional-error table lacks rapid-rise rows: {missing}")
    fig, ax = plt.subplots(figsize=(7.1, 4.5), constrained_layout=True)
    for model in MODEL_ORDER:
        x = d[d["model"] == model].sort_values("horizon_minutes")
        ax.plot(
            x["horizon_minutes"], x["rmse"],
            label=MODEL_LABELS[model], color=MODEL_COLORS[model],
            marker=MODEL_MARKERS[model],
        )
    ax.set_xlabel("Forecast horizon (minutes)")
    ax.set_ylabel("Rapid-rise depth RMSE")
    clean_axis(ax)
    ax.legend(frameon=False, ncol=2, loc="best")
    return save_figure(fig, output_dir, "Figure_05_rapid_rise_depth_rmse")


def plot_seed_robustness(df: pd.DataFrame, output_dir: Path) -> list[str]:
    d = df.set_index("model").loc[MODEL_ORDER].reset_index()
    labels = [MODEL_LABELS[m] for m in MODEL_ORDER]
    values = d["rmse_depth_mean"].to_numpy()
    errors = d["rmse_depth_ci95_half_width"].to_numpy()
    colors = [MODEL_COLORS[m] for m in MODEL_ORDER]
    y = np.arange(len(MODEL_ORDER))
    fig, ax = plt.subplots(figsize=(7.1, 4.5), constrained_layout=True)
    ax.barh(y, values, xerr=errors, color=colors, alpha=0.9, capsize=3, edgecolor="white")
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("60-minute depth RMSE (mean ± 95% CI, five seeds)")
    ax.grid(axis="x")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for yi, value in zip(y, values):
        ax.text(value + max(values) * 0.012, yi, f"{value:.4f}", va="center", fontsize=8)
    return save_figure(fig, output_dir, "Figure_06_60min_seed_robustness")


def plot_bound_metric(
    df: pd.DataFrame,
    metric: str,
    ylabel: str,
    output_dir: Path,
    stem: str,
) -> list[str]:
    d = df[df["seed"] == PRIMARY_SEED].copy()
    fig, ax = plt.subplots(figsize=(7.1, 4.5), constrained_layout=True)
    for base_model in BOUND_BASE_ORDER:
        for variant in BOUND_VARIANT_ORDER:
            x = d[(d["base_model"] == base_model) & (d["variant"] == variant)].sort_values("horizon_minutes")
            if len(x) != len(HORIZONS):
                raise ValueError(f"Missing bound-preserving rows for {base_model}/{variant}")
            color, linestyle, marker = BOUND_STYLE[(base_model, variant)]
            label = f"{BOUND_BASE_LABELS[base_model]} — {BOUND_VARIANT_LABELS[variant]}"
            ax.plot(x["horizon_minutes"], x[metric], label=label, color=color, linestyle=linestyle, marker=marker)
    ax.set_xlabel("Forecast horizon (minutes)")
    ax.set_ylabel(ylabel)
    clean_axis(ax)
    ax.legend(frameon=False, fontsize=7.5, ncol=2, loc="best")
    return save_figure(fig, output_dir, stem)


def plot_negative_states(df: pd.DataFrame, output_dir: Path) -> list[str]:
    d = df[df["seed"] == PRIMARY_SEED].copy()
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.9), constrained_layout=True)
    panels = [
        ("negative_depth_fraction", "Negative depth predictions (%)", "a"),
        ("negative_volume_fraction", "Negative storage predictions (%)", "b"),
    ]
    for ax, (metric, ylabel, panel) in zip(axes, panels):
        for base_model in BOUND_BASE_ORDER:
            for variant in BOUND_VARIANT_ORDER:
                x = d[(d["base_model"] == base_model) & (d["variant"] == variant)].sort_values("horizon_minutes")
                color, linestyle, marker = BOUND_STYLE[(base_model, variant)]
                label = f"{BOUND_BASE_LABELS[base_model]} — {BOUND_VARIANT_LABELS[variant]}"
                ax.plot(x["horizon_minutes"], 100.0 * x[metric], color=color, linestyle=linestyle, marker=marker, label=label)
        ax.set_xlabel("Forecast horizon (minutes)")
        ax.set_ylabel(ylabel)
        ax.text(-0.13, 1.04, panel, transform=ax.transAxes, fontweight="bold", fontsize=11)
        clean_axis(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False, fontsize=7.5)
    return save_figure(fig, output_dir, "Figure_08_negative_state_elimination")


def plot_conformal(df: pd.DataFrame, output_dir: Path) -> list[str]:
    d = df[df["nominal_coverage"].round(6) == 0.95].copy()
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.9), constrained_layout=True)
    for ax, condition, panel, ylabel in [
        (axes[0], "all", "a", "Overall observed coverage"),
        (axes[1], "surcharge", "b", "Surcharge observed coverage"),
    ]:
        for method in CONFORMAL_METHOD_ORDER:
            x = d[(d["condition"] == condition) & (d["method"] == method)].sort_values("horizon_minutes")
            if len(x) != len(HORIZONS):
                raise ValueError(f"Conditional-conformal table lacks 95% {condition}/{method} rows")
            ax.plot(
                x["horizon_minutes"], x["observed_coverage_mean"],
                marker="o", color=CONFORMAL_COLORS[method], label=CONFORMAL_LABELS[method]
            )
            if x["observed_coverage_sd"].notna().any():
                low = np.clip(x["observed_coverage_mean"] - x["observed_coverage_sd"].fillna(0), 0, 1)
                high = np.clip(x["observed_coverage_mean"] + x["observed_coverage_sd"].fillna(0), 0, 1)
                ax.fill_between(x["horizon_minutes"], low, high, color=CONFORMAL_COLORS[method], alpha=0.10)
        ax.axhline(0.95, color="#D55E00", linestyle=":", linewidth=1.5, label="Nominal 95%")
        ax.set_xlabel("Forecast horizon (minutes)")
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, 1.02)
        ax.text(-0.13, 1.04, panel, transform=ax.transAxes, fontweight="bold", fontsize=11)
        clean_axis(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False, fontsize=7.5)
    return save_figure(fig, output_dir, "Supplementary_Figure_S3_conformal_coverage")


def write_guide(output_dir: Path, generated: list[str]) -> None:
    guide = f"""# Astlingen manuscript figures v{VERSION}

Generated exclusively from verified result tables. No SWMM simulation or GNN training was performed.

## Recommended main-text placement

1. `Figure_02_depth_rmse_by_horizon` — primary multi-horizon accuracy result.
2. `Figure_03_volume_rmse_by_horizon` — storage-volume accuracy result.
3. `Figure_04_mass_residual_by_horizon` — maximum continuity residual on a logarithmic scale; dotted line is the 0.01 verification tolerance.
4. `Figure_05_rapid_rise_depth_rmse` — performance during the top-decile rapid-rise regime.
5. `Figure_06_60min_seed_robustness` — five-seed mean depth RMSE with 95% confidence intervals.
6. `Figure_07_bound_preserving_volume_rmse` — accuracy before and after the nonnegative-state repair.
7. `Figure_08_negative_state_elimination` — negative depth/storage fractions before and after repair.

## Recommended supplementary placement

- `Supplementary_Figure_S1_flow_rmse_by_horizon`
- `Supplementary_Figure_S2_bound_preserving_depth_rmse`
- `Supplementary_Figure_S3_conformal_coverage`

## Claim boundaries

Use “mass-conserving forecasts with nonnegative depth and storage predictions.” Do not claim complete hydraulic feasibility, reliable surcharge-risk calibration, real-time control, or cross-network generalization.

## Generated files

""" + "\n".join(f"- `{name}`" for name in sorted(generated)) + "\n"
    (output_dir / "MANUSCRIPT_FIGURE_GUIDE.md").write_text(guide, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    output_dir = (args.output_dir or project_root / "outputs" / "astlingen" / "manuscript_figures").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    data_dir = output_dir / "figure_data"
    data_dir.mkdir(parents=True, exist_ok=True)

    pub_tables = project_root / "outputs" / "astlingen" / "multihorizon" / "publication_tables"
    bound_tables = project_root / "outputs" / "astlingen" / "bound_preserving" / "publication_tables"
    conformal_tables = project_root / "outputs" / "astlingen" / "conditional_conformal" / "publication_tables"

    paths = {
        "model": require_file(pub_tables / "multi_horizon_model_comparison.csv"),
        "conditional": require_file(pub_tables / "multi_horizon_conditional_errors.csv"),
        "seed_summary": require_file(pub_tables / "primary_horizon_seed_summary.csv"),
        "bound_model": require_file(bound_tables / "bound_preserving_model_comparison.csv"),
        "bound_state": require_file(bound_tables / "bound_preserving_state_diagnostics.csv"),
        "conformal_seed": require_file(conformal_tables / "conditional_conformal_seed_summary.csv"),
    }

    model = pd.read_csv(paths["model"])
    conditional = pd.read_csv(paths["conditional"])
    seed_summary = pd.read_csv(paths["seed_summary"])
    bound_model = pd.read_csv(paths["bound_model"])
    bound_state = pd.read_csv(paths["bound_state"])
    conformal_seed = pd.read_csv(paths["conformal_seed"])

    require_columns(model, ["horizon_minutes", "seed", "model", "rmse_depth", "rmse_volume", "rmse_flow", "mass_residual_max_abs"], "multi_horizon_model_comparison")
    require_columns(conditional, ["horizon_minutes", "seed", "model", "condition", "variable", "rmse"], "multi_horizon_conditional_errors")
    require_columns(seed_summary, ["model", "rmse_depth_mean", "rmse_depth_ci95_half_width", "n_seeds"], "primary_horizon_seed_summary")
    require_columns(bound_model, ["horizon_minutes", "seed", "base_model", "variant", "rmse_depth", "rmse_volume"], "bound_preserving_model_comparison")
    require_columns(bound_state, ["horizon_minutes", "seed", "base_model", "variant", "negative_depth_fraction", "negative_volume_fraction"], "bound_preserving_state_diagnostics")
    require_columns(conformal_seed, ["horizon_minutes", "method", "nominal_coverage", "condition", "observed_coverage_mean", "observed_coverage_sd"], "conditional_conformal_seed_summary")

    model_primary = primary_seed_rows(model, "multi_horizon_model_comparison")
    if seed_summary["n_seeds"].min() < 5:
        raise ValueError("The primary-horizon robustness table does not contain five seeds for every model")

    # Save the exact data used in the figures.
    model_primary.to_csv(data_dir / "main_horizon_primary_seed.csv", index=False)
    conditional[(conditional["seed"] == PRIMARY_SEED)].to_csv(data_dir / "conditional_primary_seed.csv", index=False)
    seed_summary.to_csv(data_dir / "seed_summary_60min.csv", index=False)
    bound_model[bound_model["seed"] == PRIMARY_SEED].to_csv(data_dir / "bound_model_primary_seed.csv", index=False)
    bound_state[bound_state["seed"] == PRIMARY_SEED].to_csv(data_dir / "bound_state_primary_seed.csv", index=False)
    conformal_seed[conformal_seed["nominal_coverage"].round(6) == 0.95].to_csv(data_dir / "conformal_95_seed_summary.csv", index=False)

    configure_matplotlib()
    generated: list[str] = []
    generated += plot_metric_by_horizon(model_primary, "rmse_depth", "Depth RMSE", output_dir, "Figure_02_depth_rmse_by_horizon")
    generated += plot_metric_by_horizon(model_primary, "rmse_volume", "Storage-volume RMSE", output_dir, "Figure_03_volume_rmse_by_horizon")
    generated += plot_metric_by_horizon(model_primary, "mass_residual_max_abs", "Maximum absolute continuity residual", output_dir, "Figure_04_mass_residual_by_horizon", log_y=True, tolerance=0.01)
    generated += plot_rapid_rise(conditional, output_dir)
    generated += plot_seed_robustness(seed_summary, output_dir)
    generated += plot_bound_metric(bound_model, "rmse_volume", "Storage-volume RMSE", output_dir, "Figure_07_bound_preserving_volume_rmse")
    generated += plot_negative_states(bound_state, output_dir)
    generated += plot_metric_by_horizon(model_primary, "rmse_flow", "Flow RMSE", output_dir, "Supplementary_Figure_S1_flow_rmse_by_horizon")
    generated += plot_bound_metric(bound_model, "rmse_depth", "Depth RMSE", output_dir, "Supplementary_Figure_S2_bound_preserving_depth_rmse")
    generated += plot_conformal(conformal_seed, output_dir)

    write_guide(output_dir, generated)
    verification = {
        "status": "passed",
        "version": VERSION,
        "primary_seed": PRIMARY_SEED,
        "horizons_minutes": HORIZONS,
        "n_figures": 10,
        "n_exported_graphics": len(generated),
        "formats": ["png", "pdf"],
        "input_tables": {k: str(v) for k, v in paths.items()},
        "output_dir": str(output_dir),
        "generated": sorted(generated),
    }
    (output_dir / "figure_generation_verification.json").write_text(json.dumps(verification, indent=2), encoding="utf-8")

    print(json.dumps(verification, indent=2))
    print("ALL MANUSCRIPT FIGURE CHECKS PASSED")


if __name__ == "__main__":
    main()
