from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _add_package_src(package_root: Path) -> None:
    src = package_root / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required saved prediction file: {path}")
    with np.load(path, allow_pickle=False) as payload:
        return {key: np.asarray(payload[key]) for key in payload.files}


def _save_figure(fig: plt.Figure, directory: Path, stem: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    fig.savefig(directory / f"{stem}.png", dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(directory / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _clean_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(alpha=0.25)


def _latex_escape(value: str) -> str:
    return (
        value.replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
    )


def _percent_change(after: float, before: float) -> float:
    if not np.isfinite(before) or abs(before) < 1e-12:
        return float("nan")
    return 100.0 * (after - before) / before


def _model_specs(project_root: Path, horizon: int, seed: int) -> list[dict[str, Any]]:
    raw_dir = (
        project_root
        / "outputs"
        / "astlingen"
        / "multihorizon"
        / f"horizon_{horizon:03d}min"
        / f"seed_{seed}"
        / "predictions"
    )
    repaired_dir = (
        project_root
        / "outputs"
        / "astlingen"
        / "bound_preserving"
        / "predictions"
        / f"horizon_{horizon:03d}min"
        / f"seed_{seed}"
    )
    return [
        {
            "model": "persistence",
            "label": "Persistence",
            "variant": "raw",
            "path": raw_dir / "persistence.npz",
        },
        {
            "model": "unconstrained_gnn",
            "label": "Unconstrained GNN",
            "variant": "raw",
            "path": raw_dir / "unconstrained_gnn.npz",
        },
        {
            "model": "exact_conservation_gnn",
            "label": "Exact-conservation GNN (affine)",
            "variant": "affine_exact",
            "path": raw_dir / "exact_conservation_gnn.npz",
        },
        {
            "model": "exact_conservation_gnn_bound_preserving",
            "label": "Exact-conservation GNN (bound-preserving)",
            "variant": "bound_preserving_exact",
            "path": repaired_dir / "exact_conservation_gnn_bound_preserving_exact.npz",
        },
        {
            "model": "unconstrained_posthoc_exact_projection",
            "label": "Post-hoc projection (affine)",
            "variant": "affine_exact",
            "path": raw_dir / "unconstrained_posthoc_exact_projection.npz",
        },
        {
            "model": "unconstrained_posthoc_exact_projection_bound_preserving",
            "label": "Post-hoc projection (bound-preserving)",
            "variant": "bound_preserving_exact",
            "path": repaired_dir / "unconstrained_posthoc_exact_projection_bound_preserving_exact.npz",
        },
    ]


def _build_rows(
    *,
    project_root: Path,
    horizons: list[int],
    seed: int,
    train_depth: np.ndarray,
    train_volume: np.ndarray,
    n_quantile_bins: int,
) -> pd.DataFrame:
    from urban_drainage_dt.evaluation.publication_upgrade import (
        empirical_depth_volume_consistency,
    )

    rows: list[dict[str, Any]] = []
    for horizon in horizons:
        specs = _model_specs(project_root, horizon, seed)
        first = _load_npz(Path(specs[0]["path"]))
        target_metrics = empirical_depth_volume_consistency(
            train_depth=train_depth,
            train_volume=train_volume,
            predicted_depth=first["true_depth"],
            predicted_volume=first["true_volume"],
            n_quantile_bins=n_quantile_bins,
        )
        rows.append(
            {
                "horizon_minutes": horizon,
                "seed": seed,
                "model": "swmm_target",
                "model_label": "SWMM target (empirical-curve floor)",
                "variant": "target_reference",
                **target_metrics,
            }
        )
        for spec in specs:
            arrays = _load_npz(Path(spec["path"]))
            metrics = empirical_depth_volume_consistency(
                train_depth=train_depth,
                train_volume=train_volume,
                predicted_depth=arrays["pred_depth"],
                predicted_volume=arrays["pred_volume"],
                n_quantile_bins=n_quantile_bins,
            )
            rows.append(
                {
                    "horizon_minutes": horizon,
                    "seed": seed,
                    "model": str(spec["model"]),
                    "model_label": str(spec["label"]),
                    "variant": str(spec["variant"]),
                    **metrics,
                }
            )

    result = pd.DataFrame(rows).sort_values(
        ["horizon_minutes", "variant", "model"], ignore_index=True
    )
    target = (
        result[result["model"] == "swmm_target"]
        .set_index("horizon_minutes")["consistency_rmse"]
        .to_dict()
    )
    result["rmse_above_target_floor"] = [
        float(row.consistency_rmse - target[int(row.horizon_minutes)])
        for row in result.itertuples()
    ]
    result["rmse_ratio_to_target_floor"] = [
        float(row.consistency_rmse / max(target[int(row.horizon_minutes)], 1e-12))
        for row in result.itertuples()
    ]
    return result


def _plot_summary(result: pd.DataFrame, figure_dir: Path) -> None:
    selected = [
        "swmm_target",
        "unconstrained_gnn",
        "exact_conservation_gnn",
        "exact_conservation_gnn_bound_preserving",
        "unconstrained_posthoc_exact_projection",
        "unconstrained_posthoc_exact_projection_bound_preserving",
    ]
    plot_data = result[result["model"].isin(selected)].copy()
    fig, ax = plt.subplots(figsize=(8.4, 5.4), constrained_layout=True)
    for model in selected:
        group = plot_data[plot_data["model"] == model].sort_values("horizon_minutes")
        if group.empty:
            continue
        linestyle = "--" if model == "swmm_target" else "-"
        ax.plot(
            group["horizon_minutes"],
            group["consistency_rmse"],
            marker="o",
            linestyle=linestyle,
            label=str(group["model_label"].iloc[0]),
        )
    ax.set_xlabel("Forecast horizon (minutes)")
    ax.set_ylabel("Depth-storage consistency RMSE (m³)")
    ax.set_title("Agreement with empirical node-specific SWMM depth-storage curves")
    _clean_axes(ax)
    ax.legend(frameon=False, fontsize=8)
    _save_figure(fig, figure_dir, "Figure_11_depth_storage_consistency")


def _main_tex(result: pd.DataFrame) -> str:
    h60 = result[result["horizon_minutes"] == 60].set_index("model")
    required = [
        "swmm_target",
        "unconstrained_gnn",
        "exact_conservation_gnn",
        "exact_conservation_gnn_bound_preserving",
        "unconstrained_posthoc_exact_projection",
        "unconstrained_posthoc_exact_projection_bound_preserving",
    ]
    missing = [name for name in required if name not in h60.index]
    if missing:
        raise RuntimeError(f"Missing 60-minute diagnostic rows: {missing}")

    target = float(h60.loc["swmm_target", "consistency_rmse"])
    unconstrained = float(h60.loc["unconstrained_gnn", "consistency_rmse"])
    affine = float(h60.loc["exact_conservation_gnn", "consistency_rmse"])
    repaired = float(
        h60.loc["exact_conservation_gnn_bound_preserving", "consistency_rmse"]
    )
    posthoc_affine = float(
        h60.loc["unconstrained_posthoc_exact_projection", "consistency_rmse"]
    )
    posthoc_repaired = float(
        h60.loc[
            "unconstrained_posthoc_exact_projection_bound_preserving",
            "consistency_rmse",
        ]
    )
    trained_change = _percent_change(repaired, affine)
    posthoc_change = _percent_change(posthoc_repaired, posthoc_affine)

    def change_phrase(value: float) -> str:
        if not np.isfinite(value) or abs(value) < 0.05:
            return "left consistency RMSE essentially unchanged"
        if value < 0:
            return f"reduced consistency RMSE by {abs(value):.1f}\\%"
        return f"increased consistency RMSE by {value:.1f}\\%"

    def parenthetical_change(value: float) -> str:
        if not np.isfinite(value) or abs(value) < 0.05:
            return "essentially unchanged"
        if value < 0:
            return f"{abs(value):.1f}\\% decrease"
        return f"{value:.1f}\\% increase"

    lines = [
        r"\subsection{Depth--storage consistency audit}",
        "Depth and storage are predicted as separate outputs, so continuity and "
        "nonnegativity do not by themselves guarantee that both values lie on the "
        "same node-specific storage relation. We therefore estimated a robust "
        "piecewise-linear depth--storage curve for each node from training-only "
        "SWMM states using quantile-bin medians, enforced a nondecreasing curve, "
        "and compared each predicted storage value with the storage implied by "
        "its predicted depth. The same calculation on locked-test SWMM targets "
        "provides an empirical-curve approximation floor rather than a zero-error "
        "reference. Persistence is omitted from the figure because it repeats a "
        "previously observed depth--storage pair and was essentially "
        "indistinguishable from this floor; it is therefore not informative about "
        "learned geometric consistency.",
        "At 60 minutes, the SWMM-target floor was "
        f"{target:.3f}~m$^3$. Consistency RMSE was {unconstrained:.3f}~m$^3$ for "
        f"the unconstrained GNN, {affine:.3f}~m$^3$ for the trained affine-exact "
        f"GNN, and {repaired:.3f}~m$^3$ after its bound-preserving repair; the "
        f"repair {change_phrase(trained_change)} relative to the affine forecast. "
        f"For the post-hoc pathway, RMSE changed from {posthoc_affine:.3f} to "
        f"{posthoc_repaired:.3f}~m$^3$ ({parenthetical_change(posthoc_change)}). These "
        "results quantify residual geometric disagreement but do not impose a "
        "formal SWMM storage-curve constraint.",
        r"\begin{figure}[htbp]",
        r"\centering",
        r"\includegraphics[width=0.88\textwidth]{figures/Figure_11_depth_storage_consistency.png}",
        r"\caption{Depth--storage consistency RMSE relative to robust empirical node-specific SWMM curves. The SWMM-target line is the approximation floor obtained by applying the training-derived empirical curves to locked-test simulator states. Persistence is omitted because it repeats an observed depth--storage pair and lies essentially on the same floor.}",
        r"\label{fig:depth_storage_consistency}",
        r"\end{figure}",
    ]
    return "\n\n".join(lines) + "\n"


def _supplement_tex(result: pd.DataFrame) -> str:
    selected = result[
        result["model"].isin(
            [
                "swmm_target",
                "unconstrained_gnn",
                "exact_conservation_gnn",
                "exact_conservation_gnn_bound_preserving",
                "unconstrained_posthoc_exact_projection",
                "unconstrained_posthoc_exact_projection_bound_preserving",
            ]
        )
    ].copy()
    model_order = {
        "swmm_target": 0,
        "unconstrained_gnn": 1,
        "exact_conservation_gnn": 2,
        "exact_conservation_gnn_bound_preserving": 3,
        "unconstrained_posthoc_exact_projection": 4,
        "unconstrained_posthoc_exact_projection_bound_preserving": 5,
    }
    short_labels = {
        "swmm_target": "SWMM target floor",
        "unconstrained_gnn": "Unconstrained GNN",
        "exact_conservation_gnn": "Exact GNN, affine",
        "exact_conservation_gnn_bound_preserving": "Exact GNN, bound-preserving",
        "unconstrained_posthoc_exact_projection": "Post-hoc, affine",
        "unconstrained_posthoc_exact_projection_bound_preserving": "Post-hoc, bound-preserving",
    }
    selected["order"] = selected["model"].map(model_order)
    selected = selected.sort_values(["horizon_minutes", "order"])
    lines = [
        r"\section{Depth--storage consistency audit}",
        "The diagnostic uses only training states to estimate each node's empirical "
        "depth--storage relation. Quantile-bin medians are monotonized before "
        "piecewise-linear interpolation. Metrics therefore measure forecast "
        "agreement with a robust empirical relation, not exact enforcement of the "
        "original SWMM geometry. Absolute-unit metrics are emphasized because "
        "several nearly dry nodes have training-storage scales close to zero, "
        "making node-wise percentage normalization unstable. Exploratory "
        "normalized values remain available in the machine-readable CSV. "
        "Persistence is not tabulated because it repeats a previously observed "
        "depth--storage pair and lies essentially on the empirical-curve floor.",
        r"\small",
        r"\begin{longtable}{@{}>{\raggedleft\arraybackslash}p{0.07\textwidth} p{0.29\textwidth} >{\raggedleft\arraybackslash}p{0.10\textwidth} >{\raggedleft\arraybackslash}p{0.10\textwidth} >{\raggedleft\arraybackslash}p{0.14\textwidth} >{\raggedleft\arraybackslash}p{0.13\textwidth}@{}}",
        r"\caption{Agreement with empirical node-specific SWMM depth--storage curves on the locked test set. RMSE, MAE, and $Q_{0.95}(|e|)$ are reported in m$^3$; outside range is the percentage of predicted depths beyond the training-curve domain.}\label{tab:depth_storage_consistency}\\",
        r"\toprule",
        r"H (min) & Model & RMSE & MAE & $Q_{0.95}(|e|)$ & Outside range \\" ,
        r"\midrule",
        r"\endfirsthead",
        r"\multicolumn{6}{c}{\tablename\ \thetable{} -- continued} \\" ,
        r"\toprule",
        r"H (min) & Model & RMSE & MAE & $Q_{0.95}(|e|)$ & Outside range \\" ,
        r"\midrule",
        r"\endhead",
        r"\midrule",
        r"\multicolumn{6}{r}{Continued on next page} \\" ,
        r"\endfoot",
        r"\bottomrule",
        r"\endlastfoot",
    ]
    for row in selected.itertuples():
        label = short_labels[str(row.model)]
        lines.append(
            f"{int(row.horizon_minutes)} & {_latex_escape(label)} & "
            f"{row.consistency_rmse:.4f} & {row.consistency_mae:.4f} & "
            f"{row.consistency_abs_q95:.4f} & "
            f"{100.0 * row.out_of_range_depth_fraction:.2f}\\% " + r" \\"
        )
    lines.extend(
        [
            r"\end{longtable}",
            r"\normalsize",
            r"\begin{figure}[H]",
            r"\centering",
            r"\includegraphics[width=0.88\textwidth]{figures/Figure_11_depth_storage_consistency.png}",
            r"\caption{Depth--storage consistency RMSE across forecast horizons. The SWMM-target curve reports the empirical-curve approximation floor. Persistence is omitted because it repeats an observed depth--storage pair and is nearly indistinguishable from that floor.}",
            r"\end{figure}",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run a no-training depth-storage consistency audit using existing "
            "Astlingen saved predictions and integrate the outputs into the manuscript."
        )
    )
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--manuscript-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260721)
    parser.add_argument("--horizons", type=int, nargs="+", default=[15, 30, 60, 120])
    parser.add_argument("--quantile-bins", type=int, default=80)
    parser.add_argument("--history-steps", type=int, default=12)
    args = parser.parse_args()

    package_root = Path(__file__).resolve().parents[1]
    _add_package_src(package_root)
    project_root = args.project_root.resolve()
    manuscript_dir = args.manuscript_dir.resolve()

    graph_file = (
        project_root
        / "data"
        / "processed"
        / "astlingen"
        / "full"
        / "model_data"
        / "graph_model_data.npz"
    )
    if not graph_file.is_file():
        raise FileNotFoundError(
            f"Missing graph model data: {graph_file}. Run the core reproduction first."
        )
    with np.load(graph_file, allow_pickle=False) as graph:
        train_indices = np.asarray(graph["train_indices"], dtype=int)
        train_start = max(0, int(train_indices.min()) - int(args.history_steps))
        train_stop = int(train_indices.max()) + 1
        train_depth = np.asarray(graph["depth"])[train_start:train_stop]
        train_volume = np.asarray(graph["volume"])[train_start:train_stop]

    result = _build_rows(
        project_root=project_root,
        horizons=[int(value) for value in args.horizons],
        seed=int(args.seed),
        train_depth=train_depth,
        train_volume=train_volume,
        n_quantile_bins=int(args.quantile_bins),
    )

    expected_rows = len(args.horizons) * 7
    if len(result) != expected_rows:
        raise RuntimeError(
            f"Expected {expected_rows} diagnostic rows but produced {len(result)}"
        )
    numeric = result.select_dtypes(include=[np.number])
    if numeric.empty or not np.isfinite(numeric.to_numpy()).all():
        raise RuntimeError("Depth-storage diagnostic contains missing or non-finite values")

    output_root = project_root / "outputs" / "astlingen" / "depth_storage_consistency"
    table_dir = output_root / "publication_tables"
    figure_dir = output_root / "publication_figures"
    metric_dir = output_root / "metrics"
    for directory in (table_dir, figure_dir, metric_dir):
        directory.mkdir(parents=True, exist_ok=True)

    result.to_csv(table_dir / "depth_storage_consistency.csv", index=False)
    _plot_summary(result, figure_dir)

    revision_data = manuscript_dir / "revision_data"
    manuscript_figures = manuscript_dir / "figures"
    revision_data.mkdir(parents=True, exist_ok=True)
    manuscript_figures.mkdir(parents=True, exist_ok=True)
    result.to_csv(revision_data / "depth_storage_consistency.csv", index=False)
    (revision_data / "depth_storage_consistency_main.tex").write_text(
        _main_tex(result), encoding="utf-8"
    )
    (revision_data / "depth_storage_consistency_supplement.tex").write_text(
        _supplement_tex(result), encoding="utf-8"
    )
    for extension in ("png", "pdf"):
        shutil.copy2(
            figure_dir / f"Figure_11_depth_storage_consistency.{extension}",
            manuscript_figures / f"Figure_11_depth_storage_consistency.{extension}",
        )

    completion = {
        "status": "passed",
        "version": "2.2.2",
        "project_root": str(project_root),
        "manuscript_dir": str(manuscript_dir),
        "seed": int(args.seed),
        "horizons_minutes": [int(value) for value in args.horizons],
        "n_rows": int(len(result)),
        "n_models_per_horizon": 7,
        "training_state_start_index": int(train_start),
        "training_state_stop_index_exclusive": int(train_stop),
        "output_table": str(table_dir / "depth_storage_consistency.csv"),
        "manuscript_table": str(revision_data / "depth_storage_consistency.csv"),
        "figure_png": str(manuscript_figures / "Figure_11_depth_storage_consistency.png"),
    }
    (metric_dir / "depth_storage_consistency_verification.json").write_text(
        json.dumps(completion, indent=2), encoding="utf-8"
    )
    print(json.dumps(completion, indent=2))
    print("DEPTH-STORAGE STRENGTHENING PASSED")


if __name__ == "__main__":
    main()
