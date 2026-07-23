from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as metadata
import json
import platform
import sys
from pathlib import Path
from typing import Any

from _bootstrap import add_src_to_path

ROOT = add_src_to_path()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required verification file was not created: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON object in {path}")
    return value


def require_passed(path: Path, label: str) -> dict[str, Any]:
    value = read_json(path)
    if value.get("status") != "passed":
        raise RuntimeError(
            f"{label} did not report status='passed': {path}\n"
            f"Observed status: {value.get('status')!r}"
        )
    return value


def require_file(path: Path, label: str) -> Path:
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"{label} is missing or empty: {path}")
    return path


def collect_hashes(paths: list[Path]) -> dict[str, str]:
    result: dict[str, str] = {}
    for path in sorted(set(paths)):
        result[path.relative_to(ROOT).as_posix()] = sha256_file(path)
    return result


def installed_version(distribution: str) -> str | None:
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify the complete clean-release reproduction and write one manifest."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs" / "FINAL_REPRODUCTION_MANIFEST.json",
    )
    args = parser.parse_args()

    stage_files = {
        "full_year_one_step": ROOT
        / "outputs/astlingen/full/metrics/stage_verification.json",
        "multi_horizon": ROOT
        / "outputs/astlingen/multihorizon/metrics/strengthening_verification.json",
        "conditional_conformal": ROOT
        / "outputs/astlingen/conditional_conformal/metrics/conditional_conformal_verification.json",
        "bound_preserving": ROOT
        / "outputs/astlingen/bound_preserving/metrics/bound_preserving_verification.json",
        "manuscript_figures": ROOT
        / "outputs/astlingen/manuscript_figures/figure_generation_verification.json",
    }
    stages = {
        label: require_passed(path, label) for label, path in stage_files.items()
    }

    required_results = [
        ROOT / "data/processed/astlingen/full/hydraulics/hydraulic_arrays.npz",
        ROOT / "data/processed/astlingen/full/model_data/graph_model_data.npz",
        ROOT / "outputs/astlingen/full/tables/locked_test_model_comparison.csv",
        ROOT
        / "outputs/astlingen/multihorizon/publication_tables/multi_horizon_model_comparison.csv",
        ROOT
        / "outputs/astlingen/multihorizon/publication_tables/primary_horizon_seed_summary.csv",
        ROOT
        / "outputs/astlingen/conditional_conformal/publication_tables/conditional_conformal_method_comparison.csv",
        ROOT
        / "outputs/astlingen/bound_preserving/publication_tables/bound_preserving_model_comparison.csv",
        ROOT
        / "outputs/astlingen/bound_preserving/publication_tables/bound_preserving_state_diagnostics.csv",
        ROOT / "outputs/astlingen/manuscript_figures/MANUSCRIPT_FIGURE_GUIDE.md",
    ]
    for path in required_results:
        require_file(path, path.name)

    figure_dir = ROOT / "outputs/astlingen/manuscript_figures"
    png_files = sorted(figure_dir.glob("*.png"))
    pdf_files = sorted(figure_dir.glob("*.pdf"))
    if len(png_files) != 10 or len(pdf_files) != 10:
        raise RuntimeError(
            "Expected 10 PNG and 10 PDF manuscript graphics; "
            f"found {len(png_files)} PNG and {len(pdf_files)} PDF."
        )

    source_candidates: list[Path] = []
    for directory in ("src", "scripts", "configs", "tests", "docs"):
        source_candidates.extend(
            path for path in (ROOT / directory).rglob("*") if path.is_file()
        )
    source_candidates.extend(
        ROOT / name
        for name in (
            "RUN_ALL_REPRODUCTION.ps1",
            "README.md",
            "pyproject.toml",
            "requirements-lock.txt",
            "environment.yml",
            "CITATION.cff",
            "LICENSE",
        )
    )

    result_hash_targets = list(stage_files.values()) + required_results + png_files + pdf_files
    manifest: dict[str, Any] = {
        "status": "passed",
        "release": "1.0.0",
        "pipeline": [
            "full_year_one_step",
            "multi_horizon",
            "conditional_conformal",
            "bound_preserving",
            "manuscript_figures",
        ],
        "stage_verifications": {
            label: path.relative_to(ROOT).as_posix()
            for label, path in stage_files.items()
        },
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "packages": {
                name: installed_version(name)
                for name in (
                    "urban-drainage-dt",
                    "numpy",
                    "pandas",
                    "matplotlib",
                    "PyYAML",
                    "torch",
                    "pytest",
                    "swmm-toolkit",
                )
            },
        },
        "figure_counts": {"png": len(png_files), "pdf": len(pdf_files)},
        "code_sha256": collect_hashes(source_candidates),
        "result_sha256": collect_hashes(result_hash_targets),
        "stage_summaries": stages,
    }

    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({
        "status": "passed",
        "release": "1.0.0",
        "verified_stages": list(stage_files),
        "n_code_files_hashed": len(manifest["code_sha256"]),
        "n_result_files_hashed": len(manifest["result_sha256"]),
        "manifest": str(output),
    }, indent=2))
    print("FULL REPRODUCTION VERIFICATION PASSED")


if __name__ == "__main__":
    main()
