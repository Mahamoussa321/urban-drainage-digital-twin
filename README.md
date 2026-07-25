# Urban Drainage Digital Twin — Reproducibility Package v2.2.2

This is the consolidated, organized code-and-results package for the manuscript:

**Mass-Conserving Graph Neural Forecasting for Multi-Horizon Urban-Drainage Digital Twins**

## What is included

- `src/urban_drainage_dt/`: reusable Python package.
- `scripts/01_...16_...`: original verified SWMM, GNN, conformal, projection, figure, and verification workflow.
- `scripts/17_...19_...`: independent Temporal GRU/GCN-GRU baselines and publication diagnostics.
- `configs/`: all core and publication-upgrade configurations.
- `tests/`: 25 core tests plus 6 publication-upgrade tests.
- `docs/`: mathematical, software, and reproducibility documentation.
- `manuscript/`: final LaTeX source, figures, and machine-readable revision tables.
- `paper/`: final compiled v2.2.2 main and supplementary PDFs after the completed no-training diagnostic.
- `reference_results/`: compact verified output tables for comparison with a rerun.
- `RUN_ALL_REPRODUCTION.ps1`: original core workflow.
- `workflows/RUN_PUBLICATION_UPGRADE.ps1`: publication-upgrade workflow.
- `workflows/RUN_COMPLETE_PUBLICATION_REPRODUCTION.ps1`: combined end-to-end workflow.

Generated model checkpoints and large intermediate arrays are intentionally omitted. They are recreated by the scripts.


## No-training depth--storage strengthening

Version 2.2.2 includes a reviewer-focused audit of whether separately predicted depth and storage agree with robust node-specific SWMM depth--storage relations. The audit uses the existing training states and frozen saved predictions; it does **not** rerun SWMM or train a model. It compares the unconstrained, affine-exact, and bound-preserving pathways against a locked-test SWMM empirical-curve floor, writes machine-readable tables, creates vector and 600-dpi figures, and inserts the resulting subsection into the main and supplementary LaTeX sources.

From the extracted v2.2.2 package, run:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass `
    -File ".\workflows\RUN_DEPTH_STORAGE_STRENGTHENING.ps1" `
    -ProjectRoot "D:\Maha\Urban_Drainage"
```

Add `-Compile` when `latexmk` is installed. The required large prediction arrays remain in the existing project root and are not duplicated in this archive.

## Recommended Windows command

Open PowerShell in this folder and run:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass `
    -File ".\workflows\RUN_COMPLETE_PUBLICATION_REPRODUCTION.ps1" `
    -Clean `
    -RecreateEnvironment `
    -UpgradeMode full
```

This performs the core stages, five-seed independent-baseline upgrade, saved-prediction diagnostics, verification, and manuscript diagnostic export.

## Faster verification using existing outputs

When the core outputs already exist:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass `
    -File ".\workflows\RUN_COMPLETE_PUBLICATION_REPRODUCTION.ps1" `
    -SkipCore `
    -UpgradeMode diagnostics
```

For the five-seed baseline upgrade only:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass `
    -File ".\workflows\RUN_PUBLICATION_UPGRADE.ps1" `
    -Mode full
```

## Environment

The verified archival environment uses Python 3.12. Exact dependencies are in `requirements-lock.txt`; bounded package requirements are in `pyproject.toml`.

## Data and internet access

The Astlingen source files are acquired by `scripts/01_download_astlingen.py`. Internet access is required for the first data/dependency download. Generated data are written below `data/interim`, `data/processed`, and `outputs`.

## Verification boundaries

The included reference tables document the verified run used for the manuscript. This package was assembled and statically checked from the verified components. A complete clean rerun is computationally intensive and must be executed on the user's Windows project environment to regenerate every model and output.

## Manuscript compilation

Compile `manuscript/main.tex` and `manuscript/supplementary.tex` separately using pdfLaTeX. Low-resolution figures can be substituted for Overleaf compilation, but the final submission should use the full-resolution assets in this package.
