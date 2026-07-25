# Mass-Conserving Graph Neural Digital Twins for Multi-Horizon Urban Drainage Forecasting

[![Tests](https://github.com/Mahamoussa321/urban-drainage-digital-twin/actions/workflows/tests.yml/badge.svg)](https://github.com/Mahamoussa321/urban-drainage-digital-twin/actions/workflows/tests.yml)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/Code%20license-MIT-green.svg)](LICENSE)
[![Release](https://img.shields.io/badge/release-v1.0.0-blue.svg)](https://github.com/Mahamoussa321/urban-drainage-digital-twin/releases)
[![Reproducibility](https://img.shields.io/badge/full%20reproduction-passed-brightgreen.svg)](#reproducibility-status)

This repository contains the complete reproducible implementation accompanying the manuscript:

> **Mass-Conserving Graph Neural Digital Twins for Multi-Horizon Urban Drainage Forecasting**

The study develops and evaluates graph-neural forecasting models for the Astlingen urban-drainage benchmark. The workflow combines direct multi-horizon prediction, graph-based hydraulic state modeling, exact discrete mass-conservation projections, a nonnegative-state repair, conditional conformal diagnostics, and automated publication-figure generation.

The public release replaces all development patches and intermediate project versions with one clean source tree and one master reproduction command.

---

## Key features

- Full-year EPA SWMM simulation of the Astlingen benchmark at five-minute reporting intervals.
- Chronological train, validation, calibration, and locked-test partitions.
- Direct forecasts at 15, 30, 60, and 120 minutes.
- Five independent random seeds at the primary 60-minute horizon.
- Persistence, unconstrained GNN, soft-conservation GNN, and exact-conservation GNN comparisons.
- Post-hoc exact-continuity projection for unconstrained predictions.
- Bound-preserving repair that removes negative predicted depth and storage while retaining continuity to numerical tolerance.
- Event, rapid-rise, surcharge, runtime, and uncertainty diagnostics.
- Marginal, nodewise, and forecast-risk-stratified conformal intervals.
- Automated tests, checked stage exits, execution transcripts, figure regeneration, and SHA-256 manifests.

---

## Reproducibility status

Release `v1.0.0` was reproduced from a clean environment using the repository master runner.

| Verification component | Status |
|---|---:|
| Unit and regression tests | Passed — 25 tests |
| Full-year one-step study | Passed |
| Multi-horizon and five-seed study | Passed |
| Conditional conformal analysis | Passed |
| Bound-preserving projection | Passed |
| Manuscript-figure regeneration | Passed |
| Integrated output verification | Passed |
| Final code files hashed | 112 |
| Final result files hashed | 34 |

A successful run creates:

```text
outputs/FINAL_REPRODUCTION_MANIFEST.json
```

The manifest records the verified stages and SHA-256 hashes of the final code and key reproduced outputs.

---

## Scientific scope

Let the drainage system be represented by a directed graph

\[
\mathcal{G}=(\mathcal{V},\mathcal{E}),
\]

where nodes represent hydraulic storage locations and directed edges represent conveyance links. For a forecast horizon \(h\), discrete continuity can be written schematically as

\[
\mathbf{V}_{t+h}-\mathbf{V}_{t}
=
\Delta t_h\left(\mathbf{B}\mathbf{q}_{t+h}+\mathbf{s}_{t+h}\right),
\]

where \(\mathbf{V}\) is node storage, \(\mathbf{q}\) is directed link flow, \(\mathbf{s}\) is net external source, and \(\mathbf{B}\) is the graph incidence operator.

The repository implements three conservation strategies:

1. **Soft conservation:** adds a continuity-residual penalty to the training objective.
2. **Exact affine conservation:** projects predicted hydraulic variables onto the discrete continuity constraint.
3. **Bound-preserving exact repair:** enforces nonnegative predicted depth and storage, then applies a weighted minimum-change correction to recover exact continuity.

The final method supports the following claim:

> The projection produces mass-conserving forecasts with nonnegative predicted depth and storage.

It does **not** establish complete hydraulic feasibility because the method does not impose every hydraulic inequality, actuator constraint, or the complete node-specific depth–volume geometry.

---

## Repository structure

```text
urban-drainage-digital-twin/
├── RUN_ALL_REPRODUCTION.ps1       # canonical complete workflow
├── README.md
├── LICENSE
├── CITATION.cff
├── pyproject.toml
├── requirements-lock.txt
├── environment.yml
├── SOURCE_SHA256SUMS.txt
│
├── .github/workflows/
│   └── tests.yml                  # Windows CI tests and source compilation
│
├── configs/
│   ├── astlingen_full.yaml
│   ├── multihorizon_study.yaml
│   ├── conditional_conformal.yaml
│   └── bound_preserving.yaml
│
├── data/
│   ├── README.md
│   └── raw/swmm_networks/astlingen/source/
│       ├── Astlingen_SWMM.inp
│       ├── 1Astlingen_Erft1.txt
│       ├── 2Astlingen_Erft2.txt
│       ├── 3Astlingen_Erft3.txt
│       ├── 4Astlingen_Erft4.txt
│       ├── EFD_Control.txt
│       ├── Readme.txt
│       └── PROVENANCE.json
│
├── docs/
│   ├── MATHEMATICAL_SPECIFICATION.md
│   ├── MULTI_HORIZON_METHOD.md
│   ├── CONDITIONAL_CONFORMAL_METHOD.md
│   ├── BOUND_PRESERVING_METHOD.md
│   ├── REPRODUCIBILITY.md
│   └── SOFTWARE_SOURCES.md
│
├── scripts/                       # ordered reproduction stages 01–16
├── src/urban_drainage_dt/         # reusable Python package
├── tests/                         # unit and regression tests
└── outputs/                       # generated locally; not committed
```

Generated hydraulic arrays, trained checkpoints, prediction archives, logs, tables, and figures are excluded from the source repository by `.gitignore`. They are regenerated by the master runner.

---

## System requirements

The canonical archival workflow has been verified on Windows.

- Windows 10 or Windows 11, 64 bit
- Python 3.12 available through `py` or `python`
- Windows PowerShell 5.1 or PowerShell 7
- Internet access for the first dependency installation
- Sufficient local disk space for hydraulic arrays, checkpoints, predictions, and figures

The exact tested Python package versions are recorded in `requirements-lock.txt`.

A GPU is not required. The configuration uses `device: auto`; PyTorch may use a compatible accelerator when available, but the verified workflow is compatible with CPU execution.

---

## Complete one-command reproduction

Clone the repository:

```powershell
git clone https://github.com/Mahamoussa321/urban-drainage-digital-twin.git
Set-Location urban-drainage-digital-twin
```

Run the complete clean workflow:

```powershell
Set-ExecutionPolicy -Scope Process Bypass -Force
.\RUN_ALL_REPRODUCTION.ps1 -Clean -RecreateEnvironment
```

The execution-policy change applies only to the current PowerShell process.

The command:

1. removes previously generated outputs while preserving the bundled source benchmark;
2. creates a fresh local `.venv` using Python 3.12;
3. installs the exact locked dependencies;
4. installs the local package in editable mode;
5. runs all automated tests;
6. checks the Astlingen source files and provenance;
7. prepares a portable full-year SWMM input;
8. runs the calendar-year 2000 hydraulic simulation at five-minute reporting intervals;
9. constructs the chronological graph datasets;
10. trains and evaluates the one-step forecasting models;
11. executes the 15-, 30-, 60-, and 120-minute experiments;
12. executes five random seeds at 60 minutes;
13. aggregates publication tables and diagnostics;
14. runs the conditional conformal analysis;
15. applies and verifies the bound-preserving exact projection;
16. regenerates the manuscript figures in PNG and vector PDF formats; and
17. verifies and hashes the complete reproduced output collection.

A successful run ends with:

```text
ALL REPRODUCTION CHECKS PASSED
```

The workflow is intentionally long-running because it includes a full-year hydraulic simulation and model training. Do not close the terminal while it is running.

---

## Resume an interrupted run

To preserve the current environment and reuse completed resumable stages, run:

```powershell
.\RUN_ALL_REPRODUCTION.ps1
```

For the archival reproduction record, use the clean command:

```powershell
.\RUN_ALL_REPRODUCTION.ps1 -Clean -RecreateEnvironment
```

Available advanced switches are:

| Switch | Effect |
|---|---|
| `-Clean` | Removes generated `data/interim`, `data/processed`, and `outputs` directories before running. |
| `-RecreateEnvironment` | Deletes and rebuilds only the local `.venv`. |
| `-SkipInstall` | Skips dependency and editable-package installation. |
| `-SkipTests` | Skips automated tests. Not recommended for archival reproduction. |

`-Clean` never removes the attributed files under `data/raw/`.

---

## Run only the automated tests

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -m pip install -e . --no-deps
.\.venv\Scripts\python.exe -m pytest -q
```

The GitHub Actions workflow also runs the tests and compiles all Python files on `windows-latest` for every push and pull request.

---

## Main generated outputs

After a successful full run, the principal outputs are located under:

```text
outputs/
├── FINAL_REPRODUCTION_MANIFEST.json
├── runner_logs/
└── astlingen/
    ├── full/
    ├── multihorizon/
    ├── conditional_conformal/
    ├── bound_preserving/
    └── manuscript_figures/
```

Important artifacts include:

- locked-test metrics and model predictions;
- trained model checkpoints;
- multi-horizon and five-seed summaries;
- rapid-rise, surcharge, event, and runtime diagnostics;
- conformal coverage and interval-width tables;
- bound-preserving state and correction diagnostics;
- publication-ready PNG and vector PDF figures;
- stage-level verification records; and
- the final cryptographic manifest.

To inspect the final manifest in PowerShell:

```powershell
Get-Content .\outputs\FINAL_REPRODUCTION_MANIFEST.json -Raw |
    ConvertFrom-Json |
    Format-List
```

---

## Experimental design

The full-year simulation uses:

- reporting interval: 5 minutes;
- history length: 12 time steps;
- direct forecast horizons: 15, 30, 60, and 120 minutes;
- chronological train fraction: 0.65;
- chronological validation fraction: 0.15;
- chronological calibration fraction: 0.10;
- purged boundaries between data partitions;
- 10,517 locked-test windows in the multi-horizon study; and
- five independent seeds at the 60-minute horizon.

The principal forecasting comparisons are:

- persistence;
- unconstrained GNN;
- soft-conservation GNN;
- exact-conservation GNN; and
- unconstrained GNN followed by an exact post-hoc projection.

The bound-preserving analysis is applied to the exact-conservation and post-hoc exact variants.

---

## Uncertainty analysis

The conformal module evaluates:

- marginal symmetric intervals;
- nodewise symmetric intervals; and
- nodewise forecast-risk-stratified asymmetric intervals;

at nominal levels of 90%, 95%, and 99%.

Forecast-time risk stratification uses only information available when the prediction is issued. True surcharge, overflow, extreme depth, and rapid-rise labels are used only for retrospective diagnostic evaluation.

The study supports strong overall calibration diagnostics. It does not support a claim of nominal conditional coverage during rare true surcharge conditions. For this reason, “risk-calibrated” is not used in the manuscript title.

---

## Claim boundaries and limitations

The public release is intentionally explicit about what has and has not been demonstrated.

- The evaluation uses one benchmark drainage network.
- Cross-network spatial generalization was not tested.
- The study evaluates forecasting, not closed-loop real-time control.
- Exact continuity and nonnegative depth/storage do not imply complete hydraulic feasibility.
- The bound-preserving correction does not impose every node-specific geometric or operational constraint.
- Rare true surcharge and overflow regimes remain difficult for conditional uncertainty calibration.
- Generated results should be interpreted within the Astlingen benchmark and the documented chronological split.

These limitations are discussed in the companion manuscript and are not hidden by the software implementation.

---

## Astlingen data provenance and attribution

The bundled benchmark files were obtained from the public [SWMM-Astlingen repository](https://github.com/open-toolbox/SWMM-Astlingen).

The upstream repository states that the Astlingen model was developed by **Congcong Sun** under the supervision of **Manfred Schütze, Morten Borup, and Luca Vezzaro**, and requests that these contributors be acknowledged whenever the model is used or disseminated.

This repository preserves that attribution. File-level source URLs, sizes, and SHA-256 checksums are recorded in:

```text
data/raw/swmm_networks/astlingen/source/PROVENANCE.json
```

The research-code MIT License does not replace any terms or attribution requirements that apply to the upstream benchmark files.

---

## Reproducible environment

Two dependency specifications are provided:

- `requirements-lock.txt`: exact versions used in the verified release;
- `pyproject.toml`: bounded compatibility ranges for normal package installation.

The canonical runner installs the exact lock file and then installs the local package with `--no-deps`.

The verified lock includes:

```text
Python 3.12
NumPy 2.5.1
pandas 2.3.3
Matplotlib 3.11.1
PyYAML 6.0.3
PyTorch 2.10.0
pytest 9.1.1
swmm-toolkit 0.16.2
```

---

## Citation

Citation metadata are provided in [`CITATION.cff`](CITATION.cff). GitHub will display the **Cite this repository** option after the repository is published.

Until the companion article and archival DOI are available, cite the software release as:

```text
Moussa, M. (2026). Mass-Conserving Graph Neural Digital Twin for Urban
Drainage Forecasting (Version 1.0.0) [Computer software].
https://github.com/Mahamoussa321/urban-drainage-digital-twin
```

The citation information should be updated after publication of the article and creation of a permanent software archive.

---

## License

The original research code in this repository is licensed under the [MIT License](LICENSE).

The Astlingen source benchmark retains its upstream provenance and attribution requirements. See `data/README.md` and `PROVENANCE.json` before redistributing the benchmark independently of this repository.

---

## Contributing and support

Reproducibility reports, bug reports, and clearly scoped improvements are welcome through [GitHub Issues](https://github.com/Mahamoussa321/urban-drainage-digital-twin/issues).

When reporting a failed reproduction, include:

- Windows and PowerShell version;
- Python version;
- the failing pipeline stage;
- the final traceback or error message; and
- the relevant transcript from `outputs/runner_logs/`.

Please do not upload proprietary drainage-network data, credentials, or other sensitive information in a public issue.

---

## Release integrity

The source archive includes `SOURCE_SHA256SUMS.txt` for release-file integrity checks. A complete clean execution additionally generates `outputs/FINAL_REPRODUCTION_MANIFEST.json`, which hashes the final code and key reproduced outputs.

This two-level design distinguishes:

1. **source-release integrity**, checked before execution; and
2. **reproduced-result integrity**, checked after the full pipeline completes.
