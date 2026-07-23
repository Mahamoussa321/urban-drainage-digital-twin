# Complete reproduction protocol

## Canonical command

```powershell
Set-ExecutionPolicy -Scope Process Bypass -Force
.\RUN_ALL_REPRODUCTION.ps1 -Clean -RecreateEnvironment
```

## Stage contract

| Stage | Script | Required output |
|---|---|---|
| Source check | `01_download_astlingen.py` | raw files and refreshed provenance |
| Input preparation | `02_prepare_astlingen_input.py` | portable full-year SWMM input |
| Hydraulics | `03_run_astlingen_hydraulics.py` | hydraulic arrays and simulation summary |
| Graph data | `04_build_graph_dataset.py` | graph model arrays and split manifest |
| One-step models | `05_train_one_step_models.py` | checkpoints, predictions, metrics, figures |
| One-step verification | `06_verify_one_step_study.py` | `stage_verification.json` |
| Multi-horizon study | `07_run_multihorizon_study.py` | eight completed horizon/seed runs |
| Aggregation | `08_aggregate_multihorizon_study.py` | publication tables and figures |
| Multi-horizon verification | `09_verify_multihorizon_study.py` | `strengthening_verification.json` |
| Config merge | `10_merge_conformal_config.py` | generated merged configuration |
| Conditional conformal | `11_run_conditional_conformal.py` | interval diagnostics for all runs |
| Conformal verification | `12_verify_conditional_conformal.py` | conditional-conformal verification |
| Bound-preserving repair | `13_run_bound_preserving_projection.py` | repaired prediction analyses |
| Repair verification | `14_verify_bound_preserving_projection.py` | nonnegative-state and continuity checks |
| Manuscript figures | `15_make_manuscript_figures.py` | 10 PNG and 10 vector PDF graphics |
| Integrated verification | `16_verify_full_reproduction.py` | final hashed reproduction manifest |

Every command is executed with a checked exit code. Any failed stage terminates
the pipeline and identifies the transcript under `outputs/runner_logs/`.

## Clean-run semantics

`-Clean` deletes only generated `data/interim`, `data/processed`, and `outputs`
folders. It never deletes the bundled attributed source files. The
`-RecreateEnvironment` option removes and rebuilds only the local `.venv`.

## Dependency policy

`requirements-lock.txt` records the exact package versions used for the final
verified Windows environment. `pyproject.toml` retains bounded compatibility
ranges for normal package installation. The master runner uses the exact lock
file and then installs the local package with `--no-deps`.

## Archival recommendation

Do not commit generated arrays, model checkpoints, or calibration prediction
archives to the main Git repository. Publish them as a versioned release asset
or permanent research archive and record their checksum alongside the software
release DOI.
