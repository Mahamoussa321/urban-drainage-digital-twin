param(
    [ValidateSet("diagnostics", "quick", "full")]
    [string]$Mode = "diagnostics",
    [switch]$Force
)

$ErrorActionPreference = "Stop"
$WorkflowDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$Root = Split-Path -Parent $WorkflowDir
Set-Location $Root

$Python = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    throw "Project virtual environment was not found: $Python"
}

function Run-Step {
    param([string]$Title, [string[]]$Arguments)
    Write-Host ""
    Write-Host ("=" * 78)
    Write-Host $Title
    Write-Host ("=" * 78)
    & $Python @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Title failed with exit code $LASTEXITCODE"
    }
}

Run-Step "CHECKING PUBLICATION-UPGRADE TESTS" @(
    "-m", "pytest", "-q",
    "tests/test_publication_baselines.py",
    "tests/test_publication_upgrade_diagnostics.py"
)

if ($Mode -in @("quick", "full")) {
    $BaselineArgs = @(
        "scripts/17_run_publication_baselines.py",
        "--config", "configs/publication_upgrade.yaml",
        "--mode", $Mode
    )
    if ($Force) { $BaselineArgs += "--force" }
    Run-Step "TRAINING INDEPENDENT BASELINES ($Mode)" $BaselineArgs
}

Run-Step "GENERATING SAVED-PREDICTION DIAGNOSTICS AND FIGURES" @(
    "scripts/18_run_saved_prediction_diagnostics.py",
    "--config", "configs/publication_upgrade.yaml"
)

Run-Step "VERIFYING PUBLICATION UPGRADE" @(
    "scripts/19_verify_publication_upgrade.py",
    "--config", "configs/publication_upgrade.yaml",
    "--mode", $Mode
)

Write-Host ""
Write-Host ("=" * 78)
Write-Host "PUBLICATION UPGRADE COMPLETED SUCCESSFULLY"
Write-Host ("=" * 78)
Write-Host "Results: outputs\astlingen\publication_upgrade"
