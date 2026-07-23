[CmdletBinding()]
param(
    [switch]$Clean,
    [switch]$RecreateEnvironment,
    [switch]$SkipInstall,
    [switch]$SkipTests
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

$VenvDir = Join-Path $ProjectRoot ".venv"
$Python = Join-Path $VenvDir "Scripts\python.exe"
$Outputs = Join-Path $ProjectRoot "outputs"

function Remove-GeneratedArtifacts {
    $generated = @(
        (Join-Path $ProjectRoot "data\interim"),
        (Join-Path $ProjectRoot "data\processed"),
        $Outputs
    )
    foreach ($path in $generated) {
        if (Test-Path $path) {
            Write-Host "Removing generated path: $path"
            Remove-Item $path -Recurse -Force
        }
    }
    New-Item -ItemType Directory -Path $Outputs -Force | Out-Null
}

function New-ProjectEnvironment {
    if (Test-Path $VenvDir) {
        Remove-Item $VenvDir -Recurse -Force
    }

    if (Get-Command py -ErrorAction SilentlyContinue) {
        & py -3.12 -m venv $VenvDir
    }
    elseif (Get-Command python -ErrorAction SilentlyContinue) {
        & python -m venv $VenvDir
    }
    else {
        throw "Python was not found. Install 64-bit Python 3.12 and rerun."
    }

    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $Python)) {
        throw "Failed to create the isolated Python environment: $VenvDir"
    }
}

function Invoke-Checked {
    param(
        [Parameter(Mandatory = $true)][string]$Label,
        [Parameter(Mandatory = $true)][string]$Executable,
        [Parameter(Mandatory = $true)][string[]]$Arguments
    )

    Write-Host ""
    Write-Host "------------------------------------------------------------"
    Write-Host $Label
    Write-Host "------------------------------------------------------------"
    Write-Host "$Executable $($Arguments -join ' ')"
    & $Executable @Arguments
    $code = $LASTEXITCODE
    if ($null -eq $code) { $code = 0 }
    if ($code -ne 0) {
        throw "$Label failed with exit code $code."
    }
    Write-Host "$Label PASSED"
}

if ($Clean) {
    Remove-GeneratedArtifacts
}
else {
    New-Item -ItemType Directory -Path $Outputs -Force | Out-Null
}

if ($RecreateEnvironment) {
    New-ProjectEnvironment
}
elseif (-not (Test-Path $Python)) {
    New-ProjectEnvironment
}

$LogDir = Join-Path $Outputs "runner_logs"
New-Item -ItemType Directory -Path $LogDir -Force | Out-Null
$Stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$Log = Join-Path $LogDir "full_reproduction_$Stamp.log"
Start-Transcript -Path $Log -Force | Out-Null

try {
    Write-Host "============================================================"
    Write-Host " URBAN DRAINAGE DIGITAL TWIN - COMPLETE REPRODUCTION v1.0.0"
    Write-Host " Full-year SWMM + GNN training + all publication analyses"
    Write-Host "============================================================"
    Write-Host "Project root: $ProjectRoot"
    Write-Host "Python:       $Python"
    Write-Host "Log:          $Log"
    Write-Host "Clean run:    $Clean"

    if (-not $SkipInstall) {
        Invoke-Checked "[1/18] Upgrade packaging tools" $Python @(
            "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"
        )
        Invoke-Checked "[2/18] Install the exact verified dependency set" $Python @(
            "-m", "pip", "install", "-r", "requirements-lock.txt"
        )
        Invoke-Checked "[3/18] Install the research package in editable mode" $Python @(
            "-m", "pip", "install", "-e", ".", "--no-deps"
        )
    }
    else {
        Write-Host "[1-3/18] Installation skipped by request."
    }

    if (-not $SkipTests) {
        Invoke-Checked "[4/18] Run unit and regression tests" $Python @(
            "-m", "pytest", "-q"
        )
    }
    else {
        Write-Host "[4/18] Tests skipped by request."
    }

    $FullConfig = "configs\astlingen_full.yaml"
    $MultiConfig = "configs\multihorizon_study.yaml"
    $ConditionalAddon = "configs\conditional_conformal.yaml"
    $BoundConfig = "configs\bound_preserving.yaml"
    $MergedConfig = "outputs\runtime_configs\multihorizon_with_conformal.yaml"

    Invoke-Checked "[5/18] Check bundled Astlingen source and provenance" $Python @(
        "scripts\01_download_astlingen.py", "--config", $FullConfig
    )
    Invoke-Checked "[6/18] Prepare the portable full-year SWMM input" $Python @(
        "scripts\02_prepare_astlingen_input.py", "--config", $FullConfig
    )
    Invoke-Checked "[7/18] Run the full-year Astlingen hydraulic simulation" $Python @(
        "scripts\03_run_astlingen_hydraulics.py", "--config", $FullConfig
    )
    Invoke-Checked "[8/18] Build chronological graph forecast datasets" $Python @(
        "scripts\04_build_graph_dataset.py", "--config", $FullConfig
    )
    Invoke-Checked "[9/18] Train and evaluate one-step graph models" $Python @(
        "scripts\05_train_one_step_models.py", "--config", $FullConfig
    )
    Invoke-Checked "[10/18] Verify the full-year one-step study" $Python @(
        "scripts\06_verify_one_step_study.py", "--config", $FullConfig
    )

    Invoke-Checked "[11/18] Run all multi-horizon and five-seed experiments" $Python @(
        "scripts\07_run_multihorizon_study.py", "--config", $MultiConfig, "--force"
    )
    Invoke-Checked "[12/18] Aggregate multi-horizon publication outputs" $Python @(
        "scripts\08_aggregate_multihorizon_study.py", "--config", $MultiConfig
    )
    Invoke-Checked "[13/18] Verify the multi-horizon study" $Python @(
        "scripts\09_verify_multihorizon_study.py", "--config", $MultiConfig
    )

    Invoke-Checked "[14/18] Build and run conditional conformal analysis" $Python @(
        "scripts\10_merge_conformal_config.py",
        "--base", $MultiConfig,
        "--addon", $ConditionalAddon,
        "--output", $MergedConfig
    )
    Invoke-Checked "[14/18] Run conditional conformal calibration" $Python @(
        "scripts\11_run_conditional_conformal.py", "--config", $MergedConfig, "--force"
    )
    Invoke-Checked "[15/18] Verify conditional conformal outputs" $Python @(
        "scripts\12_verify_conditional_conformal.py", "--config", $MergedConfig
    )

    Invoke-Checked "[16/18] Run and verify bound-preserving exact projection" $Python @(
        "scripts\13_run_bound_preserving_projection.py", "--config", $BoundConfig, "--force"
    )
    Invoke-Checked "[16/18] Verify bound-preserving outputs" $Python @(
        "scripts\14_verify_bound_preserving_projection.py", "--config", $BoundConfig
    )

    Invoke-Checked "[17/18] Generate all manuscript figures" $Python @(
        "scripts\15_make_manuscript_figures.py", "--project-root", $ProjectRoot
    )
    Invoke-Checked "[18/18] Verify the entire reproduction and hash outputs" $Python @(
        "scripts\16_verify_full_reproduction.py"
    )

    Write-Host ""
    Write-Host "============================================================"
    Write-Host " ALL REPRODUCTION CHECKS PASSED"
    Write-Host "============================================================"
    Write-Host "Final manifest: outputs\FINAL_REPRODUCTION_MANIFEST.json"
    Write-Host "Figures:        outputs\astlingen\manuscript_figures"
    Write-Host "Run log:        $Log"
}
catch {
    Write-Host ""
    Write-Host "============================================================"
    Write-Host " COMPLETE REPRODUCTION FAILED"
    Write-Host "============================================================"
    Write-Host $_.Exception.Message
    Write-Host "Review the log: $Log"
    throw
}
finally {
    try { Stop-Transcript | Out-Null } catch { }
}
