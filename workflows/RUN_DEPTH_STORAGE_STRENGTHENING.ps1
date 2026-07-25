[CmdletBinding()]
param(
    [string]$ProjectRoot = "D:\Maha\Urban_Drainage",
    [string]$ManuscriptDir = "",
    [switch]$SkipTests,
    [switch]$Compile
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
$WorkflowDir = $PSScriptRoot
$PackageRoot = Split-Path -Parent $WorkflowDir
if ([string]::IsNullOrWhiteSpace($ManuscriptDir)) {
    $ManuscriptDir = Join-Path $PackageRoot "manuscript"
}
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    $Python = (Get-Command python -ErrorAction Stop).Source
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

if (-not (Test-Path $ProjectRoot)) {
    throw "Project root was not found: $ProjectRoot"
}
if (-not (Test-Path $ManuscriptDir)) {
    throw "Manuscript directory was not found: $ManuscriptDir"
}

if (-not $SkipTests) {
    Push-Location $PackageRoot
    try {
        $env:PYTHONPATH = (Join-Path $PackageRoot "src")
        Run-Step "CHECKING DEPTH-STORAGE DIAGNOSTIC TESTS" @(
            "-m", "pytest", "-q", "tests/test_publication_upgrade_diagnostics.py"
        )
    }
    finally {
        Pop-Location
    }
}

Run-Step "RUNNING NO-TRAINING DEPTH-STORAGE CONSISTENCY AUDIT" @(
    (Join-Path $PackageRoot "revision_tools\finalize_depth_storage_strengthening.py"),
    "--project-root", $ProjectRoot,
    "--manuscript-dir", $ManuscriptDir
)

if ($Compile) {
    $Latexmk = Get-Command latexmk -ErrorAction SilentlyContinue
    if ($null -eq $Latexmk) {
        Write-Host "latexmk was not found. The diagnostic passed; compile main.tex and supplementary.tex in Overleaf." -ForegroundColor Yellow
    }
    else {
        Push-Location $ManuscriptDir
        try {
            & latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
            if ($LASTEXITCODE -ne 0) { throw "main.tex compilation failed." }
            & latexmk -pdf -interaction=nonstopmode -halt-on-error supplementary.tex
            if ($LASTEXITCODE -ne 0) { throw "supplementary.tex compilation failed." }
        }
        finally {
            Pop-Location
        }
    }
}

Write-Host ""
Write-Host ("=" * 78)
Write-Host "DEPTH-STORAGE STRENGTHENING COMPLETED SUCCESSFULLY" -ForegroundColor Green
Write-Host ("=" * 78)
Write-Host "Project results: $ProjectRoot\outputs\astlingen\depth_storage_consistency"
Write-Host "Updated manuscript: $ManuscriptDir"
