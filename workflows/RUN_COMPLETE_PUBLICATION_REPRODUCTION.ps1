[CmdletBinding()]
param(
    [switch]$Clean,
    [switch]$RecreateEnvironment,
    [switch]$SkipCore,
    [ValidateSet("diagnostics", "quick", "full")]
    [string]$UpgradeMode = "full",
    [switch]$ForceUpgrade
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
$WorkflowDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$Root = Split-Path -Parent $WorkflowDir
Set-Location $Root

if (-not $SkipCore) {
    $coreArgs = @()
    if ($Clean) { $coreArgs += "-Clean" }
    if ($RecreateEnvironment) { $coreArgs += "-RecreateEnvironment" }
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\RUN_ALL_REPRODUCTION.ps1" @coreArgs
    if ($LASTEXITCODE -ne 0) { throw "Core reproduction failed." }
}

$upgradeArgs = @("-Mode", $UpgradeMode)
if ($ForceUpgrade) { $upgradeArgs += "-Force" }
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\workflows\RUN_PUBLICATION_UPGRADE.ps1" @upgradeArgs
if ($LASTEXITCODE -ne 0) { throw "Publication upgrade failed." }

$Python = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) { $Python = "python" }
& $Python ".\revision_tools\finalize_depth_storage_strengthening.py" `
    --project-root $Root `
    --manuscript-dir (Join-Path $Root "manuscript")
if ($LASTEXITCODE -ne 0) { throw "Depth-storage strengthening failed." }

& $Python ".\revision_tools\finalize_remaining_diagnostics.py" `
    --project-root $Root `
    --manuscript-dir (Join-Path $Root "manuscript")
if ($LASTEXITCODE -ne 0) { throw "Final diagnostic export failed." }

Write-Host ""
Write-Host "============================================================"
Write-Host " COMPLETE PUBLICATION REPRODUCTION PASSED"
Write-Host "============================================================"
Write-Host "Core outputs:        outputs\astlingen"
Write-Host "Upgrade outputs:     outputs\astlingen\publication_upgrade"
Write-Host "Manuscript results:  manuscript\revision_data"
