param(
  [string]$ProjectRoot = "D:\Maha\Urban_Drainage",
  [string]$ManuscriptDir = (Join-Path $PSScriptRoot "manuscript")
)
$ErrorActionPreference = "Stop"
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) { $Python = "python" }

& $Python (Join-Path $PSScriptRoot "revision_tools\finalize_depth_storage_strengthening.py") `
    --project-root $ProjectRoot `
    --manuscript-dir $ManuscriptDir
if ($LASTEXITCODE -ne 0) { throw "Depth-storage strengthening failed." }

& $Python (Join-Path $PSScriptRoot "revision_tools\finalize_remaining_diagnostics.py") `
    --project-root $ProjectRoot `
    --manuscript-dir $ManuscriptDir
if ($LASTEXITCODE -ne 0) { throw "Final diagnostic export failed." }

$Latexmk = Get-Command latexmk -ErrorAction SilentlyContinue
if ($null -ne $Latexmk) {
    Push-Location $ManuscriptDir
    try {
        & latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
        if ($LASTEXITCODE -ne 0) { throw "main.tex compilation failed." }
        & latexmk -pdf -interaction=nonstopmode -halt-on-error supplementary.tex
        if ($LASTEXITCODE -ne 0) { throw "supplementary.tex compilation failed." }
        Write-Host "Diagnostics generated and both PDFs compiled successfully." -ForegroundColor Green
    }
    finally { Pop-Location }
}
else {
    Write-Host "Diagnostics generated successfully." -ForegroundColor Green
    Write-Host "latexmk was not found; upload the folder to Overleaf and compile main.tex and supplementary.tex." -ForegroundColor Yellow
}
