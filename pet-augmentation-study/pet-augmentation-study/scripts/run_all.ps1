# Full pipeline. Run with:
#   powershell -ExecutionPolicy Bypass -File scripts/run_all.ps1
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = ".\.venv\Scripts\python.exe"

function Step($label, [scriptblock]$body) {
    Write-Host "== $label"
    & $body
    if ($LASTEXITCODE -ne 0) { throw "step failed: $label (exit $LASTEXITCODE)" }
}

Step "main grid"        { & $py -m src.run_experiments --budget-minutes 330 }
Step "extra flip seeds" { & $py scripts/add_flip_seeds.py }
Step "epoch control"    { & $py scripts/run_ep60.py }
Step "analysis"         { & $py -m src.analyze }
Step "BN recalibration" { & $py -m src.bn_recalibrate }
Step "grad-cam"         { & $py -m src.gradcam }
Step "paired stats"     { & $py -m src.paired_stats }
Step "analysis again"   { & $py -m src.analyze }
Step "report markdown"  { & $py scripts/fill_report.py }
Step "report pdf"       { & $py scripts/make_report.py }

Write-Host "done: report/report.pdf"
