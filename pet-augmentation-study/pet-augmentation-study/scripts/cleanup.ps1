# Removes everything this project installed or downloaded except the code and
# the report. Nothing outside the project directory is touched.
#
#   powershell -ExecutionPolicy Bypass -File scripts/cleanup.ps1
#   powershell -ExecutionPolicy Bypass -File scripts/cleanup.ps1 -KeepVenv
param([switch]$KeepVenv)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

function Remove-IfExists($path) {
    if (Test-Path $path) {
        Write-Host "removing $path"
        Remove-Item -Recurse -Force $path
    }
}

# PyTorch + CUDA wheels, Python packages
if (-not $KeepVenv) { Remove-IfExists ".venv" }

# Oxford-IIIT Pet download and the 1.4 GB uint8 cache
Remove-IfExists "data"

# Checkpoints and per-run logs (small; keep results/figures and runs.jsonl)
Remove-IfExists "results\checkpoints"
Remove-IfExists "results\gradcam"
Remove-IfExists "results\failures.log"
Remove-IfExists "results\run.log"

Get-ChildItem -Recurse -Directory -Filter "__pycache__" | Remove-Item -Recurse -Force
Remove-IfExists ".pytest_cache"

Write-Host ""
Write-Host "Clean. Kept: src/, tests/, report/, results/figures, results/runs.jsonl, docs/"
Write-Host "A full rerun needs scripts/setup.ps1 again (torch download ~2.5 GB)."
