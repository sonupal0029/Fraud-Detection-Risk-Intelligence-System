# One-time setup: virtual environment, packages, simulated data, models, risk engine, tests.
# Run from the project folder:   powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
$ErrorActionPreference = "Stop"
if (-not (Test-Path .venv)) { python -m venv .venv }
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m src.data.build_dataset
python -m src.models.train --dataset upi
python -m src.risk.build_engine --dataset upi
python -m pytest -q
Write-Host "`nSetup finished. Start the console with: scripts\run_console.ps1"
