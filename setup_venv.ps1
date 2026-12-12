# Windows: create .venv in this folder and install the required libraries.
# Run from this folder:  powershell -ExecutionPolicy Bypass -File setup_venv.ps1
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (Get-Command py -ErrorAction SilentlyContinue) { py -3.12 -m venv .venv } else { python -m venv .venv }
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import numpy, scipy, pandas, openpyxl, matplotlib, sklearn; print('All libraries installed.')"
Write-Host "Done. Run the models with:  .\.venv\Scripts\python.exe run_all.py"
