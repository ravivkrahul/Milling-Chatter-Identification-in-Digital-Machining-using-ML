#!/usr/bin/env bash
# macOS / Linux: create .venv in this folder and install the required libraries.
# Run from this folder:  bash setup_venv.sh
set -e
cd "$(dirname "$0")"
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -c "import numpy, scipy, pandas, openpyxl, matplotlib, sklearn; print('All libraries installed.')"
echo "Done. Run the models with:  .venv/bin/python run_all.py"
