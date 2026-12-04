#!/usr/bin/env bash
# run_all.sh -- reproduce every table and figure in the paper with ONE command.
#
# Usage (from anywhere):   bash code/run_all.sh            # uses the data already in data/raw + data/clean
#                          bash code/run_all.sh --refresh  # re-download the S&P 500 data from Yahoo Finance first
#
# What it does: (1) creates a private Python environment in .venv/ so nothing depends on what is
# installed on your computer, (2) installs the libraries in requirements.txt there, (3) runs the
# analysis scripts in order. Needs Python 3.10+ and an internet connection for the first run.
# Step 4 (rolling forecasts) takes roughly 10-30 minutes per run.
set -euo pipefail
cd "$(dirname "$0")/.."                      # always work from the repository root

PY="${PYTHON:-python3}"
if ! "$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
  echo "ERROR: Python 3.10 or newer is required ('$PY' was not found or is too old)."
  echo "Install it from https://www.python.org/downloads/ or run:  PYTHON=/path/to/python3.12 bash code/run_all.sh"
  exit 1
fi

# ---- 1. private environment (avoids 'No module named ...' errors caused by pip/python mismatches) ----
if [ ! -x .venv/bin/python ]; then
  echo ">> Creating virtual environment in .venv/ ..."
  "$PY" -m venv .venv
fi
VPY=.venv/bin/python
echo ">> Installing requirements (first run only takes a few minutes) ..."
"$VPY" -m pip install --quiet --upgrade pip
"$VPY" -m pip install --quiet -r requirements.txt

# ---- 2. data: use the committed files unless they are missing or --refresh is given ----
if [ ! -f data/clean/sp500_clean.csv ] || [ "${1:-}" = "--refresh" ]; then
  echo ">> Step 1/7: downloading data"
  "$VPY" code/01_download_clean_data.py
else
  echo ">> Step 1/7: using existing data in data/ (run with --refresh to download again)"
fi

echo ">> Step 2/7: Table 1 and Figure 1";            "$VPY" code/02_summary_statistics_figures.py
echo ">> Step 3/7: baseline models, Table 2, Figure 2"; "$VPY" code/03_baseline_garch.py
echo ">> Step 4/7: constant-mean version (slow)";       "$VPY" code/04_specification_forecasts.py --mean Constant
echo ">> Step 5/7: main results, Tables 3-6, Figure 4 (slow)"; "$VPY" code/04_specification_forecasts.py --mean AR
echo ">> Step 6/7: unit root tests, Table A1";          "$VPY" code/05_unit_root_tests.py
echo ">> Step 7/7: news impact, Table 7, Figures 3 and 5"; "$VPY" code/06_news_impact_and_intervals.py

echo
echo "Done. All tables and figures are in output/."
echo "To build the dashboard:  QUARTO_PYTHON=.venv/bin/python quarto render dashboard/index.qmd"
