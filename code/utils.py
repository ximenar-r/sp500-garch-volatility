"""
utils.py -- shared settings and helper functions for the whole project.

Purpose : keep file paths, the sample period and small helper functions in one place so
          that every script uses exactly the same definitions.
Inputs  : none (imported by the other scripts in code/).
Outputs : none.
"""
from pathlib import Path

import pandas as pd

# ---- Paths are relative to the repository root, so the project runs on any computer ----
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
CLEAN_DIR = ROOT / "data" / "clean"
OUT_DIR = ROOT / "output"

# ---- Sample definition (Yahoo Finance's "end" date is exclusive: the last day used is 2026-09-29) ----
TICKER = "^GSPC"
START = "2006-01-01"
END = "2026-09-30"

RAW_FILE = RAW_DIR / "sp500_raw_download.csv"
CLEAN_FILE = CLEAN_DIR / "sp500_clean.csv"


def ensure_dirs():
    """Create the data/ and output/ folders if they do not exist yet."""
    for d in (RAW_DIR, CLEAN_DIR, OUT_DIR):
        d.mkdir(parents=True, exist_ok=True)


def load_clean():
    """Read the cleaned data written by 01_download_clean_data.py.

    Returns a DataFrame indexed by date with columns Price (index level),
    LogReturn (decimal, e.g. 0.01 = 1%) and ReturnPct (LogReturn x 100).
    """
    if not CLEAN_FILE.exists():
        raise FileNotFoundError(
            f"{CLEAN_FILE} not found. Run code/01_download_clean_data.py first.")
    return pd.read_csv(CLEAN_FILE, index_col="Date", parse_dates=True)


def param_table(res):
    """Coefficient table (estimate, std. error, t-stat, p-value) from an `arch` result object."""
    return pd.DataFrame({"Coefficient": res.params, "Std. Error": res.std_err,
                         "t-stat": res.tvalues, "p-value": res.pvalues}).round(4)
