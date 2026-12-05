"""
01_download_clean_data.py -- download the S&P 500 and build the cleaned dataset.

Purpose : download daily S&P 500 index data (Yahoo Finance, ticker ^GSPC) for Jan 2006 - Sep 2026,
          save the file exactly as downloaded, then compute daily log returns.
Inputs  : none (downloads from Yahoo Finance through the `yfinance` package).
Outputs : data/raw/sp500_raw_download.csv   original download, unmodified
          data/clean/sp500_clean.csv         Price, LogReturn (decimal), ReturnPct (percent)
"""
import numpy as np
import pandas as pd
import yfinance as yf

from utils import (TICKER, START, END, RAW_FILE, CLEAN_FILE, ensure_dirs)

ensure_dirs()
print("yfinance version:", yf.__version__)          

# ---- Step 1: download and keep the raw file untouched (data/raw is never edited) ----
raw = yf.download(TICKER, start=START, end=END, auto_adjust=True, progress=False)
if isinstance(raw.columns, pd.MultiIndex):         
    raw.columns = raw.columns.get_level_values(0)
raw.to_csv(RAW_FILE)

# ---- Step 2: clean. Only the closing level is needed; drop missing days ----
data = raw[["Close"]].rename(columns={"Close": "Price"}).dropna()

# ---- Step 3: log return r_t = ln(P_t / P_{t-1}). Multiplying by 100 gives percent ----
data["LogReturn"] = np.log(data["Price"] / data["Price"].shift(1))
data = data.dropna()
data["ReturnPct"] = data["LogReturn"] * 100
data.index.name = "Date"
data.to_csv(CLEAN_FILE)

print(f"Prices: {len(data) + 1} days | log returns: {len(data)} | "
      f"{data.index[0].date()} to {data.index[-1].date()}")
