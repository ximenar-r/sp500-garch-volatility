"""
05_unit_root_tests.py -- stationarity tests (Appendix Table A1).

Purpose : ADF (null: unit root) and KPSS (null: stationarity) tests on the price level, the log
          price and the log returns, to justify modelling returns rather than prices.
Inputs  : data/raw/sp500_raw_download.csv (all 5,217 daily closing prices; the cleaned file drops the first
          price because it has no return)
Outputs : output/unit_root_tests.csv
"""
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss

from utils import OUT_DIR, RAW_FILE, ensure_dirs

warnings.filterwarnings("ignore")   # statsmodels announces future API changes; they do not affect the numbers

ensure_dirs()
price = pd.read_csv(RAW_FILE, index_col=0, parse_dates=True)["Close"].dropna()   # full price series
ret = np.log(price / price.shift(1)).dropna()                                     # daily log returns
print("n returns:", len(ret))
rows = []


def adf(name, x, reg):
    """Augmented Dickey-Fuller test (lag chosen by AIC); regression 'c' = constant, 'ct' = constant + trend."""
    s, p, lags, n, crit, _ = adfuller(x, regression=reg, autolag="AIC")
    rows.append([name, f"ADF ({reg})", round(s, 3), round(p, 4), lags, round(crit["5%"], 3)])


def kp(name, x, reg):
    """KPSS test of the null of stationarity (automatic lag selection)."""
    s, p, lags, crit = kpss(x, regression=reg, nlags="auto")
    rows.append([name, f"KPSS ({reg})", round(s, 3), round(p, 4), lags, round(crit["5%"], 3)])


adf("Price", price, "c")
adf("Price", price, "ct")
adf("Log return", ret, "c")
adf("Log price", np.log(price), "ct")
adf("Log price (diff)", np.log(price).diff().dropna(), "c")
kp("Price", price, "c")
kp("Log return", ret, "c")

out = pd.DataFrame(rows, columns=["Series", "Test", "Statistic", "p-value", "Lags", "5% critical"])
print(out.to_string(index=False))
out.to_csv(OUT_DIR / "unit_root_tests.csv", index=False)
