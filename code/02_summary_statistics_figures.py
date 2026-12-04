"""
02_summary_statistics_figures.py -- Table 1 (summary statistics) and Figure 1 (raw series).

Purpose : describe the raw price and the log-return series (data section of the paper).
Inputs  : data/clean/sp500_clean.csv
Outputs : output/summary_statistics.csv         Table 1 (returns in decimal form)
          output/sp500_raw_price.png            raw price only
          output/sp500_price_and_returns.png    Figure 1: raw price (top) and log returns (bottom)
"""
import matplotlib
matplotlib.use("Agg")                  # draw to files; no pop-up windows
import matplotlib.pyplot as plt
import pandas as pd

from utils import OUT_DIR, ensure_dirs, load_clean

ensure_dirs()
data = load_clean()

# ---- Table 1: describe() plus skewness and excess kurtosis (pandas kurtosis() is already
#      excess kurtosis, i.e. a normal distribution gives 0) ----
summary = pd.DataFrame({"Raw Price": data["Price"].describe(),
                        "Log Return": data["LogReturn"].describe()})
summary.loc["skew"] = [data["Price"].skew(), data["LogReturn"].skew()]
summary.loc["kurtosis"] = [data["Price"].kurtosis(), data["LogReturn"].kurtosis()]
summary.to_csv(OUT_DIR / "summary_statistics.csv")
print(summary.round(4))

# ---- Raw series figure (required by the guidelines) ----
plt.figure(figsize=(10, 5))
plt.plot(data.index, data["Price"], linewidth=1)
plt.title("S&P 500 Index (^GSPC) Daily Closing Price, Jan 2006 - Sep 2026")
plt.xlabel("Date"); plt.ylabel("Index level"); plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_DIR / "sp500_raw_price.png", dpi=300)
plt.close()

# ---- Figure 1: price and returns together, to show the trend and the volatility clustering ----
fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
axes[0].plot(data.index, data["Price"], linewidth=1, color="steelblue")
axes[0].set_title("S&P 500 Index (^GSPC) Daily Closing Price, Jan 2006 - Sep 2026")
axes[0].set_ylabel("Index level"); axes[0].grid(alpha=0.3)
axes[1].plot(data.index, data["LogReturn"], linewidth=0.5, color="darkred")
axes[1].set_title("S&P 500 Daily Log Returns, Jan 2006 - Sep 2026")
axes[1].set_xlabel("Date"); axes[1].set_ylabel("Log return"); axes[1].grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_DIR / "sp500_price_and_returns.png", dpi=300)
plt.close()
print("Saved Table 1 data and figures to output/")
