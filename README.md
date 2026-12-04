# Conditional Volatility of the S&P 500: GARCH and GJR-GARCH

**Author:** Ximena Rios Romero · ECON 5371 Econometric Forecasting, UTEP · Fall 2026
**Dashboard:** https://ximenar-r.github.io/sp500-garch-volatility/ · **Repository:** https://github.com/ximenar-r/sp500-garch-volatility

## 1. What this project does

**Research question.** Does volatility of the S&P 500 rise more after market declines than after gains of the
same size (the *leverage effect*), and does modelling that asymmetry improve one-day-ahead volatility forecasts?

I estimate a symmetric **GARCH(1,1)** and an asymmetric **GJR-GARCH(1,1)** model on daily S&P 500 log returns
(January 2006 – September 2026, 5,216 returns), first with normal errors and then with Student-t errors and an
AR(1) mean equation. I then compare the one-day-ahead variance forecasts of both models against a simple
22-day rolling-variance benchmark using MSE, QLIKE and Diebold–Mariano tests, and check the calibration of
approximate 95% forecast intervals. The written paper is in `paper/`.

**Main findings (all reproduced by the code below).** The asymmetry coefficient is positive and highly
significant (γ ≈ 0.23 with t-errors); volatility is very persistent (α + β ≈ 0.996 in GARCH-t); GJR-GARCH has the
lowest QLIKE loss, but its advantage over symmetric GARCH is not statistically significant; both GARCH models
beat the rolling benchmark significantly under QLIKE.

## 2. Data sources

| Series | Source | How to access |
|---|---|---|
| S&P 500 index, daily close (ticker `^GSPC`), 2006-01-01 to 2026-09-29 | Yahoo Finance | https://finance.yahoo.com/quote/%5EGSPC/history/ — downloaded automatically by `code/01_download_clean_data.py` through the `yfinance` Python package (`yf.download("^GSPC", start="2006-01-01", end="2026-09-30")`; the end date is exclusive) |

The file as downloaded is stored, unmodified, in `data/raw/`. Returns are log returns, `r_t = ln(P_t / P_{t-1})`.
Yahoo Finance can occasionally revise historical values, so re-downloading much later may change results in the
last decimals; the files committed in `data/raw/` and `output/` are the ones used in the paper.

## 3. Software requirements

* Python **3.10 or newer** (developed and tested with Python 3.13) — https://www.python.org/downloads/
* Libraries (minimum versions in `requirements.txt`). Exact versions used for the final replication run
  (macOS, installed automatically by `code/run_all.sh`): numpy 2.5.5, pandas 3.1.2, scipy 1.18.1,
  statsmodels 0.15.0, arch 9.0.0, matplotlib 3.11.2, yfinance 1.8.0
  *(the S&P 500 data in `data/raw/` was downloaded with yfinance 1.7.0 on 3 December 2026)*
* [Quarto](https://quarto.org/docs/get-started/) 1.4 or newer (only for the dashboard)

You do **not** need to install the libraries by hand: `code/run_all.sh` creates a private environment (`.venv/`)
and installs everything it needs there, so it cannot clash with other Python installations on your computer.

## 4. Step-by-step replication

Open a terminal (macOS/Linux; on Windows use Git Bash or WSL), go to the repository folder and run:

```bash
bash code/run_all.sh
```

That single command (1) creates the `.venv/` environment and installs the libraries, (2) uses the data already in
`data/raw/` and `data/clean/` (add `--refresh` to download it again from Yahoo Finance), and (3) runs the scripts
below in order. It prints a progress line for each step; the two forecasting steps take roughly 10–30 minutes
each. At the end, every table and figure of the paper is in `output/`.

The scripts can also be run one by one with the Python from `.venv/` (`.venv/bin/python code/<script>.py`):

| Step | Script | What it produces | Paper item |
|---|---|---|---|
| 1 | `01_download_clean_data.py` | `data/raw/sp500_raw_download.csv`, `data/clean/sp500_clean.csv` | Data section |
| 2 | `02_summary_statistics_figures.py` | `output/summary_statistics.csv`, `output/sp500_price_and_returns.png` | Table 1, Figure 1 |
| 3 | `03_baseline_garch.py` | `output/garch11_estimates.csv`, `output/gjr_garch_estimates.csv`, `output/conditional_volatility.png` | Table 2, Figure 2 |
| 4a | `04_specification_forecasts.py --mean Constant` | constant-mean version of the tables (no `_ar1` suffix) | Table 4 text (constant-mean p-values) |
| 4b | `04_specification_forecasts.py --mean AR` | `*_ar1.csv`: Student-t estimates, Ljung–Box, AR(1) check, forecasts, losses, Diebold–Mariano tests, `forecast_volatility_ar1.png` | Tables 3, 4, 5, 6, Figure 4 |
| 5 | `05_unit_root_tests.py` | `output/unit_root_tests.csv` | Appendix Table A1 |
| 6 | `06_news_impact_and_intervals.py` | `output/news_impact_curves.png`, `output/interval_coverage.csv`, `output/interval_bands_covid.png` | Figure 3, Table 7, Figure 5 |

Step 4 can be checked quickly with `--selftest`, which runs on *simulated* data in a throw-away folder and never
touches the real results. Step 6 needs the `_ar1` files from step 4b.

**Troubleshooting.** `No module named ...` means the script was run with a different Python than the one in
`.venv/`; use `bash code/run_all.sh` or `.venv/bin/python code/<script>.py`. If `python3` is older than 3.10, run
`PYTHON=/path/to/python3.12 bash code/run_all.sh`.

## 5. Dashboard

The Quarto dashboard (`dashboard/index.qmd`) shows the raw and transformed series, the main estimation results
and diagnostics, and the forecasts. It reads the files in `output/` and `data/clean/`.

```bash
QUARTO_PYTHON=.venv/bin/python quarto preview dashboard/index.qmd   # view locally (after run_all.sh)
QUARTO_PYTHON=.venv/bin/python quarto publish gh-pages dashboard    # deploy to GitHub Pages (run once the repository is on GitHub)
```

After publishing, put the resulting URL at the top of this README and in the GitHub repository's "About" box.

## 6. Folder structure

```
.
├── README.md                this file
├── requirements.txt         Python libraries with versions
├── data/
│   ├── raw/                 S&P 500 data exactly as downloaded (never edited)
│   └── clean/               sp500_clean.csv: price, log return (decimal), return in percent
├── code/
│   ├── utils.py             shared paths, sample dates and helper functions
│   ├── 01_download_clean_data.py … 06_news_impact_and_intervals.py   analysis scripts, run in order
│   └── run_all.sh           runs the whole pipeline
├── output/                  every table (CSV) and figure (PNG) produced by the code
├── paper/                   the written paper (submitted PDF)
└── dashboard/               Quarto dashboard (index.qmd, _quarto.yml)
```

## 7. AI disclosure

Claude (Anthropic) helped draft and debug the Python code and write the documentation. I ran all code on my own
data and checked the results against the paper. Details are in the AI disclosure at the end of the paper.
