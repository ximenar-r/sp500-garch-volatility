"""
04_specification_forecasts.py -- specification checks and out-of-sample volatility forecasts.

Purpose : (A) Student-t vs normal errors, Ljung-Box tests, AR(1) mean check, persistence and the
              likelihood-ratio test of gamma = 0;
          (B) rolling one-day-ahead variance forecasts (GARCH, GJR-GARCH, 22-day rolling variance),
              MSE and QLIKE losses, and Diebold-Mariano tests with Newey-West standard errors.
Inputs  : data/clean/sp500_clean.csv
Outputs : output/garch_t_estimates*.csv, gjr_garch_t_estimates*.csv, normal_vs_t*.csv, ljung_box*.csv,
          ar_check*.csv, forecasts*.csv, forecast_losses*.csv, dm_tests*.csv, forecast_volatility*.png
          (the suffix "_ar1" is added when the AR(1) mean is used).
Usage   : python code/04_specification_forecasts.py --mean AR         # main results (Tables 3-6, Figure 4)
          python code/04_specification_forecasts.py --mean Constant   # constant-mean version (Table 4 comparison text)
          python code/04_specification_forecasts.py --selftest        # quick run on SIMULATED data (not real results)
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.api as sm
from arch import arch_model
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox

from utils import OUT_DIR as _OUT, ensure_dirs, load_clean

warnings.filterwarnings("ignore")
# ---------------- where everything is saved ----------------
SELFTEST = "--selftest" in sys.argv
ensure_dirs()
OUT_DIR = "output_selftest" if SELFTEST else str(_OUT)   # test runs never touch the real results
os.makedirs(OUT_DIR, exist_ok=True)


def out(filename):
    base, ext = os.path.splitext(filename)
    return os.path.join(OUT_DIR, base + SUFFIX + ext)


# ---------------- settings you can change ----------------
MEAN_MODEL = "AR"     # "AR" = AR(1) mean equation (main results), "Constant" = constant mean
if "--mean" in sys.argv:   # choose from the command line: --mean AR  or  --mean Constant
    MEAN_MODEL = sys.argv[sys.argv.index("--mean") + 1]
assert MEAN_MODEL in ("AR", "Constant"), "--mean must be AR or Constant"
SUFFIX = "_ar1" if MEAN_MODEL == "AR" else ""   # added to file names so the two versions never overwrite each other
DIST = "t"            # error distribution for the volatility models ("t" or "normal")
WINDOW = 2500         # trading days used to estimate the models (about 10 years), rolling
REFIT_EVERY = 5       # re-estimate every N days (1 = every day, slower). Between refits the
                      # variance forecast is still updated every day with the newest return.
ROLL = 22             # window of the rolling-window standard deviation benchmark (about 1 month)
LB_LAGS = [10, 20]    # lags for the Ljung-Box tests
if SELFTEST:
    WINDOW, REFIT_EVERY = 800, 25

# ---------------- 1. Data (cleaned file made by 01_download_clean_data.py) ----------------
if SELFTEST:
    rng = np.random.default_rng(1)
    n = 1800
    e = np.zeros(n); s2 = np.full(n, 1.0)
    for t in range(1, n):
        s2[t] = 0.03 + 0.02 * e[t-1]**2 + 0.15 * e[t-1]**2 * (e[t-1] < 0) + 0.87 * s2[t-1]
        e[t] = np.sqrt(s2[t]) * rng.standard_t(6) / np.sqrt(6/4)
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = 0.04 - 0.06 * x[t-1] + e[t]
    r = pd.Series(x, index=pd.bdate_range("2019-01-02", periods=n), name="LogReturn")
else:
    r = load_clean()["ReturnPct"]          # returns in percent
r.name = "LogReturn"
print("Observations:", len(r), " from", r.index[0].date(), "to", r.index[-1].date())


def param_table(res):
    """Coefficient table (estimate, std. error, t-stat, p-value) from an `arch` result."""
    return pd.DataFrame({"Coefficient": res.params, "Std. Error": res.std_err,
                         "t-stat": res.tvalues, "p-value": res.pvalues}).round(4)


def make_model(y, asym, dist, mean=None):
    """GARCH(1,1) (asym=False) or GJR-GARCH(1,1) (asym=True) with the chosen errors and mean equation."""
    mean = mean or MEAN_MODEL
    kw = {"lags": 1} if mean == "AR" else {}
    return arch_model(y, mean=mean, vol="GARCH", p=1, o=int(asym), q=1, dist=dist, **kw)


# =====================================================================
# PART A. SPECIFICATION CHECKS
# =====================================================================
print("\n" + "=" * 70 + "\nPART A. SPECIFICATION CHECKS\n" + "=" * 70)
print(f"Mean equation for the main models: {MEAN_MODEL}")

fits = {}
for name, o in [("GARCH", 0), ("GJR-GARCH", 1)]:
    for dist in ["normal", "t"]:
        fits[(name, dist)] = make_model(r, asym=bool(o), dist=dist).fit(disp="off")

print("\n--- Student-t estimates ---")
for name in ["GARCH", "GJR-GARCH"]:
    res = fits[(name, "t")]
    print(f"\n{name} with Student-t errors")
    print(res.summary())
    param_table(res).to_csv(out(f"{name.lower().replace('-', '_')}_t_estimates.csv"))

print("\n--- Normal vs Student-t (lower AIC/BIC is better) ---")
rows = []
for (name, dist), res in fits.items():
    rows.append({"Model": name, "Errors": dist, "Log-likelihood": res.loglikelihood,
                 "AIC": res.aic, "BIC": res.bic})
cmp_df = pd.DataFrame(rows).round(1)
print(cmp_df.to_string(index=False))
cmp_df.to_csv(out("normal_vs_t.csv"), index=False)

# Persistence, half-life, long-run volatility for the t models
print("\n--- Persistence and long-run volatility (Student-t models) ---")
g = fits[("GARCH", "t")].params
pers_g = g["alpha[1]"] + g["beta[1]"]
print(f"GARCH-t: alpha+beta = {pers_g:.4f}, half-life = {np.log(.5)/np.log(pers_g):.1f} days, "
      f"long-run vol = {np.sqrt(g['omega']/(1-pers_g)):.4f}% daily "
      f"({np.sqrt(g['omega']/(1-pers_g))*np.sqrt(252):.2f}% annualized), nu = {g['nu']:.2f}")
j = fits[("GJR-GARCH", "t")].params
pers_j = j["alpha[1]"] + j["gamma[1]"] / 2 + j["beta[1]"]
print(f"GJR-t:   alpha+gamma/2+beta = {pers_j:.4f}, half-life = {np.log(.5)/np.log(pers_j):.1f} days, "
      f"long-run vol = {np.sqrt(j['omega']/(1-pers_j)):.4f}% daily "
      f"({np.sqrt(j['omega']/(1-pers_j))*np.sqrt(252):.2f}% annualized), nu = {j['nu']:.2f}")

# Likelihood-ratio test of gamma = 0 under t errors
lr = 2 * (fits[("GJR-GARCH", "t")].loglikelihood - fits[("GARCH", "t")].loglikelihood)
print(f"\nLikelihood ratio test of gamma = 0 (t errors): LR = {lr:.1f}, "
      f"p-value = {stats.chi2.sf(lr, 1):.4g}  (5% critical value 3.84, 0.1% critical value 10.83)")

# ---- Ljung-Box tests ----
print("\n--- Ljung-Box tests (p > 0.05 means no leftover autocorrelation) ---")
series = {"Returns": r, "Squared returns": r**2}
for name in ["GARCH", "GJR-GARCH"]:
    sr = fits[(name, "t")].std_resid.dropna()
    series[f"{name}-t standardized residuals"] = sr
    series[f"{name}-t squared standardized residuals"] = sr**2
lb_rows = []
for label, x in series.items():
    lb = acorr_ljungbox(x, lags=LB_LAGS, return_df=True)
    for lag in LB_LAGS:
        lb_rows.append({"Series": label, "Lag": lag, "Q-stat": lb.loc[lag, "lb_stat"],
                        "p-value": lb.loc[lag, "lb_pvalue"]})
lb_df = pd.DataFrame(lb_rows)
lb_df[["Q-stat", "p-value"]] = lb_df[["Q-stat", "p-value"]].round(4)
print(lb_df.to_string(index=False))
lb_df.to_csv(out("ljung_box.csv"), index=False)

# ---- AR(1) in the mean? ----
print("\n--- Does the mean equation need an AR(1) term? (GARCH-t) ---")
ar = make_model(r, asym=False, dist=DIST, mean="AR").fit(disp="off")
base = make_model(r, asym=False, dist=DIST, mean="Constant").fit(disp="off")
ar_name = ar.params.index[1]                 # first mean parameter after the constant
ar_df = pd.DataFrame({
    "Model": ["Constant mean", "AR(1) mean"],
    "AR(1) coefficient": [np.nan, ar.params[ar_name]],
    "AR(1) p-value": [np.nan, ar.pvalues[ar_name]],
    "AIC": [base.aic, ar.aic], "BIC": [base.bic, ar.bic]}).round(4)
print(ar_df.to_string(index=False))
ar_df.to_csv(out("ar_check.csv"), index=False)

# =====================================================================
# PART B. ROLLING ONE-DAY-AHEAD FORECASTS
# =====================================================================
print("\n" + "=" * 70 + "\nPART B. OUT-OF-SAMPLE FORECASTS\n" + "=" * 70)
print(f"Window = {WINDOW} days (rolling), re-estimated every {REFIT_EVERY} days, "
      f"errors = {DIST}, mean = {MEAN_MODEL}, benchmark = {ROLL}-day rolling std")


def next_var(p, e_prev, s2_prev, asym):
    """One-step-ahead variance: omega + alpha e^2 + gamma e^2 1(e<0) + beta s2."""
    out = p["omega"] + p["alpha[1]"] * e_prev**2 + p["beta[1]"] * s2_prev
    if asym:
        out += p["gamma[1]"] * e_prev**2 * (e_prev < 0)
    return out


def resid(p, i):
    """Mean-equation residual of day i. Constant mean: r_i - mu. AR(1): r_i - c - phi * r_(i-1)."""
    c = p.iloc[0]
    phi = p.iloc[1] if MEAN_MODEL == "AR" else 0.0
    return rv[i] - c - phi * rv[i - 1]


def valid(p, asym):
    """True if re-estimated parameters are admissible: omega>0, alpha,beta>=0 and persistence < 1."""
    pers = p["alpha[1]"] + p["beta[1]"] + (p["gamma[1]"] / 2 if asym else 0)
    return p["omega"] > 0 and p["alpha[1]"] >= 0 and p["beta[1]"] >= 0 and pers < 1


rv = r.values


def rolling_forecasts(asym):
    """Rolling-window one-day-ahead variance forecasts for the whole evaluation sample.

    Re-estimates on the last WINDOW days every REFIT_EVERY days; between re-estimations the
    variance recursion is updated every day with the newest return (information up to t-1 only).
    """
    n = len(r)
    start = WINDOW
    fc = np.full(n, np.nan)
    params, s2_cur = None, None
    skipped, checked = 0, False
    for i in range(start, n):
        if (i - start) % REFIT_EVERY == 0:
            res = make_model(r.iloc[i - WINDOW:i], asym=asym, dist=DIST).fit(disp="off")
            p = res.params
            if valid(p, asym):
                params = p
                s2_last = res.conditional_volatility.iloc[-1] ** 2        # variance of day i-1
                s2_cur = next_var(params, resid(params, i - 1), s2_last, asym)   # forecast for day i
                if not checked:                                            # one-time sanity check
                    arch_fc = res.forecast(horizon=1, reindex=False).variance.iloc[-1, 0]
                    print(f"  check ({'GJR' if asym else 'GARCH'}): manual forecast {s2_cur:.6f} "
                          f"vs arch forecast {arch_fc:.6f}")
                    checked = True
            else:
                skipped += 1
                if params is None:
                    raise RuntimeError("First estimation was not valid; try a longer WINDOW.")
        fc[i] = s2_cur
        e_i = resid(params, i)
        s2_cur = next_var(params, e_i, s2_cur, asym)                       # forecast for day i+1
    print(f"  {'GJR-GARCH' if asym else 'GARCH'}: skipped {skipped} invalid re-estimations")
    return pd.Series(fc, index=r.index)


fc = pd.DataFrame(index=r.index)
fc["GARCH"] = rolling_forecasts(asym=False)
fc["GJR-GARCH"] = rolling_forecasts(asym=True)
fc[f"Rolling {ROLL}-day"] = r.rolling(ROLL).var().shift(1)     # uses returns up to the previous day only
fc["Proxy (r^2)"] = r**2
fc = fc.iloc[WINDOW:].dropna()
models = ["GARCH", "GJR-GARCH", f"Rolling {ROLL}-day"]
print(f"\nEvaluation sample: {len(fc)} days, {fc.index[0].date()} to {fc.index[-1].date()}")
fc.round(6).to_csv(out("forecasts.csv"))

# ---- Loss functions ----
proxy = fc["Proxy (r^2)"]
mse = {m: (proxy - fc[m]) ** 2 for m in models}
qlike = {m: np.log(fc[m]) + proxy / fc[m] for m in models}
loss_df = pd.DataFrame({"MSE": {m: mse[m].mean() for m in models},
                        "QLIKE": {m: qlike[m].mean() for m in models}}).round(4)
print("\n--- Average forecast loss (lower is better) ---")
print(loss_df)
loss_df.to_csv(out("forecast_losses.csv"))


# ---- Diebold-Mariano tests ----
def dm_test(l1, l2):
    """Diebold-Mariano test of equal loss: regress the loss differential on a constant with
    Newey-West (HAC) standard errors. Returns (mean difference, t-statistic, p-value)."""
    d = (l1 - l2).values
    L = int(4 * (len(d) / 100) ** (2 / 9))                      # Newey-West lag rule
    res = sm.OLS(d, np.ones(len(d))).fit(cov_type="HAC", cov_kwds={"maxlags": L})
    return res.params[0], res.tvalues[0], res.pvalues[0]


dm_rows = []
pairs = [("GARCH", "GJR-GARCH"), ("GARCH", models[2]), ("GJR-GARCH", models[2])]
for loss_name, loss in [("MSE", mse), ("QLIKE", qlike)]:
    for a, b in pairs:
        md, stat, p = dm_test(loss[a], loss[b])
        better = a if md < 0 else b
        dm_rows.append({"Loss": loss_name, "Model A": a, "Model B": b,
                        "Mean loss diff (A-B)": md, "DM stat": stat, "p-value": p,
                        "Lower loss": better,
                        "Significant at 5%": "yes" if p < 0.05 else "no"})
dm_df = pd.DataFrame(dm_rows)
dm_df[["Mean loss diff (A-B)", "DM stat", "p-value"]] = dm_df[["Mean loss diff (A-B)", "DM stat", "p-value"]].round(4)
print("\n--- Diebold-Mariano tests (negative DM stat: Model A has the lower loss) ---")
print(dm_df.to_string(index=False))
dm_df.to_csv(out("dm_tests.csv"), index=False)

# ---- Figure ----
panels = [(None, None, "Full evaluation sample")]
if len(fc.loc["2020-02-01":"2020-06-30"]) > 0:           # add the COVID zoom only if it is in the sample
    panels.append(("2020-02-01", "2020-06-30", "Zoom: COVID-19 crash"))
fig, axes = plt.subplots(len(panels), 1, figsize=(10, 4 * len(panels) + 0.5), squeeze=False)
axes = axes[:, 0]
colors = {"GARCH": "tab:blue", "GJR-GARCH": "tab:red", models[2]: "tab:gray"}
for ax, (lo, hi, title) in zip(axes, panels):
    sub = fc if lo is None else fc.loc[lo:hi]
    ax.plot(sub.index, np.sqrt(sub[models[2]]), color=colors[models[2]], lw=0.8, label=models[2])
    ax.plot(sub.index, np.sqrt(sub["GARCH"]), color=colors["GARCH"], lw=1, label="GARCH(1,1)")
    ax.plot(sub.index, np.sqrt(sub["GJR-GARCH"]), color=colors["GJR-GARCH"], lw=1, label="GJR-GARCH(1,1)")
    ax.scatter(sub.index, np.sqrt(sub["Proxy (r^2)"]), s=4 if lo is None else 12, color="black",
               alpha=0.35, label="|return| (realized proxy)")
    ax.set_title(f"One-day-ahead volatility forecasts: {title}")
    ax.set_ylabel("Daily volatility (%)")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", fontsize=8)
axes[-1].set_xlabel("Date")
plt.tight_layout()
plt.savefig(out("forecast_volatility.png"), dpi=300)
plt.close()
print(f"\nDone. Tables and the figure were saved in: {os.path.abspath(OUT_DIR)}")
