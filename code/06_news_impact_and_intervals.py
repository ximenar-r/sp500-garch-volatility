"""
06_news_impact_and_intervals.py -- news impact curves (Figure 3) and 95% forecast intervals (Table 7, Figure 5).

Purpose : (1) translate the asymmetry coefficient gamma into volatility: next-day volatility as a function
              of yesterday's shock, holding yesterday's volatility at 1%;
          (2) check calibration of the one-day-ahead forecasts: build approximate 95% intervals
              +/- q * sigma (zero conditional mean) and count how often |return| falls outside.
Inputs  : output/garch_t_estimates_ar1.csv, output/gjr_garch_t_estimates_ar1.csv  (from script 04, --mean AR)
          output/forecasts_ar1.csv                                                  (from script 04, --mean AR)
Outputs : output/news_impact_curves.png        Figure 3
          output/interval_coverage.csv         Table 7
          output/interval_bands_covid.png      Figure 5
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from utils import OUT_DIR

gp = pd.read_csv(OUT_DIR / "garch_t_estimates_ar1.csv", index_col=0)["Coefficient"]
jp = pd.read_csv(OUT_DIR / "gjr_garch_t_estimates_ar1.csv", index_col=0)["Coefficient"]
fc = pd.read_csv(OUT_DIR / "forecasts_ar1.csv", index_col="Date", parse_dates=True)

# =====================================================================
# 1. News impact curves: sigma_t^2 = omega + alpha e^2 + gamma e^2 1(e<0) + beta * sigma_{t-1}^2,
#    with yesterday's variance fixed at 1 (volatility 1%) so only the size and sign of the shock matter.
# =====================================================================


def news_impact(p, shock, asym, prev_var=1.0):
    """Next-day volatility (%) after a return shock (in %), given yesterday's variance `prev_var`."""
    var = p["omega"] + p["alpha[1]"] * shock**2 + p["beta[1]"] * prev_var
    if asym:
        var = var + p["gamma[1]"] * shock**2 * (shock < 0)
    return np.sqrt(var)


x = np.linspace(-5, 5, 401)
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.plot(x, news_impact(gp, x, False), color="tab:blue", lw=2, label="GARCH(1,1)-t (symmetric)")
ax.plot(x, news_impact(jp, x, True), color="tab:red", lw=2, label="GJR-GARCH(1,1)-t (asymmetric)")
ax.axvline(0, color="grey", lw=0.6)
for s_, ha in [(-2, "right"), (2, "left")]:
    v = float(news_impact(jp, np.array([s_]), True)[0])
    ax.annotate(f"after a {s_:+d}% day: {v:.2f}%", (s_, v), xytext=(s_ + (-0.2 if s_ < 0 else 0.2), v - 0.28),
                ha=ha, color="tab:red", fontsize=8)
ax.set_title("News impact curves (yesterday's volatility fixed at 1%)", fontsize=10)
ax.set_xlabel("Yesterday's shock, $\\epsilon_{t-1}$ (%)")
ax.set_ylabel("Today's volatility, $\\sigma_t$ (%)")
ax.legend(loc="upper center", fontsize=8, frameon=False)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_DIR / "news_impact_curves.png", dpi=300)
plt.close()
print("GJR volatility after -2% / +2%:",
      [round(float(news_impact(jp, np.array([s_]), True)[0]), 2) for s_ in (-2, 2)],
      "| GARCH symmetric:", round(float(news_impact(gp, np.array([2.0]), False)[0]), 2))

# =====================================================================
# 2. Approximate 95% intervals. Forecast sd = sqrt(variance forecast); interval = +/- q * sd.
#    For the t models q is the 97.5% quantile of the t distribution rescaled to unit variance,
#    using the full-sample degrees of freedom nu. The rolling benchmark has no distribution: q = 1.96.
# =====================================================================


def std_t_quantile(nu, level=0.975):
    """Quantile of a Student-t rescaled to variance 1: t_q * sqrt((nu-2)/nu)."""
    return stats.t.ppf(level, nu) * np.sqrt((nu - 2) / nu)


models = {"GARCH(1,1)-t": ("GARCH", std_t_quantile(gp["nu"])),
          "GJR-GARCH(1,1)-t": ("GJR-GARCH", std_t_quantile(jp["nu"])),
          "Rolling 22-day variance": ("Rolling 22-day", 1.96)}
absret = np.sqrt(fc["Proxy (r^2)"])                     # |return| in %

rows, outside = [], {}
for label, (col, q) in models.items():
    out_mask = absret > q * np.sqrt(fc[col])
    outside[label] = out_mask
    rows.append({"Model": label, "Quantile q": round(q, 3), "Days outside": int(out_mask.sum()),
                 "Share outside": f"{out_mask.mean():.1%}", "Nominal": "5%"})
cov = pd.DataFrame(rows)
cov.to_csv(OUT_DIR / "interval_coverage.csv", index=False)
print(f"\nForecast days: {len(fc)}\n", cov.to_string(index=False))

# ---- Figure 5: intervals during the COVID-19 crash (GJR-GARCH vs. rolling benchmark) ----
lo, hi = "2020-02-01", "2020-06-30"
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for ax, (label, color) in zip(axes, [("GJR-GARCH(1,1)-t", "tab:orange"), ("Rolling 22-day variance", "tab:gray")]):
    col, q = models[label]
    sub, ab, om = fc.loc[lo:hi], absret.loc[lo:hi], outside[label].loc[lo:hi]
    ax.fill_between(sub.index, 0, q * np.sqrt(sub[col]), color=color, alpha=0.35, label="95% range")
    ax.scatter(sub.index[~om], ab[~om], s=8, color="black", alpha=0.6)
    ax.scatter(sub.index[om], ab[om], s=22, color="red", marker="D", label="outside the interval")
    ax.set_title(f"{label}\n{int(om.sum())} days outside the 95% range", fontsize=9)
    ax.grid(alpha=0.3)
axes[0].set_ylabel("Size of the day's move, %")
fig.autofmt_xdate()
plt.tight_layout()
plt.savefig(OUT_DIR / "interval_bands_covid.png", dpi=300)
plt.close()
