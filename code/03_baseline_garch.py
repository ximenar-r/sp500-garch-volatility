"""
03_baseline_garch.py -- baseline GARCH(1,1) and GJR-GARCH(1,1) (constant mean, normal errors).

Purpose : estimate the baseline models (Table 2), the persistence/half-life numbers, the
          model-free check of the leverage effect (Welch t-test) and Figure 2.
Inputs  : data/clean/sp500_clean.csv
Outputs : output/garch11_estimates.csv, output/gjr_garch_estimates.csv   (Table 2)
          output/conditional_volatility.png                              (Figure 2)
Console : persistence, long-run volatility, half-life, Welch test, AIC/BIC.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from arch import arch_model
from scipy import stats

from utils import OUT_DIR, ensure_dirs, load_clean, param_table

ensure_dirs()
r = load_clean()["ReturnPct"]          # returns in percent, as `arch` works best on that scale
print("Observations:", len(r))

# ---- GARCH(1,1): symmetric response to shocks ----
garch = arch_model(r, mean="Constant", vol="GARCH", p=1, q=1, dist="normal").fit(disp="off")
print(garch.summary())

omega, alpha, beta = (garch.params[k] for k in ("omega", "alpha[1]", "beta[1]"))
persistence = alpha + beta
long_run_daily = np.sqrt(omega / (1 - persistence))            # long-run daily volatility (%)
half_life = np.log(0.5) / np.log(persistence)                  # days for a shock to decay by half
print("\nalpha + beta (persistence):", round(persistence, 4))
print("Long-run daily volatility (%):", round(long_run_daily, 4))
print("Long-run annualized volatility (%):", round(long_run_daily * np.sqrt(252), 2))
print("Half-life of a volatility shock (days):", round(half_life, 1))

# ---- Model-free check: is the next-day absolute return larger after a down day than after an up day? ----
next_abs = r.abs().shift(-1)
after_down = next_abs[r < 0].dropna()
after_up = next_abs[r > 0].dropna()
t_stat, p_val = stats.ttest_ind(after_down, after_up, equal_var=False)   # Welch t-test
print("\nMean |return| the day after a DOWN day (%):", round(after_down.mean(), 4), "n =", len(after_down))
print("Mean |return| the day after an UP day (%):  ", round(after_up.mean(), 4), "n =", len(after_up))
print("Welch t-stat:", round(t_stat, 3), " p-value:", round(p_val, 4))

# ---- GJR-GARCH(1,1): gamma > 0 means negative shocks raise volatility more than positive ones ----
gjr = arch_model(r, mean="Constant", vol="GARCH", p=1, o=1, q=1, dist="normal").fit(disp="off")
print(gjr.summary())
print("\nAIC  GARCH:", round(garch.aic, 1), " GJR:", round(gjr.aic, 1))
print("BIC  GARCH:", round(garch.bic, 1), " GJR:", round(gjr.bic, 1))

# ---- Save Table 2 and Figure 2 ----
param_table(garch).to_csv(OUT_DIR / "garch11_estimates.csv")
param_table(gjr).to_csv(OUT_DIR / "gjr_garch_estimates.csv")

fig, ax = plt.subplots(figsize=(10, 4.5))
ax.plot(garch.conditional_volatility.index, garch.conditional_volatility, linewidth=0.8, color="darkred")
ax.set_title("Estimated Conditional Volatility of the S&P 500 (GARCH(1,1)), Jan 2006 - Sep 2026")
ax.set_xlabel("Date"); ax.set_ylabel("Conditional volatility (daily, %)"); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_DIR / "conditional_volatility.png", dpi=300)
plt.close()
