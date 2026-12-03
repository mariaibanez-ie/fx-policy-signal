"""Statistical inference for the backtest: are the Sharpe ratios and their differences significant?

Daily strategy returns are autocorrelated (positions are held for several days), so:
- t-statistics use Newey-West (HAC) standard errors with 10 lags;
- 95% confidence intervals for Sharpe ratios, and for differences in Sharpe ratio between
  strategies, come from a stationary block bootstrap (Politis & Romano, 1994) with a mean
  block length of 20 trading days and 2,000 resamples, drawing the same blocks for every
  strategy so that differences are paired.
Output: results/inference.csv, results/sharpe_differences.csv
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

from src import config

N_BOOT, BLOCK, LAGS = 2000, 20, 10
PAIRS = [("logistic | stance only", "logistic | price only"),
         ("xgboost | price + stance", "xgboost | price only"),
         ("logistic | stance only", "carry (long higher-rate currency)"),
         ("logistic | naive (untuned, level features)", "carry (long higher-rate currency)")]


def sharpe(x: np.ndarray) -> np.ndarray:
    return x.mean(axis=0) / x.std(axis=0, ddof=1) * np.sqrt(252)


def stationary_bootstrap_index(n: int, rng: np.random.Generator) -> np.ndarray:
    idx = np.empty(n, dtype=int)
    idx[0] = rng.integers(n)
    for t in range(1, n):
        idx[t] = rng.integers(n) if rng.random() < 1 / BLOCK else (idx[t - 1] + 1) % n
    return idx


def run() -> None:
    r = pd.read_csv(config.RESULTS / "returns.csv", parse_dates=["date"], index_col="date")
    X = r.values
    rng = np.random.default_rng(config.SEED)
    boots = np.empty((N_BOOT, X.shape[1]))
    for b in range(N_BOOT):
        boots[b] = sharpe(X[stationary_bootstrap_index(len(X), rng)])
    rows = []
    for j, name in enumerate(r.columns):
        y = r[name].values
        nw = sm.OLS(y, np.ones_like(y)).fit(cov_type="HAC", cov_kwds={"maxlags": LAGS})
        lo, hi = np.percentile(boots[:, j], [2.5, 97.5])
        rows.append({"strategy": name, "sharpe": sharpe(X[:, [j]])[0], "sharpe_ci_low": lo, "sharpe_ci_high": hi,
                     "t_stat_iid": y.mean() / y.std(ddof=1) * np.sqrt(len(y)), "t_stat_newey_west": nw.tvalues[0],
                     "p_value_newey_west": nw.pvalues[0]})
    pd.DataFrame(rows).round(3).to_csv(config.RESULTS / "inference.csv", index=False)
    col = {c: i for i, c in enumerate(r.columns)}
    diff_rows = []
    for a, b in PAIRS:
        d = boots[:, col[a]] - boots[:, col[b]]
        obs = sharpe(X[:, [col[a]]])[0] - sharpe(X[:, [col[b]]])[0]
        diff_rows.append({"strategy": a, "minus": b, "sharpe_difference": obs,
                          "ci_low": np.percentile(d, 2.5), "ci_high": np.percentile(d, 97.5),
                          "share_of_resamples_above_zero": (d > 0).mean()})
    pd.DataFrame(diff_rows).round(3).to_csv(config.RESULTS / "sharpe_differences.csv", index=False)
