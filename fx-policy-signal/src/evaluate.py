"""Turn predictions into positions and evaluate them financially.

Position = confidence x volatility scaling:
    clip((P(up) - 0.5) / 0.10, -1, 1) x min(7% / vol_20d, 2)
Daily return = position x (next-day EUR/USD log return + carry) - cost x |change in position|.
Outputs (results/): metrics.csv, returns.csv, positions.csv, cost_sensitivity.csv,
regimes.csv, yearly.csv, diagnostics.csv
"""
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

from src import config

BENCHMARKS = ["buy and hold EUR/USD", "carry (long higher-rate currency)"]


def positions(preds: pd.DataFrame, d: pd.DataFrame) -> pd.DataFrame:
    size = (config.TARGET_VOL / d["vol_20d"]).clip(upper=config.MAX_LEVERAGE).reindex(preds.index)
    pos = {c: ((preds[c] - 0.5) / config.CONF_SCALE).clip(-1, 1) * size for c in preds}
    pos[BENCHMARKS[0]] = pd.Series(1.0, index=preds.index)
    pos[BENCHMARKS[1]] = np.sign(d["rate_diff"].reindex(preds.index)).replace(0, 1)
    return pd.DataFrame(pos)


def strategy_returns(pos: pd.DataFrame, d: pd.DataFrame, cost_bp: float) -> pd.DataFrame:
    trades = pos.diff().abs().fillna(pos.abs())
    return pos.mul(d["next_ret"].reindex(pos.index), axis=0) - cost_bp / 1e4 * trades


def sharpe(r: pd.Series) -> float:
    return r.mean() / r.std() * np.sqrt(252)


def metrics(r: pd.Series, pos: pd.Series) -> dict:
    eq = r.cumsum()
    return {"ann_return_pct": 100 * r.mean() * 252, "ann_vol_pct": 100 * r.std() * np.sqrt(252),
            "sharpe": sharpe(r), "max_drawdown_pct": 100 * (eq - eq.cummax()).min(),
            "turnover_per_year": pos.diff().abs().sum() / (len(pos) / 252),
            "t_stat": r.mean() / r.std() * np.sqrt(len(r))}


def run() -> None:
    d = pd.read_csv(config.PROCESSED / "dataset.csv", parse_dates=["date"], index_col="date")
    preds = pd.read_csv(config.RESULTS / "predictions.csv", parse_dates=["date"], index_col="date")
    pos = positions(preds, d)
    rets = strategy_returns(pos, d, config.COST_BP)
    y = d["target_up_5d"].reindex(preds.index)

    rows = []
    for c in pos:
        row = {"strategy": c, **metrics(rets[c], pos[c])}
        if c in preds:
            hits = (preds[c] > 0.5) == (y == 1)
            n_eff = len(hits) // config.HORIZON                      # overlapping 5-day labels
            row.update({"hit_rate_pct": 100 * hits.mean(), "auc": roc_auc_score(y, preds[c]),
                        "hit_rate_p_value": binomtest(int(round(hits.mean() * n_eff)), n_eff, 0.5).pvalue})
        rows.append(row)
    pd.DataFrame(rows).round(4).to_csv(config.RESULTS / "metrics.csv", index=False)
    rets.to_csv(config.RESULTS / "returns.csv")
    pos.to_csv(config.RESULTS / "positions.csv")

    # robustness 1: transaction costs
    cs = pd.DataFrame({f"{bp} bp": {c: sharpe(r) for c, r in strategy_returns(pos, d, bp).items()}
                       for bp in config.COST_GRID_BP})
    cs.index.name = "strategy"
    cs.round(3).to_csv(config.RESULTS / "cost_sensitivity.csv")

    # robustness 2: market regimes (VIX known at t, split at its test-period median)
    vix = d["vix"].reindex(rets.index)
    calm = vix <= vix.median()
    reg = pd.DataFrame({"calm (VIX <= median)": rets[calm].apply(sharpe),
                        "stressed (VIX > median)": rets[~calm].apply(sharpe)})
    reg.index.name = "strategy"
    reg.round(3).to_csv(config.RESULTS / "regimes.csv")
    pd.Series({"vix_median_test": vix.median()}).to_csv(config.RESULTS / "regime_threshold.csv")

    # robustness 3: time periods
    yearly = (100 * rets.groupby(rets.index.year).sum()).round(2)
    yearly.index.name = "year"
    yearly.to_csv(config.RESULTS / "yearly.csv")

    # diagnostics: is the strategy a disguised benchmark? does it bet on regimes?
    diag = pd.DataFrame({"corr_with_buy_and_hold": rets.corr()[BENCHMARKS[0]],
                         "corr_with_carry": rets.corr()[BENCHMARKS[1]],
                         "share_days_long": (pos > 0).mean()})
    diag.index.name = "strategy"
    diag.round(3).to_csv(config.RESULTS / "diagnostics.csv")
    long_by_year = (pos > 0).groupby(pos.index.year).mean().round(3)
    long_by_year.index.name = "year"
    long_by_year.to_csv(config.RESULTS / "long_share_by_year.csv")
