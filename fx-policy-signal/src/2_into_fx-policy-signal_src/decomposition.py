"""Which change removes the naive model's edge: stationary features or tuned regularisation?

2 x 2 comparison for the logistic model with price + stance information:
    features: non-stationary levels (naive set) vs stationary versions (final set)
    regularisation: fixed C = 0.1 (untuned) vs C chosen by time-series CV (tuned)
Same walk-forward design, trading rule and 1 bp costs as the main results.
Output: results/decomposition.csv
"""
import numpy as np
import pandas as pd

from src import config, evaluate, models
from src.stationarity import FEATURE_SETS

LEVEL_FEATURES = ["ret_5d", "ret_20d", "ret_60d", "vol_20d", "rate_diff", "vix", "ecb_level", "fed_level",
                  "gap_level", "ecb_chg", "fed_chg", "rel_shift", "days_since_ecb", "days_since_fed"]
STATIONARY_FEATURES = FEATURE_SETS["price + stance"]


def _walk_forward(data: pd.DataFrame, cols: list, tuned: bool) -> pd.Series:
    p = pd.Series(np.nan, index=data.index)
    for year in config.TEST_YEARS:
        train = data[data.index < f"{year}-01-01"].iloc[:-config.GAP]
        test = data[data.index.year == year]
        params = models.tune("logistic", train[cols], train[models.TARGET]) if tuned else {"C": 0.1}
        m = models.make_model("logistic", params).fit(train[cols], train[models.TARGET])
        p.loc[test.index] = m.predict_proba(test[cols])[:, 1]
    return p[p.index.year >= config.TEST_YEARS[0]]


def run() -> pd.DataFrame:
    data = models.load_data()
    d = pd.read_csv(config.PROCESSED / "dataset.csv", parse_dates=["date"], index_col="date")
    rows = []
    for feat_name, cols in [("non-stationary levels", LEVEL_FEATURES), ("stationary", STATIONARY_FEATURES)]:
        for tuned in (False, True):
            p = _walk_forward(data, cols, tuned)
            pos = evaluate.positions(pd.DataFrame({"s": p}), d)["s"]
            r = evaluate.strategy_returns(pos.to_frame(), d, config.COST_BP)["s"]
            rows.append({"features": feat_name, "regularisation": "tuned (time-series CV)" if tuned else "fixed C = 0.1",
                         "sharpe": evaluate.sharpe(r), "t_stat": r.mean() / r.std() * np.sqrt(len(r))})
    out = pd.DataFrame(rows).round(3)
    out.to_csv(config.RESULTS / "decomposition.csv", index=False)
    return out
