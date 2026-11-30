"""Walk-forward prediction with hyperparameter tuning inside every training window.

Outer loop: for each test year, train on all earlier days (minus a 5-day purge gap so
no 5-day label overlaps the test year), predict that year.
Inner loop: choose hyperparameters with time-series cross-validation on the training
window only (TimeSeriesSplit, 5-day gap between folds, log-loss as the score).
"""
import itertools
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src import config
from src.stationarity import FEATURE_SETS

TARGET = "target_up_5d"


def make_model(name: str, params: dict):
    if name == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, **params))
    return XGBClassifier(subsample=0.8, colsample_bytree=0.8, random_state=config.SEED,
                         verbosity=0, n_jobs=4, **params)


def grid(name: str) -> list[dict]:
    g = config.LOGIT_GRID if name == "logistic" else config.XGB_GRID
    return [dict(zip(g, v)) for v in itertools.product(*g.values())]


def tune(name: str, X: pd.DataFrame, y: pd.Series) -> dict:
    cv = TimeSeriesSplit(n_splits=config.CV_SPLITS, gap=config.GAP)
    best, best_loss = None, np.inf
    for params in grid(name):
        losses = []
        for tr, va in cv.split(X):
            m = make_model(name, params).fit(X.iloc[tr], y.iloc[tr])
            losses.append(log_loss(y.iloc[va], m.predict_proba(X.iloc[va])[:, 1], labels=[0, 1]))
        if np.mean(losses) < best_loss:
            best, best_loss = params, np.mean(losses)
    return best


def load_data() -> pd.DataFrame:
    d = pd.read_csv(config.PROCESSED / "dataset.csv", parse_dates=["date"], index_col="date")
    cols = sorted({c for v in FEATURE_SETS.values() for c in v})
    return d.dropna(subset=cols + [TARGET, "next_ret"])


def run() -> None:
    data = load_data()
    preds, tuning = {}, []
    t0 = time.time()
    for model_name in ["logistic", "xgboost"]:
        for set_name, cols in FEATURE_SETS.items():
            p = pd.Series(np.nan, index=data.index)
            for year in config.TEST_YEARS:
                train = data[data.index < f"{year}-01-01"].iloc[:-config.GAP]
                test = data[data.index.year == year]
                params = tune(model_name, train[cols], train[TARGET])
                m = make_model(model_name, params).fit(train[cols], train[TARGET])
                p.loc[test.index] = m.predict_proba(test[cols])[:, 1]
                tuning.append({"model": model_name, "features": set_name, "test_year": year,
                               "train_days": len(train), **params})
            preds[f"{model_name} | {set_name}"] = p
            print(f"  {model_name:8s} | {set_name:18s} done ({time.time() - t0:.0f}s)")
    # Naive specification for comparison: no tuning (C fixed at 0.1) and non-stationary
    # level features (rate gap level, each bank's stance level), as in a first-pass model.
    naive_cols = ["ret_5d", "ret_20d", "ret_60d", "vol_20d", "rate_diff", "vix", "ecb_level", "fed_level",
                  "gap_level", "ecb_chg", "fed_chg", "rel_shift", "days_since_ecb", "days_since_fed"]
    p = pd.Series(np.nan, index=data.index)
    for year in config.TEST_YEARS:
        train = data[data.index < f"{year}-01-01"].iloc[:-config.GAP]
        test = data[data.index.year == year]
        m = make_model("logistic", {"C": 0.1}).fit(train[naive_cols], train[TARGET])
        p.loc[test.index] = m.predict_proba(test[naive_cols])[:, 1]
    preds["logistic | naive (untuned, level features)"] = p
    test_idx = data.index[data.index.year >= config.TEST_YEARS[0]]
    pd.DataFrame(preds).loc[test_idx].to_csv(config.RESULTS / "predictions.csv")
    pd.DataFrame(tuning).to_csv(config.RESULTS / "tuning.csv", index=False)
