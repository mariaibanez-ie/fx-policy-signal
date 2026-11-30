"""Double/Debiased ML: does a hawkish shift in tone move EUR/USD around the meeting?

Partially linear model  Y = theta * D + g(X) + e,  D = m(X) + v
  Y: EUR/USD % change from the close before the meeting to 1 or 5 trading days after
  D: change in stance score vs the bank's previous meeting, signed so + = good for EUR
  X: rate decision, previous stance levels, recent returns, volatility, VIX, rate gap,
     Fed/ECB dummy, year
Learners: Lasso and random forest; 5-fold cross-fitting repeated 20 times.
Robustness: placebo (move BEFORE the meeting), each bank separately, dictionary scores.
"""
import doubleml as dml
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LassoCV

from src import config

X = ["rate_move", "own_prev_level", "other_level", "ret_5d_before", "ret_20d_before",
     "vol_20d_before", "vix_before", "rate_diff_before", "is_fed", "year"]
LEARNERS = {
    "Lasso": lambda: LassoCV(cv=5, max_iter=20000),
    "Random forest": lambda: RandomForestRegressor(n_estimators=200, max_depth=3, min_samples_leaf=5,
                                                   random_state=config.SEED),
}


def dml_fit(e, y, d, learner, controls=X, n_rep=20) -> dict:
    np.random.seed(config.SEED)
    data = dml.DoubleMLData(e, y_col=y, d_cols=d, x_cols=controls)
    m = dml.DoubleMLPLR(data, ml_l=learner(), ml_m=learner(), n_folds=5, n_rep=n_rep)
    m.fit()
    s = m.summary.iloc[0]
    return {"effect": s["coef"], "std_error": s["std err"], "p_value": s["P>|t|"],
            "ci_low": s["2.5 %"], "ci_high": s["97.5 %"]}


def ols(e, y, d, controls) -> dict:
    m = sm.OLS(e[y], sm.add_constant(e[[d] + controls])).fit(cov_type="HC1")
    lo, hi = m.conf_int().loc[d]
    return {"effect": m.params[d], "std_error": m.bse[d], "p_value": m.pvalues[d], "ci_low": lo, "ci_high": hi}


def run() -> None:
    e = pd.read_csv(config.PROCESSED / "events.csv", parse_dates=["date"])
    sd = e["stance_shift"].std()
    rows = []
    for y in ["ret_1d_after", "ret_5d_after"]:
        rows.append({"method": "OLS, no controls", "outcome": y, **ols(e, y, "stance_shift", [])})
        rows.append({"method": "OLS, with controls", "outcome": y, **ols(e, y, "stance_shift", X)})
        for name, learner in LEARNERS.items():
            rows.append({"method": f"DML, {name}", "outcome": y, **dml_fit(e, y, "stance_shift", learner)})
    # robustness
    rows.append({"method": "Placebo: DML, Lasso", "outcome": "ret_5d_before",
                 **dml_fit(e, "ret_5d_before", "stance_shift", LEARNERS["Lasso"],
                           [c for c in X if c not in ("ret_5d_before", "ret_20d_before")])})
    for bank in ("ecb", "fed"):
        b = e[e.bank == bank]
        rows.append({"method": f"DML, Lasso, {bank.upper()} only", "outcome": "ret_5d_after",
                     **dml_fit(b, "ret_5d_after", "stance_shift", LEARNERS["Lasso"], [c for c in X if c != "is_fed"])})
    sd_dict = e["stance_shift_dict"].std()
    r = dml_fit(e, "ret_5d_after", "stance_shift_dict", LEARNERS["Lasso"])
    rows.append({"method": "DML, Lasso, dictionary scores", "outcome": "ret_5d_after", **r, "sd_override": sd_dict})
    out = pd.DataFrame(rows)
    scale = out.pop("sd_override").fillna(sd) if "sd_override" in out else sd
    out["effect_typical_shift_pct"] = out["effect"] * scale
    out["ci_low_typical_pct"] = out["ci_low"] * scale
    out["ci_high_typical_pct"] = out["ci_high"] * scale
    out.round(4).to_csv(config.RESULTS / "dml.csv", index=False)
    pd.Series({"n_meetings": len(e), "sd_stance_shift": sd, "sd_stance_shift_dict": sd_dict}).to_csv(
        config.RESULTS / "dml_sample.csv")
