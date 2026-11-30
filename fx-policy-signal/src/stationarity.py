"""Augmented Dickey-Fuller tests that decide which features enter the models.

Tests run on the pre-test window only (2019-2020), so the choice of features uses
no information from the test period. Features that look non-stationary there
(p > 0.10) and are not stationary by construction are replaced or dropped:
    rate_diff            -> rate_diff_chg_60d (60-day change)
    ecb_level, fed_level -> dropped; their difference gap_level is stationary and kept
"""
import warnings

import pandas as pd
from statsmodels.tsa.stattools import adfuller

from src import config

CANDIDATES = ["ret_5d", "ret_20d", "ret_60d", "vol_20d", "vix", "rate_diff", "rate_diff_chg_60d",
              "ecb_level", "fed_level", "gap_level", "ecb_chg", "fed_chg", "rel_shift",
              "days_since_ecb", "days_since_fed",
              "d_ecb_level", "d_fed_level", "d_gap_level", "d_ecb_chg", "d_fed_chg", "d_rel_shift"]

# final feature sets used by the models
PRICE = ["ret_5d", "ret_20d", "ret_60d", "vol_20d", "rate_diff_chg_60d", "vix"]
STANCE = ["gap_level", "ecb_chg", "fed_chg", "rel_shift", "days_since_ecb", "days_since_fed"]
STANCE_DICT = ["d_gap_level", "d_ecb_chg", "d_fed_chg", "d_rel_shift", "days_since_ecb", "days_since_fed"]
FEATURE_SETS = {
    "price only": PRICE,
    "stance only": STANCE,
    "price + stance": PRICE + STANCE,
    "dictionary only": STANCE_DICT,
    "price + dictionary": PRICE + STANCE_DICT,
}


def run() -> pd.DataFrame:
    d = pd.read_csv(config.PROCESSED / "dataset.csv", parse_dates=["date"], index_col="date")
    pre = d[d.index < f"{config.TEST_YEARS[0]}-01-01"]
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for c in CANDIDATES:
            p = adfuller(pre[c].dropna(), autolag="AIC")[1]
            used = any(c in cols for cols in FEATURE_SETS.values())
            rows.append({"feature": c, "adf_p_value_2019_2020": round(p, 3),
                         "stationary_at_10pct": p <= 0.10, "used_in_models": used})
    out = pd.DataFrame(rows)
    out.to_csv(config.RESULTS / "stationarity.csv", index=False)
    return out
