"""Model interpretation in financial terms.

- XGBoost (price + stance): SHAP values from xgboost's built-in TreeSHAP (pred_contribs),
  computed out of sample for every test year with that year's tuned model.
- Logistic regression (price + stance): standardised coefficients averaged across years.
"""
import numpy as np
import pandas as pd
import xgboost as xgb

from src import config, models
from src.stationarity import FEATURE_SETS


def run() -> None:
    data = models.load_data()
    tuning = pd.read_csv(config.RESULTS / "tuning.csv")
    cols = FEATURE_SETS["price + stance"]
    shap_rows, coef_rows = [], []
    for year in config.TEST_YEARS:
        train = data[data.index < f"{year}-01-01"].iloc[:-config.GAP]
        test = data[data.index.year == year]
        for name in ("xgboost", "logistic"):
            t = tuning[(tuning.model == name) & (tuning.features == "price + stance") & (tuning.test_year == year)].iloc[0]
            keys = config.XGB_GRID if name == "xgboost" else config.LOGIT_GRID
            params = {k: (int(t[k]) if k in ("max_depth", "n_estimators") else float(t[k])) for k in keys}
            m = models.make_model(name, params).fit(train[cols], train[models.TARGET])
            if name == "xgboost":
                contrib = m.get_booster().predict(xgb.DMatrix(test[cols]), pred_contribs=True)[:, :-1]
                shap_rows.append(pd.DataFrame(contrib, columns=cols, index=test.index))
            else:
                coef_rows.append(pd.Series(m[-1].coef_[0], index=cols, name=year))
    shap = pd.concat(shap_rows)
    out = pd.DataFrame({"mean_abs_shap": shap.abs().mean(),
                        "share_of_total": shap.abs().mean() / shap.abs().mean().sum()}).sort_values("mean_abs_shap", ascending=False)
    out.index.name = "feature"
    out.round(4).to_csv(config.RESULTS / "shap_xgboost.csv")
    shap.to_csv(config.RESULTS / "shap_values_xgboost.csv")
    coefs = pd.DataFrame(coef_rows)
    pd.DataFrame({"mean_coef": coefs.mean(), "min_coef": coefs.min(), "max_coef": coefs.max(),
                  "same_sign_all_years": (np.sign(coefs) == np.sign(coefs.mean())).all()}).round(4) \
        .rename_axis("feature").to_csv(config.RESULTS / "logistic_coefficients.csv")
