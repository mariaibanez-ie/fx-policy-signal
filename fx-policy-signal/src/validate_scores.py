"""Do the stance scores measure policy stance? Compare RoBERTa and the dictionary baseline.

Test: correlation between a statement's score and the bank's actual policy-rate change
over the following 6 and 12 months (a hawkish statement should come before hikes).
"""
import pandas as pd

from src import config


def run() -> pd.DataFrame:
    rates = pd.read_csv(config.RAW / "policy_rates_daily.csv", parse_dates=["date"], index_col="date")
    rates = rates.rename(columns={"DFEDTARU": "fed", "ECBDFR": "ecb"}).ffill()
    end = pd.Timestamp(config.END)
    rows = []
    for method, f in [("FOMC-RoBERTa", "scores_roberta.csv"), ("Dictionary", "scores_dictionary.csv")]:
        s = pd.read_csv(config.PROCESSED / f, parse_dates=["date"])
        for months in (6, 12):
            fut = []
            for r in s.itertuples():
                later = r.date + pd.DateOffset(months=months)
                fut.append(rates[r.bank].asof(later) - rates[r.bank].asof(r.date) if later <= end else None)
            s[f"chg_{months}m"] = fut
            ok = s.dropna(subset=[f"chg_{months}m"])
            row = {"method": method, "horizon_months": months, "n": len(ok),
                   "corr_all": ok["score"].corr(ok[f"chg_{months}m"])}
            for bank in ("ecb", "fed"):
                b = ok[ok.bank == bank]
                row[f"corr_{bank}"] = b["score"].corr(b[f"chg_{months}m"])
            rows.append(row)
    out = pd.DataFrame(rows).round(3)
    out.to_csv(config.RESULTS / "score_validation.csv", index=False)
    return out
