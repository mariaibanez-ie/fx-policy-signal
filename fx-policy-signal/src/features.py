"""Build the daily modelling dataset and the meeting-level events dataset.

No look-ahead rule: a feature on day t only uses information published BEFORE day t.
Statements count from the day after their release; policy rates and VIX use the
previous day's value. Targets look forward and are never used as features.
"""
import numpy as np
import pandas as pd

from src import config

SOURCES = {"": "scores_roberta.csv", "d_": "scores_dictionary.csv"}   # column prefix -> score file


def load_raw():
    px = pd.read_csv(config.RAW / "eurusd_daily.csv", parse_dates=["date"], index_col="date")["close"]
    px = px[px.index <= config.END]
    vix = pd.read_csv(config.RAW / "vix_daily.csv", parse_dates=["date"], index_col="date")["vix"]
    rates = pd.read_csv(config.RAW / "policy_rates_daily.csv", parse_dates=["date"], index_col="date")
    rates = rates.rename(columns={"DFEDTARU": "fed_rate", "ECBDFR": "ecb_rate"})
    rates = rates.reindex(pd.date_range(rates.index.min(), px.index.max())).ffill()
    return px, vix, rates


def load_scores(file: str) -> pd.DataFrame:
    s = pd.read_csv(config.PROCESSED / file, parse_dates=["date"]).sort_values("date")
    return s


def stance_by_day(scores: pd.DataFrame, days: pd.DatetimeIndex, p: str) -> pd.DataFrame:
    out = pd.DataFrame(index=days)
    for bank in ("ecb", "fed"):
        s = scores[scores["bank"] == bank].set_index("date")["score"]
        known = pd.DataFrame({"level": s.values, "chg": s.diff().values, "meeting": s.index},
                             index=s.index + pd.Timedelta(days=1))          # usable from the next day
        m = pd.merge_asof(pd.DataFrame(index=days), known, left_index=True, right_index=True)
        out[f"{p}{bank}_level"] = m["level"]
        out[f"{p}{bank}_chg"] = m["chg"].fillna(0.0)                      # first meeting: no change yet
        if p == "":
            out[f"days_since_{bank}"] = (days - m["meeting"]).dt.days
    out[f"{p}gap_level"] = out[f"{p}ecb_level"] - out[f"{p}fed_level"]
    out[f"{p}rel_shift"] = out[f"{p}ecb_chg"] - out[f"{p}fed_chg"]
    return out


def build_daily(px, vix, rates) -> pd.DataFrame:
    logp = np.log(px)
    d = pd.DataFrame(index=px.index)
    d["close"] = px
    d["ret_5d"], d["ret_20d"], d["ret_60d"] = logp.diff(5), logp.diff(20), logp.diff(60)
    d["vol_20d"] = logp.diff().rolling(20).std() * np.sqrt(252)
    r = rates.reindex(d.index, method="ffill").shift(1)
    d["fed_rate"], d["ecb_rate"] = r["fed_rate"], r["ecb_rate"]
    d["rate_diff"] = d["ecb_rate"] - d["fed_rate"]
    d["rate_diff_chg_60d"] = d["rate_diff"].diff(60)              # stationary version (see stationarity.py)
    d["vix"] = vix.reindex(d.index).ffill().shift(1)
    for p, f in SOURCES.items():
        d = d.join(stance_by_day(load_scores(f), d.index, p))
    d["fwd_ret_5d"] = logp.shift(-config.HORIZON) - logp
    d["target_up_5d"] = (d["fwd_ret_5d"] > 0).astype(float).where(d["fwd_ret_5d"].notna())
    d["next_ret"] = (logp.shift(-1) - logp) + d["rate_diff"] / 100 / 252   # long EUR/USD incl. carry
    return d[d["ecb_level"].notna() & d["fed_level"].notna()]


def build_events(px, vix, rates) -> pd.DataFrame:
    """One row per meeting: tone shift (treatment), controls, EUR/USD move (outcome, %)."""
    logp, days = np.log(px), px.index
    rob, dic = load_scores(SOURCES[""]), load_scores(SOURCES["d_"])
    rows = []
    for bank in ("ecb", "fed"):
        s = rob[rob.bank == bank].reset_index(drop=True)
        sd = dic[dic.bank == bank].set_index("date")["score"]
        other = rob[rob.bank != bank]
        sign = 1 if bank == "ecb" else -1            # positive = good for the euro
        for i in range(1, len(s)):
            D = s.loc[i, "date"]
            pos = days.searchsorted(D)
            if pos < 61 or pos + 5 >= len(days):
                continue
            before = days[pos - 1]
            own = rates[f"{bank}_rate"]
            prev_other = other[other["date"] < D]
            rows.append({
                "bank": bank, "date": D, "is_fed": int(bank == "fed"), "year": D.year,
                "stance_shift": sign * (s.loc[i, "score"] - s.loc[i - 1, "score"]),
                "stance_shift_dict": sign * (sd.loc[D] - sd.loc[s.loc[i - 1, "date"]]),
                "rate_move": sign * (own.asof(D + pd.Timedelta(days=10)) - own.asof(before)),
                "own_prev_level": sign * s.loc[i - 1, "score"],
                "other_level": -sign * prev_other["score"].iloc[-1] if len(prev_other) else 0.0,
                "ret_5d_before": 100 * (logp.loc[before] - logp.iloc[pos - 6]),
                "ret_20d_before": 100 * (logp.loc[before] - logp.iloc[pos - 21]),
                "vol_20d_before": logp.diff().iloc[pos - 20:pos].std() * np.sqrt(252),
                "vix_before": vix.asof(before),
                "rate_diff_before": rates["ecb_rate"].asof(before) - rates["fed_rate"].asof(before),
                "ret_1d_after": 100 * (logp.iloc[pos + 1] - logp.loc[before]),
                "ret_5d_after": 100 * (logp.iloc[pos + 5] - logp.loc[before]),
            })
    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)


def run() -> None:
    px, vix, rates = load_raw()
    daily, events = build_daily(px, vix, rates), build_events(px, vix, rates)
    daily.to_csv(config.PROCESSED / "dataset.csv")
    events.to_csv(config.PROCESSED / "events.csv", index=False)
    print(f"  dataset: {len(daily)} days, events: {len(events)} meetings")
