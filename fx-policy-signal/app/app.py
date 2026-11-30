"""Dashboard (optional demo). Run from the repository root after run_all.py:
    streamlit run app/app.py
"""
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config, models                       # noqa: E402
from src.stationarity import FEATURE_SETS            # noqa: E402

st.set_page_config(page_title="Words That Move Markets?", layout="wide")


@st.cache_data
def load():
    d = pd.read_csv(config.PROCESSED / "dataset.csv", parse_dates=["date"], index_col="date")
    s = pd.read_csv(config.PROCESSED / "scores_roberta.csv", parse_dates=["date"])
    idx = pd.read_csv(config.STATEMENTS_FILE, parse_dates=["date"], keep_default_na=False)
    s = s.merge(idx[["bank", "date", "url", "text"]], on=["bank", "date"])
    res = {n: pd.read_csv(config.RESULTS / f"{n}.csv") for n in ["metrics", "returns", "dml", "tuning"]}
    return d, s, res


@st.cache_resource
def latest_signal(model_name: str, feature_set: str):
    d, _, res = load()
    cols = FEATURE_SETS[feature_set]
    t = res["tuning"]
    t = t[(t.model == model_name) & (t.features == feature_set)].iloc[-1]
    keys = config.XGB_GRID if model_name == "xgboost" else config.LOGIT_GRID
    params = {k: (int(t[k]) if k in ("max_depth", "n_estimators") else float(t[k])) for k in keys}
    train = d.dropna(subset=cols + [models.TARGET])
    m = models.make_model(model_name, params).fit(train[cols], train[models.TARGET])
    latest = d.dropna(subset=cols).iloc[[-1]]
    return float(m.predict_proba(latest[cols])[0, 1]), latest.iloc[0], latest.index[0].date()


d, scores, res = load()
st.sidebar.title("Words That Move Markets?")
model_name = st.sidebar.selectbox("Model", ["logistic", "xgboost"])
feature_set = st.sidebar.selectbox("Features", list(FEATURE_SETS), index=1)
st.sidebar.caption("Individual capstone project, AI for Finance, IE University. Decision support only, "
                   "not financial advice. Out-of-sample evidence is weak (see Backtest and DML tabs).")

p, row, asof = latest_signal(model_name, feature_set)
pos = float(np.clip((p - 0.5) / config.CONF_SCALE, -1, 1) * min(config.TARGET_VOL / row["vol_20d"], config.MAX_LEVERAGE))
st.title("EUR/USD policy signal")
st.caption(f"Frozen data as of {asof} · model: {model_name} · features: {feature_set}")
c = st.columns(4)
c[0].metric("Signal, next 5 days", "LONG EUR" if pos > 0.05 else "SHORT EUR" if pos < -0.05 else "NEUTRAL")
c[1].metric("P(EUR/USD up)", f"{p:.0%}")
c[2].metric("Suggested position", f"{pos:+.2f}x")
c[3].metric("Stance gap (ECB - Fed)", f"{row['gap_level']:+.2f}")

t1, t2, t3, t4 = st.tabs(["Stance history", "Statements", "Backtest", "Cause & effect (DML)"])
with t1:
    long = scores.assign(bank=scores.bank.str.upper())
    st.altair_chart(alt.Chart(long).mark_line(point=True).encode(
        x=alt.X("date:T", title=None), y=alt.Y("score:Q", title="stance (- dovish / + hawkish)"),
        color=alt.Color("bank:N", scale=alt.Scale(range=["#0000DB", "#47BFFF"]))).properties(height=320), width="stretch")
with t2:
    show = scores.sort_values("date", ascending=False)[["date", "bank", "score", "n_hawkish", "n_dovish", "url"]]
    st.dataframe(show, hide_index=True, width="stretch", column_config={"url": st.column_config.LinkColumn("source")})
    pick = st.selectbox("Read a statement", [f"{b.upper()} {dt.date()}" for b, dt in zip(show.bank, show.date)])
    b, dt = pick.split()
    txt = scores[(scores.bank == b.lower()) & (scores.date == pd.Timestamp(dt))]["text"].iloc[0]
    st.text_area("Text", txt, height=280)
with t3:
    st.dataframe(res["metrics"].round(3), hide_index=True, width="stretch")
    r = res["returns"].set_index("date")
    r.index = pd.to_datetime(r.index)
    chosen = st.multiselect("Strategies", list(r.columns), default=["logistic | stance only", "logistic | price only",
                                                                     "carry (long higher-rate currency)", "buy and hold EUR/USD"])
    cum = (100 * r[chosen].cumsum()).reset_index().melt("date", var_name="strategy", value_name="cumulative %")
    st.altair_chart(alt.Chart(cum).mark_line().encode(x="date:T", y="cumulative %:Q", color="strategy:N").properties(height=360), width="stretch")
with t4:
    st.dataframe(res["dml"].round(3), hide_index=True, width="stretch")
    st.caption("No estimate is significant at 5%. The 5-day effect has the expected sign; the placebo finds nothing.")
