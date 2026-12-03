"""All manuscript figures (figures/fig*.png) and the key-numbers file (results/numbers.json)."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config

OCEAN, MARINE, ELECTRIC, SEA = "#000066", "#0032A0", "#0000DB", "#47BFFF"
DARK, MID, LIGHT = "#434445", "#888A8C", "#BFC1C3"
plt.rcParams.update({
    "font.family": ["Montserrat", "Arial", "DejaVu Sans"], "font.size": 11,
    "axes.titlesize": 13, "axes.titleweight": "semibold", "axes.titlelocation": "left", "axes.titlecolor": OCEAN,
    "axes.labelcolor": DARK, "xtick.color": DARK, "ytick.color": DARK, "axes.edgecolor": LIGHT,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": "#EDEDED", "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
})
R = config.RESULTS

# readable names for figures
STRAT = {"logistic | naive (untuned, level features)": "Naive logistic (untuned, level features)",
         "logistic | stance only": "Logistic, stance only", "logistic | price only": "Logistic, price only",
         "logistic | price + stance": "Logistic, price + stance", "logistic | dictionary only": "Logistic, dictionary only",
         "xgboost | price only": "XGBoost, price only", "xgboost | price + stance": "XGBoost, price + stance",
         "xgboost | dictionary only": "XGBoost, dictionary only", "xgboost | stance only": "XGBoost, stance only",
         "carry (long higher-rate currency)": "Carry benchmark", "buy and hold EUR/USD": "Buy and hold EUR/USD"}
FEAT = {"days_since_ecb": "Days since ECB meeting", "days_since_fed": "Days since Fed meeting", "vix": "VIX",
        "ret_5d": "EUR/USD return, 5 days", "ret_20d": "EUR/USD return, 20 days", "ret_60d": "EUR/USD return, 60 days",
        "vol_20d": "Volatility, 20 days", "rate_diff_chg_60d": "Rate-gap change, 60 days", "gap_level": "Stance gap (ECB - Fed)",
        "ecb_chg": "ECB tone change", "fed_chg": "Fed tone change", "rel_shift": "Relative tone shift"}


def _save(fig, name):
    fig.savefig(config.FIGURES / name, facecolor="white")
    plt.close(fig)


def fig1_stance_vs_rates():
    d = pd.read_csv(config.PROCESSED / "dataset.csv", parse_dates=["date"], index_col="date")
    s = pd.read_csv(config.PROCESSED / "scores_roberta.csv", parse_dates=["date"])
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for ax, bank, col, rate in zip(axes, ["ecb", "fed"], [ELECTRIC, SEA], ["ecb_rate", "fed_rate"]):
        b = s[s.bank == bank]
        ax.bar(b["date"], b["score"], width=20, color=col)
        ax.axhline(0, color=MID, lw=0.8); ax.set_ylim(-0.8, 0.8); ax.set_ylabel("stance score")
        ax2 = ax.twinx(); ax2.plot(d.index, d[rate], color=OCEAN, lw=1.6); ax2.grid(False)
        ax2.spines["right"].set_visible(True); ax2.set_ylabel("policy rate %")
        ax.set_title(f"{bank.upper() if bank == 'ecb' else 'Fed'}: stance score at each meeting (bars) vs policy rate (line)")
    fig.tight_layout()
    _save(fig, "fig1_stance_vs_rates.png")


def fig2_score_validation():
    v = pd.read_csv(R / "score_validation.csv")
    v = v[v.horizon_months == 6].set_index("method")
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    groups, x, w = ["corr_all", "corr_ecb", "corr_fed"], np.arange(3), 0.36
    for i, (m, c) in enumerate([("FOMC-RoBERTa", OCEAN), ("Dictionary", SEA)]):
        vals = v.loc[m, groups].values
        bars = ax.bar(x + (i - 0.5) * w, vals, w, color=c, label=m)
        for b, val in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, val + (0.02 if val >= 0 else -0.07), f"{val:.2f}", ha="center", fontsize=9, color=DARK)
    ax.axhline(0, color=MID, lw=0.8)
    ax.set_xticks(x, ["Both banks", "ECB", "Fed"]); ax.set_ylabel("correlation")
    ax.set_title("Score vs policy-rate change over the next 6 months")
    ax.legend(fontsize=9)
    _save(fig, "fig2_score_validation.png")


def fig3_cumulative():
    r = pd.read_csv(R / "returns.csv", parse_dates=["date"], index_col="date")
    style = {"logistic | naive (untuned, level features)": ("#9FA8DA", ":", 2.0),
             "logistic | stance only": (OCEAN, "-", 2.2), "xgboost | price only": (ELECTRIC, "-", 1.6),
             "logistic | price only": (MID, "-", 1.4),
             "carry (long higher-rate currency)": (SEA, "--", 1.6), "buy and hold EUR/USD": (DARK, "--", 1.4)}
    fig, ax = plt.subplots(figsize=(10, 4.6))
    for k, (c, ls, lw) in style.items():
        ax.plot(r.index, 100 * r[k].cumsum(), color=c, ls=ls, lw=lw, label=STRAT[k])
    ax.axhline(0, color=MID, lw=0.8); ax.set_ylabel("cumulative return, % (log)")
    ax.legend(fontsize=9, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.08))
    ax.set_title("Walk-forward 2021-2026 (1 bp costs, incl. carry): the naive model's edge disappears once tuned")
    _save(fig, "fig3_cumulative_returns.png")


def fig4_ablation():
    m = pd.read_csv(R / "metrics.csv").set_index("strategy")
    sets = ["price only", "stance only", "price + stance", "dictionary only", "price + dictionary"]
    cols = [MID, OCEAN, ELECTRIC, SEA, "#9FD9FF"]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x, w = np.arange(2), 0.16
    for i, (s, c) in enumerate(zip(sets, cols)):
        vals = [m.loc[f"{mod} | {s}", "sharpe"] for mod in ("logistic", "xgboost")]
        bars = ax.bar(x + (i - 2) * w, vals, w, color=c, label=s)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + (0.02 if v >= 0 else -0.08), f"{v:+.2f}", ha="center", fontsize=8, color=DARK)
    for name, c in [("carry (long higher-rate currency)", ELECTRIC), ("buy and hold EUR/USD", DARK)]:
        ax.axhline(m.loc[name, "sharpe"], color=c, ls="--", lw=1.1)
        ax.text(1.45, m.loc[name, "sharpe"] + 0.03, name.split(" (")[0], color=c, fontsize=9, ha="right")
    ax.axhline(0, color=MID, lw=0.8); ax.set_xticks(x, ["Logistic regression", "XGBoost"]); ax.set_ylabel("Sharpe ratio")
    ax.set_ylim(top=max(0.6, ax.get_ylim()[1] + 0.1))
    ax.legend(fontsize=8.5, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    ax.set_title("Ablation: Sharpe ratio by feature set (tuned models, 1 bp costs)")
    _save(fig, "fig4_ablation.png")


def fig5_robustness():
    cs = pd.read_csv(R / "cost_sensitivity.csv").set_index("strategy")
    rg = pd.read_csv(R / "regimes.csv").set_index("strategy")
    keep = {"logistic | naive (untuned, level features)": "#9FA8DA", "logistic | stance only": OCEAN,
            "xgboost | price only": ELECTRIC, "xgboost | dictionary only": SEA, "carry (long higher-rate currency)": DARK}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    xs = [int(c.split()[0]) for c in cs.columns]
    for k, c in keep.items():
        a1.plot(xs, cs.loc[k].values, "o-", color=c, label=STRAT[k].replace(" (untuned, level features)", " (untuned)"), lw=1.6)
    a1.axhline(0, color=MID, lw=0.8); a1.set_xlabel("cost per unit traded, bp"); a1.set_ylabel("Sharpe ratio")
    a1.set_title("Transaction-cost sensitivity"); a1.legend(fontsize=8)
    x, w = np.arange(len(keep)), 0.38
    a2.bar(x - w / 2, rg.loc[list(keep), rg.columns[0]], w, color=SEA, label=rg.columns[0])
    a2.bar(x + w / 2, rg.loc[list(keep), rg.columns[1]], w, color=OCEAN, label=rg.columns[1])
    a2.axhline(0, color=MID, lw=0.8)
    a2.set_xticks(x, [STRAT[k].replace(" (untuned, level features)", "\n(untuned)").replace(", ", "\n").replace(" benchmark", "") for k in keep], fontsize=8)
    a2.set_title("Sharpe ratio by VIX regime"); a2.legend(fontsize=8)
    fig.tight_layout()
    _save(fig, "fig5_robustness.png")


def fig6_shap():
    s = pd.read_csv(R / "shap_xgboost.csv").set_index("feature").sort_values("mean_abs_shap")
    text = {"gap_level", "ecb_chg", "fed_chg", "rel_shift"}
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    ax.barh([FEAT[f] for f in s.index], s["mean_abs_shap"], color=[OCEAN if f in text else (SEA if f.startswith("days") else LIGHT) for f in s.index])
    ax.set_xlabel("mean |SHAP value| (log-odds), out of sample")
    ax.set_title("What drives XGBoost (price + stance)")
    ax.text(0.98, 0.04, "navy = tone features, light blue = meeting calendar, grey = price/macro",
            transform=ax.transAxes, ha="right", fontsize=8.5, color=DARK)
    _save(fig, "fig6_shap.png")


def fig7_dml():
    d = pd.read_csv(R / "dml.csv")
    lab = {"ret_1d_after": "meeting window", "ret_5d_after": "5 days after", "ret_5d_before": "5 days BEFORE"}
    d = d[~d.method.str.startswith("OLS")].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for i, r in d.iloc[::-1].reset_index(drop=True).iterrows():
        c = MID if ("Placebo" in r.method or "dictionary" in r.method) else OCEAN
        ax.plot([r.ci_low_typical_pct, r.ci_high_typical_pct], [i, i], color=c, lw=2)
        ax.plot(r.effect_typical_shift_pct, i, "o", color=c, ms=7)
        ax.text(r.ci_high_typical_pct + 0.02, i, f"{r.effect_typical_shift_pct:+.2f}% (p={r.p_value:.2f})", va="center", fontsize=8.5, color=DARK)
    ax.set_yticks(range(len(d)), [f"{m} | {lab[o]}" for m, o in zip(d.method[::-1], d.outcome[::-1])], fontsize=8.5)
    ax.axvline(0, color=SEA, ls="--", lw=1.4); ax.grid(axis="y", visible=False)
    ax.set_xlabel("EUR/USD move for a typical tone shift favouring the euro, % (95% CI)")
    ax.set_title("DML estimates: no significant effect of tone")
    ax.set_xlim(right=max(d.ci_high_typical_pct) + 0.45)
    _save(fig, "fig7_dml.png")


def numbers():
    m = pd.read_csv(R / "metrics.csv").set_index("strategy")
    dml_ = pd.read_csv(R / "dml.csv")
    pick = lambda meth, out: dml_[(dml_.method == meth) & (dml_.outcome == out)].iloc[0].to_dict()
    s = pd.read_csv(config.PROCESSED / "scores_roberta.csv")
    d = pd.read_csv(config.PROCESSED / "dataset.csv", parse_dates=["date"])
    out = {
        "sample": {"statements_fed": int((s.bank == "fed").sum()), "statements_ecb": int((s.bank == "ecb").sum()),
                   "sentences": int(s.n_sentences.sum()), "days": len(d),
                   "first_day": str(d.date.min().date()), "last_day": str(d.date.max().date())},
        "metrics": m.round(3).to_dict(orient="index"),
        "cost_sensitivity": pd.read_csv(R / "cost_sensitivity.csv").set_index("strategy").to_dict(orient="index"),
        "regimes": pd.read_csv(R / "regimes.csv").set_index("strategy").to_dict(orient="index"),
        "score_validation": pd.read_csv(R / "score_validation.csv").to_dict(orient="records"),
        "dml_main_5d_lasso": pick("DML, Lasso", "ret_5d_after"),
        "dml_main_1d_lasso": pick("DML, Lasso", "ret_1d_after"),
        "dml_placebo": pick("Placebo: DML, Lasso", "ret_5d_before"),
        "shap_share": pd.read_csv(R / "shap_xgboost.csv").set_index("feature")["share_of_total"].to_dict(),
    }
    json.dump(out, open(R / "numbers.json", "w"), indent=2, default=float)


def run():
    for f in (fig1_stance_vs_rates, fig2_score_validation, fig3_cumulative, fig4_ablation, fig5_robustness, fig6_shap, fig7_dml):
        f()
    numbers()
