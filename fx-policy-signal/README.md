# Words That Move Markets?
### Central bank tone, machine learning and the EUR/USD exchange rate

Individual capstone project, *AI for Finance*, IE University (Maria Ibáñez Rodríguez, 2026).

> **All code, data and results are in the [`fx-policy-signal/`](fx-policy-signal) folder of this repository.** Paths below are relative to that folder.

The project scores every Fed and ECB monetary policy statement (January 2019 to October 2026) from
dovish to hawkish with an NLP model (FOMC-RoBERTa), compares it with a classical dictionary method,
and tests whether the difference in tone between the two central banks (1) predicts and helps trade
EUR/USD out of sample and (2) causes EUR/USD to move around meetings (Double/Debiased ML).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mariaibanez-ie/fx-policy-signal/blob/main/fx-policy-signal/notebooks/run_all_colab.ipynb)

## Reproduce everything

**Google Colab (easiest):** click the badge above and run all cells (about 12–15 minutes on CPU, 6–8 with a GPU).

**Locally** (Python 3.10–3.12):

```bash
cd fx-policy-signal
pip install -r requirements.txt
python run_all.py                 # full run incl. FOMC-RoBERTa scoring (~12-15 min CPU)
python run_all.py --skip-scoring  # reuse committed RoBERTa scores (~4-5 min)
streamlit run app/app.py          # optional dashboard
```

All raw data are frozen in `data/raw/` (cut at **13 November 2026**), so every run gives the same
numbers. Seeds are fixed (`src/config.py`). A clean run from an empty `results/` folder was checked
to reproduce every output file byte for byte, and re-scoring with FOMC-RoBERTa reproduces the
committed scores exactly. `python run_all.py --refresh-data` re-downloads the raw data (not needed).

## Repository structure

```
run_all.py                  one command: data -> scores -> features -> models -> results -> figures
src/config.py               dates, paths, seeds, trading-rule settings, hyperparameter grids
src/download_data.py        (optional) re-download prices, VIX, policy rates, statements
src/scoring.py              FOMC-RoBERTa and dictionary stance scores
src/features.py             daily dataset + meeting events, no look-ahead
src/stationarity.py         ADF tests on the pre-test window -> final feature sets
src/validate_scores.py      do scores anticipate policy-rate changes? (RoBERTa vs dictionary)
src/models.py               walk-forward logistic regression and XGBoost, tuned by time-series CV
src/evaluate.py             positions, costs, Sharpe, drawdown, turnover, regimes, diagnostics
src/dml_analysis.py         Double/Debiased ML, placebo and robustness
src/interpret.py            SHAP (XGBoost) and coefficients (logistic)
src/decomposition.py        which change removes the naive edge: stationarity vs tuning
src/inference.py            Newey-West t-stats and block-bootstrap Sharpe confidence intervals
src/figures.py              all manuscript figures + results/numbers.json
app/app.py                  Streamlit dashboard
notebooks/run_all_colab.ipynb   Colab reproduction notebook
data/raw/                   frozen inputs (see Data sources)
data/processed/             scores, dataset.csv, events.csv
results/                    every table in the manuscript (CSV) + numbers.json
figures/                    every figure in the manuscript
```

## Where each manuscript result comes from

| Manuscript item | File | Produced by |
|---|---|---|
| Figure 1, stance scores vs policy rates | `figures/fig1_stance_vs_rates.png` | `src/figures.py` |
| Figure 2, score validation (RoBERTa vs dictionary) | `figures/fig2_score_validation.png`, `results/score_validation.csv` | `src/validate_scores.py` |
| Table: stationarity tests | `results/stationarity.csv` | `src/stationarity.py` |
| Table: tuned hyperparameters | `results/tuning.csv` | `src/models.py` |
| Table: walk-forward performance (incl. naive untuned comparison) | `results/metrics.csv` | `src/models.py`, `src/evaluate.py` |
| Figure 3, cumulative returns | `figures/fig3_cumulative_returns.png` | `src/figures.py` |
| Figure 4, ablation | `figures/fig4_ablation.png` | `src/figures.py` |
| Figure 5, cost sensitivity and VIX regimes | `figures/fig5_robustness.png`, `results/cost_sensitivity.csv`, `results/regimes.csv` | `src/evaluate.py` |
| Yearly returns, long share, correlations | `results/yearly.csv`, `results/long_share_by_year.csv`, `results/diagnostics.csv` | `src/evaluate.py` |
| Robustness: stationarity vs tuning (2 × 2) | `results/decomposition.csv` | `src/decomposition.py` |
| Significance: Newey-West t-stats, bootstrap Sharpe CIs | `results/inference.csv`, `results/sharpe_differences.csv` | `src/inference.py` |
| Figure 6, SHAP | `figures/fig6_shap.png`, `results/shap_xgboost.csv` | `src/interpret.py` |
| Logistic coefficients | `results/logistic_coefficients.csv` | `src/interpret.py` |
| Figure 7 and table, DML | `figures/fig7_dml.png`, `results/dml.csv` | `src/dml_analysis.py` |
| All numbers quoted in the text | `results/numbers.json` | `src/figures.py` |

## Methodology safeguards

- **No look-ahead:** statements enter features the day after release; rates and VIX are lagged one day.
- **No leakage:** walk-forward by calendar year with a 5-day purge gap (5-day overlapping labels).
- **Tuning:** hyperparameters chosen inside each training window by `TimeSeriesSplit` (4 folds, 5-day gap, log-loss).
- **Non-stationarity:** ADF tests on 2019–2020 only; the level of the rate gap and each bank's stance level are replaced by stationary versions.
- **Costs and carry:** returns include the interest-rate carry and 1 bp per unit traded; sensitivity at 0/1/2/5 bp.

## Data sources

| Data | Source | File |
|---|---|---|
| EUR/USD daily prices | Yahoo Finance via `yfinance` (EURUSD=X) | `data/raw/eurusd_daily.csv` |
| VIX | Yahoo Finance (^VIX) | `data/raw/vix_daily.csv` |
| Fed funds target upper bound, ECB deposit rate | FRED (DFEDTARU, ECBDFR) | `data/raw/policy_rates_daily.csv` |
| FOMC statements (69) | federalreserve.gov | `data/raw/statements.csv` |
| ECB monetary policy statements (63, introductory statement) | ecb.europa.eu | `data/raw/statements.csv` |
| Hawkish/dovish classifier | Hugging Face `tim9510019/FOMC-RoBERTa` (copy of Shah, Paturi & Chava, ACL 2023) | downloaded at run time |

`data/raw/statements.csv` holds every statement's full text with its date, bank and source link.

## Disclaimer and AI use

Research project, not investment advice. Claude (Anthropic) was used as a coding and writing assistant;
all results are produced by the code in this repository.
