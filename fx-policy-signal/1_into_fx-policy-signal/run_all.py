"""Reproduce every result, table and figure in the manuscript, from the frozen raw data.

    python run_all.py                 # full run, including FOMC-RoBERTa scoring (~12-15 min on CPU)
    python run_all.py --skip-scoring  # reuse the committed RoBERTa scores (~4-5 min)
    python run_all.py --refresh-data  # first re-download raw data up to config.END (not needed to reproduce)

Outputs: data/processed/, results/ (tables, numbers.json) and figures/.
"""
import argparse
import time
import warnings

warnings.filterwarnings("ignore")

from src import config, scoring, features, stationarity, models, evaluate, validate_scores, dml_analysis, interpret, decomposition, inference, figures  # noqa: E402

STEPS = [
    ("Score statements (FOMC-RoBERTa + dictionary)", None),
    ("Build daily dataset and meeting events", features.run),
    ("Stationarity tests (feature selection)", stationarity.run),
    ("Validate stance scores against policy-rate changes", validate_scores.run),
    ("Walk-forward models with time-series CV tuning", models.run),
    ("Backtest, costs, regimes, diagnostics", evaluate.run),
    ("Double/Debiased ML", dml_analysis.run),
    ("Interpretation: SHAP and coefficients", interpret.run),
    ("Decomposition: stationarity vs tuning", decomposition.run),
    ("Inference: Newey-West t-stats, bootstrap Sharpe CIs", inference.run),
    ("Figures and key numbers", figures.run),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-scoring", action="store_true", help="reuse data/processed/scores_roberta.csv")
    ap.add_argument("--refresh-data", action="store_true", help="re-download raw data before running")
    args = ap.parse_args()
    t0 = time.time()
    if args.refresh_data:
        from src import download_data
        print("== Refreshing raw data")
        download_data.download_markets()
        download_data.download_statements()
    for i, (name, fn) in enumerate(STEPS, 1):
        print(f"== [{i}/{len(STEPS)}] {name}")
        if fn is None:
            scoring.run(rescore_roberta=not args.skip_scoring)
        else:
            fn()
    print(f"\nDone in {time.time() - t0:.0f}s. Sample: {config.START} to {config.END}. "
          "Tables in results/, figures in figures/.")


if __name__ == "__main__":
    main()
