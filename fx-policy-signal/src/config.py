"""Project settings: dates, paths, seeds and model grids, in one place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
STATEMENTS_FILE = RAW / "statements.csv"   # all 132 statements: bank, date, words, url, text
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
for _d in (PROCESSED, RESULTS, FIGURES):
    _d.mkdir(parents=True, exist_ok=True)

# Frozen sample: every result in the manuscript uses data up to this date.
START = "2018-06-01"          # prices start (a few months of history before the first statement)
STATEMENT_START_YEAR = 2019
END = "2026-11-13"

SEED = 42

# Walk-forward design
TEST_YEARS = list(range(2021, 2027))   # train on all earlier years, test one year at a time
HORIZON = 5                            # target: EUR/USD up over the next 5 trading days
GAP = HORIZON                          # days purged between train and test (labels overlap 5 days)
CV_SPLITS = 4                          # inner time-series CV folds for hyperparameter tuning

# Trading rule
TARGET_VOL = 0.07      # annual volatility target for position sizing
MAX_LEVERAGE = 2.0
CONF_SCALE = 0.10      # full size when P(up) is 0.5 +/- 0.10
COST_BP = 1.0          # baseline cost per unit of position traded, basis points
COST_GRID_BP = [0, 1, 2, 5]

# Hyperparameter grids (searched inside every training window)
LOGIT_GRID = {"C": [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]}
XGB_GRID = {
    "max_depth": [1, 2, 3],
    "n_estimators": [50, 100, 300],
    "learning_rate": [0.01, 0.03, 0.1],
    "min_child_weight": [20, 50, 100],
}

ROBERTA_MODEL = "tim9510019/FOMC-RoBERTa"   # public copy of the Trillion Dollar Words classifier
