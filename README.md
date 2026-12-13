# Cryptocurrency volatility forecasting: replication code

Reproduces every table and figure in *Forecasting Cryptocurrency Volatility: A Leak-Free
Comparison of Econometric, Machine-Learning and Deep-Learning Models with Value-at-Risk Backtesting*.

## Setup
    pip install -r requirements.txt

## Run
    python run.py all      # tuning on 2019 validation year + walk-forward test (about 1 hour on 2 CPUs)
    python analyse.py      # tables (tables/*.csv, *.tex) and figures (figures/*.png)

## Files
- `common.py`  data loading, Parkinson target, features, losses, DM / Kupiec / Christoffersen tests
- `models.py`  RW, HistMean, EWMA, GARCH, GJR-GARCH, EGARCH, HAR, ARIMA(log RV), RF, LightGBM
- `nn.py`      LSTM / GRU (PyTorch) with train-only scaling and early stopping
- `run.py`     stage 1 tuning/ablation on validation; stage 2 walk-forward test (refit every 63 days)
- `analyse.py` metrics, DM tests, Model Confidence Set, VaR backtests, figures
- `data/`      Kaggle "Cryptocurrency Historical Prices" (sudalairajkumar), ends 2021-07-06

## Extending the data to 2025
Replace the three CSVs in `data/` with daily OHLCV files that have columns
Date, Open, High, Low, Close, Volume (e.g. Yahoo Finance BTC-USD / ETH-USD / BNB-USD downloads),
keep the file names in `common.ASSETS` (or edit them), and move `VAL_START` / `TEST_START`
in `common.py` (e.g. validation 2022, test 2023-01-01 to 2025-12-31). Then rerun both commands.
Note: the loader asserts there are no missing calendar days.

## Supplementary material
`supplementary_tables.pdf` contains the full result tables (Tables S1 to S7) referred to in the paper.
`make_tables.py` regenerates the compact paper tables and the supplementary tables from `tables/*.csv`
(run it after `analyse.py`).
