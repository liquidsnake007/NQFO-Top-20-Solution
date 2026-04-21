# NQFO 2026: IV Surface Interpolation (Top 20 National)

This repository contains a competition solution for missing implied volatility (IV) interpolation on a synthetic NIFTY50 options surface.

The solution placed in the Top 20 nationally in the National Quant Finance Olympiad 2026.

## Problem

Given option-surface rows across:

- moneyness: 0.80 to 1.20
- maturities: 1M, 2M, 3M, 6M
- option types: call and put

predict missing `iv_observed` values in `test.csv`.

Roughly 30% to 45% of IVs are missing depending on slice/date. The metric is RMSE on hidden test targets.

## Core Insight

Treat this as a within-date interpolation problem, not a pure time-series forecasting problem.

Each test date has many known anchors from the same date. The model conditions on those anchors to reconstruct the full surface shape.

## Final Results

- CV RMSE: `0.6011`
- Backtester RMSE: `0.5820`

## Method Summary

### 1) Dual-model ensemble

- Model A: LightGBM with rich geometry + regime + anchor features (37 features)
- Model B: LightGBM + CatBoost blend with put-call symmetry signals
- Final blend: `0.80 * ModelA + 0.20 * ModelB`

### 2) Date-level anchor conditioning

Features include:

- ATM IV by maturity (`atm_1M`, `atm_2M`, `atm_3M`, `atm_6M`)
- term structure slopes (`1M-3M`, `1M-6M`)
- cross-sectional statistics (`mean_iv`, `std_iv`, wing ratio)

### 3) Regime detection

- K-Means clustering on `(ATM IV, term slope)` into 3 regimes
- Regime-normalized ATM features improved generalization

### 4) Discrete maturity structure

Using `tau_rank in {0, 1/3, 2/3, 1}` performed better than only raw continuous `tau` for smile behavior across maturity buckets.

### 5) Opposite option-type anchor feature

Model B uses opposite-type IV at the same node (when available), which materially helped on held-out/live-like masking.

### 6) Arbitrage-aware post-processing

Calendar monotonicity enforced via isotonic regression on total variance:

`w(T) = sigma^2 * T`, constrained non-decreasing in maturity for fixed `(date, strike, option_type)`.

## What Was Tested and Rejected

- SVI-only fitting
- Gaussian Processes
- Matrix completion (SVT)
- Markov Switching regimes
- XGBoost alternatives

These underperformed versus the final globally trained interpolation approach under proper held-out validation.

## Repository Contents

- `solution.py`: final runnable model, trains and writes `submission.csv`
- `backtest.py`: synthetic backtester to approximate competition masking
- `requirements.txt`: dependencies
- `methodology.pdf`: one-page methodology write-up
- `PS.pdf`: original problem statement
- `train.csv`, `test.csv`, `sample_submission.csv`: competition data files

## Quickstart

```bash
pip install -r requirements.txt
python solution.py
```

This creates:

- `submission.csv`

## Backtesting

```bash
python backtest.py
python backtest.py --n_test_dates 20
python backtest.py --folds 3
```

## Notes

- No external market data is used.
- Uses test-known anchors as allowed by the competition setup.
- Predictions are clipped to satisfy minimum IV constraints.

## License

This repository is shared for educational and portfolio purposes.
