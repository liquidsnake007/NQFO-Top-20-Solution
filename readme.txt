Top 20 national result - National Quant Finance Olympiad 2026.

Problem: interpolate missing implied volatility (IV) values on a synthetic
NIFTY50 options surface.

Key reframing:
This is primarily a within-date interpolation problem, not pure forecasting.
Each test date includes many known same-day anchors that define local surface
shape and level.

Approach highlights:
- Dual-model ensemble (LightGBM + CatBoost)
- 37 engineered features for smile geometry, term structure, and regimes
- 3-state regime detection from ATM IV and term slope
- Discrete maturity rank features for bucket-wise smile shifts
- Opposite option-type IV feature when available
- Isotonic post-processing to enforce calendar monotonicity in total variance

What was tested and rejected:
SVI-only fitting, Gaussian Process regression, matrix completion (SVT),
Markov Switching regimes, and XGBoost alternatives.

Final metrics:
- CV RMSE: 0.6011
- Backtester RMSE: 0.5820

For full documentation, setup, and usage, see README.md.