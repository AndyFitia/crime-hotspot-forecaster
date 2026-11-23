# ADR-002: Strict Temporal Splitting & Count-Based Poisson Modeling

- **Status**: Accepted
- **Date**: 2026-11-22
- **Owners**: Member 2 (Modeling), Member 4 (API & DevOps)

## Context
Incident counts per `(area, period, crime_family)` are non-negative, right-skewed time series with strong autocorrelation and seasonality. Standard random train/test splits cause severe temporal leakage and artificially inflated metrics.

## Decision
1. Enforce strict chronological splits (`train <= 2024`, `val = 2025`, `test = 2026`) via `temporal_train_val_test_split`, raising `DataLeakageError` on any overlap.
2. Complete missing panel grid cells with `0` before computing `.shift(1)` lag and rolling features so lags never jump across empty weeks.
3. Optimize count-appropriate models (`PoissonRegressor`, `HistGradientBoostingRegressor(loss="poisson")`, `XGBRegressor(objective="count:poisson")`) and evaluate against three mandatory naive baselines using MAE, Poisson deviance, and Top-10 hit rate.

## Consequences
- Offline evaluation faithfully reflects real-world forecasting performance.
- Tree/linear models remain small (< 20 MB), enabling fast CPU inference inside Render's 512 MB RAM limit.
