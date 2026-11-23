# Member 2: Modeling & Experiments (Stages 2-4)

## Scope
- **Pipeline Stages**: Stage 2 (Training), Stage 3 (MLflow Tracking), Stage 4 (`model.pkl` Artifact & Registry)
- **Paths**: `src/crime_forecaster/features/`, `src/crime_forecaster/modeling/`, `configs/pipeline.yaml`
- **Primary Reviewer**: Member 3 (XAI & Monitoring)

## Modeling Guidelines
1. **No Temporal Leakage**: Split strictly by date (`train <= 2024`, `val = 2025`, `test = 2026`), never randomly. All lag and rolling features must use `.shift(1)` or greater.
2. **Baseline Comparison**: Log all 3 baselines (`last_week`, `rolling_4_avg`, `same_week_last_year`) in MLflow alongside candidate models.
3. **Bundled Preprocessing**: Keep `ColumnTransformer` preprocessing inside the saved `scikit-learn` `Pipeline` (`model.pkl`).
4. **Local Retraining Only**: Always train per location on local data; never deploy a Chicago model to predict another city or country.

## Tasks by Phase

### Phase 1: Chicago Baseline (Week 1)
- [ ] Pull `data/processed/chicago.parquet` via `dvc pull`.
- [ ] Run `uv run crime-train --city chicago --model poisson_regression` and log baselines + initial Poisson run to DagsHub MLflow with the `dvc_data_hash` tag.
- [ ] Reproduce Chicago's `~7.89` rolling-4-week MAE benchmark.

### Phase 2: Candidate Models & Tuning (Week 2)
- [ ] Add Open-Meteo weather features (`temp_mean`, `precip_sum`) in `src/crime_forecaster/features/builder.py`.
- [ ] Add `xgboost_poisson` (`XGBRegressor(objective="count:poisson")`) in `build_model_pipeline()` and tune hyperparameters on 2025 validation data only.
- [ ] Compare `PoissonRegressor`, `RandomForestRegressor`, `HistGradientBoostingRegressor(loss="poisson")`, and `XGBRegressor(objective="count:poisson")` in MLflow on MAE, area-week MAE, Poisson deviance, and Top-10 hit rate.
- [ ] Register the best Chicago model and verify 2026 test MAE < `7.89`.

### Phase 3: Portability Experiments (Week 3)
- [ ] **Experiment 1 (5 Locations)**: Train and log models for Chicago, San Francisco, London Met, Toronto, and Madagascar (using simpler regularized models for monthly series). Verify each location beats its local baseline.
- [ ] **Experiment 2 (Direct Transfer)**: Evaluate Chicago's trained model directly on San Francisco vs. a locally trained SF model to quantify the transfer gap.
- [ ] **Experiment 3 (Learning Curve)**: Run `modeling/experiments.py` on 4, 8, 12, 26, and 52 weeks of local history to find when the model first beats the local baseline.

## Acceptance Criteria
- Every registered model version in MLflow links to its DVC data hash and validation/test metrics.
- `model.pkl` produces identical predictions across machines.
