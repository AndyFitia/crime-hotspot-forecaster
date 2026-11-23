# Member 3: XAI Auditing & Monitoring (Stage 9 + ICAI 2026 Audit)

## Scope
- **Pipeline Stage**: Stage 9 (Evidently AI Drift & Performance Monitoring + Retrain Trigger) and XAI Robustness/Fidelity Auditing
- **Paths**: `src/crime_forecaster/xai/`, `src/crime_forecaster/monitoring/`
- **Primary Reviewer**: Member 4 (API & DevOps)

## Technical Focus
Implement and evaluate the ICAI 2026 XAI auditing protocol (Ralinirina et al., University of Fianarantsoa) computing Robustness ($R$), Fidelity ($F$), and Trust Score ($T = \alpha R + \beta F$), alongside Stage 9 drift monitoring with Evidently AI to close the retraining loop.

## Tasks by Phase

### Phase 1: Baseline Monitoring & Audit Check (Week 1)
- [ ] Review `src/crime_forecaster/xai/audit.py` and `tests/unit/test_xai_audit.py` (Gaussian perturbation JS divergence, top-$k$ feature ablation, Trust Score, and zero-attribution smoothing).
- [ ] Verify `PredictionStore` (`monitoring/store.py`) logs served forecasts and add a post-hoc scoring script joining predictions against actuals after Chicago's 7-day lag.
- [ ] Generate an initial Evidently HTML drift report comparing Chicago 2024 vs. 2025.

### Phase 2: Full XAI Audit Benchmark (Week 2)
- [ ] Add `TreeSHAP` (for Random Forest / HGB / XGBoost) and `LIME` support in `src/crime_forecaster/xai/explainer.py`.
- [ ] Run the audit protocol ($\sigma = 0.1$, $N = 30$ perturbations, multiple ablation $k$ values, $\alpha = \beta = 0.5$) across Member 2's candidate models on held-out test samples.
- [ ] Log the Model x Explainer Trust Score table ($R$, $F$, $T$) to MLflow for the report and defense.

### Phase 3: Drift Case Studies & Automated Retrain Loop (Week 3)
- [ ] Replay and save reproducible Evidently AI reports for 4 historical case studies:
  1. **Gradual drift**: Chicago 2024 -> 2025 (~10% incident decline)
  2. **Sudden drift**: Chicago 2020 COVID-19 lockdowns
  3. **Schema drift**: Los Angeles March 2024 UCR -> NIBRS switch (paired with Stage 1 validation)
  4. **Seasonality**: Summer vs. Winter shift (verifying seasonal features avoid false alarms)
- [ ] Wire `monitoring/trigger.py` into `.github/workflows/weekly-mlops-loop.yml` with Member 4 so drift alerts or MAE spikes trigger retraining automatically.

## Acceptance Criteria
- Reproducible Trust Score comparison table across models with no `NaN` failures.
- Reproducible Evidently drift reports and end-to-end retrain trigger test.
