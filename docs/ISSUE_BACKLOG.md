# GitHub Issues Backlog (Phases 1-3)

Suggested GitHub Issues organized by milestone and member assignment.

## Milestone: Phase 1 - Chicago End-to-End Baseline

### `[M1] Quarterly cached Chicago Socrata adapter and DVC snapshot`
- **Assignee**: Member 1 (Data)
- **Labels**: `stage-1-data`, `phase-1`
- **Checklist**:
  - [ ] Add retry/backoff to `SocrataAdapter.fetch_raw`
  - [ ] Cache quarterly pulls under `data/raw/chicago/`
  - [ ] Map Chicago Community Area IDs (`1..77`) to official names
  - [ ] Validate `data/processed/chicago.parquet` and push via `dvc push`
  - [ ] Confirm teammates can pull identical data with `dvc pull`

### `[M2] Train Chicago baselines and initial Poisson model in MLflow`
- **Assignee**: Member 2 (Modeling)
- **Labels**: `stage-2-train`, `stage-3-mlflow`, `phase-1`
- **Checklist**:
  - [ ] Log all 3 baselines (`last_week`, `rolling_4_avg`, `same_week_last_year`) in MLflow
  - [ ] Reproduce Chicago's `~7.89` rolling-4-week MAE benchmark
  - [ ] Export `artifacts/models/chicago/model.pkl` and `metadata.json`

### `[M3] Verify prediction logging and first Evidently 2024 vs 2025 drift report`
- **Assignee**: Member 3 (XAI & Monitoring)
- **Labels**: `stage-9-monitor`, `xai`, `phase-1`
- **Checklist**:
  - [ ] Verify `PredictionStore` writes records on `/api/v1/forecast`
  - [ ] Generate first Evidently HTML drift report comparing Chicago 2024 vs. 2025
  - [ ] Benchmark `audit_explanation` latency on the baseline model

### `[M4] Deploy Dockerized FastAPI to Render and configure CI/CD + DagsHub`
- **Assignee**: Member 4 (API & DevOps)
- **Labels**: `stage-5-api`, `stage-6-cicd`, `stage-7-docker`, `stage-8-deploy`, `phase-1`
- **Checklist**:
  - [ ] Enable branch protection on `main`
  - [ ] Connect public DagsHub repo for DVC + MLflow
  - [ ] Deploy API to Render free tier and verify `/health` and `/docs` from a phone
  - [ ] Confirm container RSS memory stays under 400 MB

### `[M5] Connect React + Leaflet UI to Render API and load Chicago GeoJSON`
- **Assignee**: Member 5 (Frontend)
- **Labels**: `frontend`, `phase-1`
- **Checklist**:
  - [ ] Render Chicago 77 Community Areas choropleth with `L.geoJSON`
  - [ ] Deploy static frontend (Vercel / Netlify / GitHub Pages)
  - [ ] Clicking any area loads `/api/v1/explain` and displays its Trust Score

---

## Milestone: Phase 2 - Boosting Models & ICAI 2026 XAI Audit

- `[M1]` Add Open-Meteo historical weather enrichment + LA UCR->NIBRS schema-drift CI fixture
- `[M2]` Compare Poisson / RF / HistGradientBoosting / XGBoost in MLflow and beat `7.89` MAE on 2026 test set
- `[M3]` Add TreeSHAP + LIME comparison and generate ICAI 2026 Trust Score table ($R$, $F$, $T$) across models
- `[M4]` Load promoted MLflow/DVC artifacts in FastAPI + add response caching on `/forecast` and `/explain`
- `[M5]` Add crime-family filter, uncertainty interval display, and XAI Trust Gauge polish

---

## Milestone: Phase 3 - Multi-Country Portability & 4 Drift Case Studies

- `[M1]` Build and DVC-version adapters for San Francisco, London Met (`police.uk`), Toronto, and Madagascar (`ACLED`)
- `[M2]` Run portability experiments: 5-place baseline comparison, Direct Transfer (Chicago -> SF), Learning Curve (4..52 weeks)
- `[M3]` Replay 4 drift case studies in Evidently (2024->2025 gradual, 2020 COVID sudden, LA schema drift, Summer/Winter seasonality) and wire retrain trigger
- `[M4]` Verify multi-city lazy loading stays < 400 MB RSS on Render + finalize `.github/workflows/weekly-mlops-loop.yml`
- `[M5]` Add GeoJSON boundaries for all 5 locations, Madagascar ACLED caveat banner, and Monitoring & Drift report viewer
