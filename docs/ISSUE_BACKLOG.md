# GitHub Issues Backlog (Phases 1-3)

Reference draft of planned issues organized by milestone and member assignment. **GitHub Issues** (paired with Milestones and the Project board) is the live source of truth for active task instructions, acceptance criteria, and review feedback; update an open Issue directly whenever scope changes during a phase.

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

## Milestone: Phase 2 - Model Tuning, Weather Features, XAI Audit & Production Serving

### `[M1] Open-Meteo weather enrichment and LA UCR->NIBRS schema-drift CI fixture`
- **Assignee**: Member 1 (Data)
- **Labels**: `stage-1-data`, `phase-2`
- **Checklist**:
  - [ ] Implement historical weather ingestion (`temp_mean_c`, `precip_sum_mm`) via `crime-ingest-weather` producing `data/processed/chicago_weather.parquet`
  - [ ] Wire `ingest_chicago_weather` as a reproducible stage in `dvc.yaml` (`dvc repro` + `dvc push` to DagsHub) instead of manual `dvc add`
  - [ ] Add offline unit tests for weather aggregation/validation (`MockTransport`) and a Los Angeles UCR -> NIBRS schema-drift fixture test in CI under `tests/`

### `[M2] Tune and compare forecasting models in MLflow with weather features`
- **Assignee**: Member 2 (Modeling)
- **Labels**: `stage-2-train`, `stage-3-mlflow`, `phase-2`
- **Checklist**:
  - [ ] Join Member 1's weather features (`temp_mean_c`, `precip_sum_mm`) cleanly without temporal leakage in `src/crime_forecaster/features/builder.py`
  - [ ] Add `xgboost_poisson` (`XGBRegressor(objective="count:poisson")`) and compare `PoissonRegressor`, `RandomForestRegressor`, `HistGradientBoostingRegressor(loss="poisson")`, and `XGBRegressor` on the temporal split in MLflow
  - [ ] Benchmark runs with and without weather features against the `7.89` area-week MAE baseline on the 2026 test set
  - [ ] Push the winning `artifacts/models/chicago/model.pkl` via DVC (`dvc push`) and commit updated `metadata.json`

### `[M3] Expand XAI audit (TreeSHAP + LIME) and stabilize benchmark and drift workflows`
- **Assignee**: Member 3 (XAI & Monitoring)
- **Labels**: `stage-9-monitor`, `xai`, `phase-2`
- **Checklist**:
  - [ ] Add TreeSHAP and LIME comparison alongside existing explainers in `src/crime_forecaster/xai/`
  - [ ] Stabilize `crime_forecaster.xai.benchmark` and generate the ICAI 2026 Trust Score comparison table ($R$, $F$, $T$, and latency) across candidate models under `artifacts/reports/`
  - [ ] Ensure Evidently drift reports execute cleanly through reproducible CLI/config entry points

### `[M4] Serve real DVC model artifacts in production and migrate deployment to Azure Container Apps`
- **Assignee**: Member 4 (API & DevOps)
- **Labels**: `stage-5-api`, `stage-6-cicd`, `stage-7-docker`, `stage-8-deploy`, `phase-2`
- **Checklist**:
  - [ ] Deliver DVC-tracked production artifacts (`data/processed/chicago.parquet`, `artifacts/models/chicago/model.pkl`) into the serving container so live `/api/v1/forecast` and `/api/v1/explain` return real predictions (`is_demo_fallback: false`)
  - [ ] Add lightweight in-memory response caching on `/api/v1/forecast` and `/api/v1/explain`, and verify configurable `CORS_ORIGINS` handling
  - [ ] Migrate API hosting from Render to Microsoft Azure Container Apps backed by Azure Container Registry (ACR)
  - [ ] Update deployment manifests and `.github/workflows/cd-deploy.yml` for automated builds and deploys from `main` while keeping container footprints lean

### `[M5] Polish frontend dashboard filters, intervals, and live XAI audit views`
- **Assignee**: Member 5 (Frontend)
- **Labels**: `frontend`, `phase-2`
- **Checklist**:
  - [ ] Add crime-family filtering (`all`, `violent`, `property`, `vehicle`, `drugs`, `public_order`) wired to `GET /api/v1/forecast`
  - [ ] Display forecast-vs-previous-week deltas and 95% prediction intervals clearly across map tooltips and inspector panels
  - [ ] Polish `XaiTrustPanel.tsx` and validate end-to-end against the real-model production API (`is_demo_fallback: false`)

---

## Milestone: Phase 3 - Multi-Country Portability & 4 Drift Case Studies

- `[M1]` Build and DVC-version adapters for San Francisco, London Met (`police.uk`), Toronto, and Madagascar (`ACLED`)
- `[M2]` Run portability experiments: 5-place baseline comparison, Direct Transfer (Chicago -> SF), Learning Curve (4..52 weeks)
- `[M3]` Replay 4 drift case studies in Evidently (2024->2025 gradual, 2020 COVID sudden, LA schema drift, Summer/Winter seasonality) and wire retrain trigger
- `[M4]` Verify multi-city lazy loading stays fast and memory-efficient on Azure Container Apps + finalize `.github/workflows/weekly-mlops-loop.yml`
- `[M5]` Add GeoJSON boundaries for all 5 locations, Madagascar ACLED caveat banner, and Monitoring & Drift report viewer
