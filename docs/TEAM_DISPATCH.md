# Team Task Plan & Milestones

This document outlines the division of work across the 5 team members, phase gates, PR review pairing, and final presentation structure. Directory ownership is mirrored in `.github/CODEOWNERS`.

## 1. Roles & Ownership

Initial roles cover Phase 1 so the baseline pipeline ships quickly without bottlenecks. Once Phase 1 is working end-to-end, teammates are free to rotate or swap tracks between phases so everyone gets hands-on experience across multiple stages of the pipeline.

| Member | Role | Pipeline Stages | Codebase Scope | Main Defense Output |
| :--- | :--- | :--- | :--- | :--- |
| Member 1 | Data & Adapters | Stage 1 (Ingestion, Common Schema, DVC) | `src/.../data/`, `configs/cities/`, `configs/maps/`, `dvc.yaml` | Multi-city adapters (Chicago, SF, UK, Toronto, Madagascar ACLED), LA schema-drift guard, DVC snapshots |
| Member 2 | Modeling & Experiments | Stages 2-4 (Features, Baselines, Models, MLflow) | `src/.../features/`, `src/.../modeling/`, `configs/pipeline.yaml` | Leak-free features, beating Chicago's `7.89` baseline MAE, MLflow tracking, direct-transfer and learning-curve charts |
| Member 3 | XAI & Monitoring | Stage 9 (Evidently) + ICAI 2026 XAI Audit | `src/.../xai/`, `src/.../monitoring/` | TreeSHAP + Robustness/Fidelity/Trust Score comparison table, 4 drift case studies, retrain trigger |
| Member 4 | API & DevOps | Stages 5-8 (Contracts, FastAPI, Docker, CI/CD, Deploy) | `src/.../core/`, `src/.../api/`, `.github/`, `Dockerfile`, `render.yaml` | Live API (`/docs`) on Render (Phase 1) -> Azure Container Apps + ACR (Phase 2+), DVC model serving, CI/CD + weekly retrain workflow |
| Member 5 | Frontend & Visualization | Web App & Map UI | `frontend/` (React + Vite + TS + Leaflet) | Multi-city GeoJSON choropleth map, uncertainty intervals, SHAP & Trust Score panel, monitoring view & caveats |

## 2. Build Plan: 5 Phases, 4 Gates

We only move to the next phase once the current gate passes on `main`. Getting a simple baseline live end-to-end comes before model tuning.

```mermaid
flowchart LR
    P0["Phase 0: Setup<br/>Repo, Contracts, CI"] --> G1{"Gate 1:<br/>Everyone runs make test<br/>and dvc pull"}
    G1 --> P1["Phase 1: End-to-End Baseline<br/>Chicago live on Render + Map"]
    P1 --> G2{"Gate 2:<br/>Public URL and Map<br/>answer from a phone"}
    G2 --> P2["Phase 2: Tuning, Weather & Serving<br/>Boosting + XAI Audit + Azure Migration"]
    P2 --> G3{"Gate 3:<br/>Chicago Test MAE < 7.89<br/>and XAI audited"}
    G3 --> P3["Phase 3: Multi-Country Proof<br/>SF, UK, Toronto, Madagascar"]
    P3 --> G4{"Gate 4:<br/>Every city beats baseline<br/>and 4 drift studies logged"}
    G4 --> P4["Phase 4: Loop & Defense<br/>Weekly retrain, UI polish, rehearsal"]
```

## 3. Phase-by-Phase Breakdown

### Phase 0: Repository & Tooling Setup
- Push initial repository to GitHub, enable branch protection on `main` (require CI + 1 reviewer), connect public DagsHub repo (free DVC + MLflow for 5 collaborators), fill in GitHub handles in `.github/CODEOWNERS`.
- Every member clones the repo, runs `make setup && make test` and `cd frontend && npm install && npm run build`, and reads `docs/ARCHITECTURE.md`, `docs/ETHICS.md`, and their guide in `docs/roles/`.

### Phase 1: Chicago End-to-End Baseline (Week 1)
- **Member 1**: Implement quarterly cached Socrata pull for Chicago (2022-2026), validate Common Schema, push `data/processed/chicago.parquet.dvc` to DagsHub. Keep CI tests offline with small fixtures.
- **Member 2**: Run `crime-train --city chicago` on real Chicago data, log all 3 naive baselines (`last_week`, `rolling_4_avg`, `same_week_last_year`) and an initial `PoissonRegressor` to MLflow, export `artifacts/models/chicago/model.pkl`.
- **Member 3**: Verify `PredictionStore` logging, run an initial Evidently drift report on Chicago 2024 vs. 2025, and benchmark `audit_explanation` runtime on the baseline model.
- **Member 4**: Keep Docker runtime memory lean, deploy the FastAPI service to Render (using synthetic fallback until DVC artifacts are packaged in Phase 2), wire auto-deploy on `main`, and verify `/health` and `/api/v1/forecast?city=chicago` from a phone.
- **Member 5**: Point React + Leaflet app to the live Render API, deploy frontend (Vercel/Netlify/GitHub Pages), and add Chicago 77 Community Areas GeoJSON choropleth polygons.

### Phase 2: Model Tuning, Weather Features, XAI Audit & Production Serving (Week 2)
- **Member 1**: Finalize Open-Meteo historical weather enrichment (`temp_mean_c`, `precip_sum_mm`) and add a Los Angeles UCR -> NIBRS schema-drift fixture test in CI.
- **Member 2**: Compare `PoissonRegressor`, `RandomForestRegressor`, `HistGradientBoostingRegressor(loss="poisson")`, and `XGBRegressor(objective="count:poisson")` in MLflow with weather features; beat Chicago's `7.89` area-week MAE on the 2026 test set.
- **Member 3**: Add TreeSHAP and LIME support in `src/crime_forecaster/xai/`, fix benchmark reliability issues, and generate the ICAI 2026 Trust Score comparison table (Robustness, Fidelity, Trust Score) across candidate models.
- **Member 4**: Deliver DVC-tracked production artifacts (`chicago.parquet`, `model.pkl`) into the serving container (`is_demo_fallback: false`), add lightweight caching on `/forecast` and `/explain`, and migrate deployment from Render to Microsoft Azure Container Apps + Azure Container Registry (ACR).
- **Member 5**: Add crime-family filter, area comparison details (forecast vs. previous week with 95% interval), and polish the XAI Trust Score display against live production forecasts.

### Phase 3: Multi-Country Portability & Drift Case Studies (Week 3)
- **Member 1**: Implement and DVC-version adapters for San Francisco, London Met (`police.uk`), Toronto, and Madagascar (`ACLED`).
- **Member 2**: Run `crime-train` across all 5 locations (verifying each beats its local baseline), then run the Direct Transfer test (Chicago -> SF) and Learning Curve experiment (4, 8, 12, 26, 52 weeks).
- **Member 3**: Replay all 4 historical drift case studies in Evidently AI (Chicago 2024 -> 2025 gradual drift, 2020 COVID sudden drift, LA March 2024 schema drift, Summer vs. Winter seasonality) and wire `monitoring/trigger.py` into the weekly workflow.
- **Member 4**: Verify all 5 locations lazy-load cleanly on Azure Container Apps with minimal memory overhead and finalize `.github/workflows/weekly-mlops-loop.yml`.
- **Member 5**: Add GeoJSON boundaries for all 5 locations (including Madagascar Admin1 regions with the unrest-vs-crime banner) and add a Monitoring & Drift tab linking Evidently reports.

### Phase 4: Integration, Report & Rehearsal (Week 4)
- Freeze contracts 4 days before the defense, run an end-to-end dry run (verifying Azure Container Apps replica readiness ahead of time), finalize report tables and slides, and rehearse handoffs.

## 4. Peer-Review Pairing

Every PR into `main` requires green CI and 1 peer review:

| Author | Primary Reviewer | Focus |
| :--- | :--- | :--- |
| Member 1 (Data) | Member 2 (Modeling) | Common Schema alignment with feature builder |
| Member 2 (Modeling) | Member 3 (XAI & Monitoring) | Model artifacts are SHAP-auditable and loggable |
| Member 3 (XAI & Monitoring) | Member 4 (API & DevOps) | Audit/monitoring payloads match OpenAPI schemas |
| Member 4 (API & DevOps) | Member 5 (Frontend) | API responses match TypeScript client types |
| Member 5 (Frontend) | Member 1 (Data) | Area labels, city metadata, and caveats |

## 5. Defense Presentation Split (15-20 min)

1. **Member 4 (3 min)**: Problem framing, ethics boundaries, country-agnostic architecture, CI/CD, and cloud deployment (Render to Azure Container Apps).
2. **Member 1 (3 min)**: Common Schema, 5-location adapters, DVC lineage, and the LA UCR -> NIBRS schema-drift check.
3. **Member 2 (4 min)**: Temporal validation without leakage, beating Chicago's `7.89` MAE in MLflow, direct-transfer and learning-curve results.
4. **Member 3 (4 min)**: ICAI 2026 XAI audit (Robustness, Fidelity, Trust Score + NaN handling), Evidently drift case studies, and retrain trigger.
5. **Member 5 (3 min)**: Live interactive map walkthrough (Chicago, UK, Madagascar with uncertainty bounds and caveats).
