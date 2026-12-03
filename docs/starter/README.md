# Starter Handbook: Crime Hotspot Forecaster

This handbook explains the entire codebase from first principles—from Python environments and `pandas` tables up to time-series machine learning, XAI auditing, Evidently drift monitoring, Docker, and the web map. It assumes general programming, Git, and SQL familiarity, with zero prior Python ML or MLOps background.

---

## 1. End-to-End Trace: One Real Question Across All 9 Stages

Everything in this repository answers one concrete question:

> **"Next week, how many property crimes will be reported in Chicago's Loop (`area_id = 32`), and why?"**

Here is what actually happens at each stage to answer that question:

```mermaid
flowchart TD
    S1["1. Data Ingestion & DVC<br/>Chicago Socrata API -> Common Schema<br/>1.38M raw incidents -> 98k aggregated rows"] --> S2["2. Feature Engineering & Training<br/>Past-only lags & rolling means<br/>Train <= 2024, Val = 2025, Test = 2026"]
    S2 --> S3["3. MLflow Tracking<br/>Compare models vs 7.89 MAE baseline<br/>Log params, DVC hash & metrics"]
    S3 --> S4["4. Model Artifact<br/>Bundle preprocessor + model into model.pkl"]
    S4 --> S5["5. FastAPI Serving<br/>GET /api/v1/forecast & /explain"]
    S5 --> S6["6. CI/CD (GitHub Actions)<br/>ruff, mypy, pytest, Docker smoke test"]
    S6 --> S7["7. Docker Build<br/>Slim image (< 512 MB RAM)"]
    S7 --> S8["8. Deployment & Map UI<br/>Render API + React/Leaflet map"]
    S8 --> S9["9. Monitoring & XAI Audit<br/>Evidently drift + ICAI 2026 Trust Score"]
    S9 -- "Live MAE degrades >= 15% OR >= 30% features drift" --> S1
```

| Stage | What Happens for `Chicago / Loop / property` | Key Files |
| :--- | :--- | :--- |
| **1. Data** | Pulls raw Chicago crimes via Socrata, drops invalid `"0"`/`"None"` areas, maps `THEFT`/`BURGLARY` to `property`, maps `32` to `Loop`, counts rows per week into `data/processed/chicago.parquet`, and saves the hash in `dvc.lock`. | `src/crime_forecaster/data/`, `configs/cities/chicago.yaml`, `configs/maps/`, `dvc.yaml` |
| **2. Features & Train** | Fills any missing `(area, family, week)` cells with `0`, builds causal lags (`lag_1`, `lag_2`, `lag_4`, `lag_52`), rolling means (`rolling_mean_4`, `rolling_mean_12`), cyclical week features, and US holidays; trains on `<= 2024`, tunes on `2025`, tests on `2026`. | `src/crime_forecaster/features/builder.py`, `src/crime_forecaster/modeling/` |
| **3. Track** | Logs naive baselines alongside candidate models (`PoissonRegressor`, `RandomForest`, `HistGradientBoosting`, `XGBoost`) to MLflow on DagsHub. | `src/crime_forecaster/modeling/train.py` |
| **4. Model** | Saves a self-contained `scikit-learn` `Pipeline` (`model.pkl`) so scaling/one-hot encoding is identical during training and serving. | `artifacts/models/chicago/model.pkl` |
| **5. Serve** | Exposes JSON endpoints (`/api/v1/forecast`, `/api/v1/hotspots`, `/api/v1/explain`, `/api/v1/monitoring/chicago`) and auto-generated Swagger UI at `/docs`. | `src/crime_forecaster/api/` |
| **6. CI/CD** | Runs `ruff`, `mypy`, offline `pytest`, frontend `tsc && vite build`, and a Docker `/health` check on pull requests before merging to `main`. | `.github/workflows/` |
| **7. Build** | Multi-stage `Dockerfile` installs only lean runtime packages (excluding MLflow, Evidently, SHAP, and notebooks) to stay well under Render's 512 MB RAM limit. | `Dockerfile`, `pyproject.toml` |
| **8. Deploy** | Runs the API container behind a public HTTPS URL on Render and serves the decoupled React + Leaflet SPA separately. | `render.yaml`, `frontend/` |
| **9. Monitor & XAI** | Logs every forecast (`PredictionStore`), compares live outcomes after Chicago's 7-day lag, checks feature drift with Evidently AI, audits explanations with the ICAI 2026 Trust Score, and triggers retraining if drift or MAE thresholds trip. | `src/crime_forecaster/monitoring/`, `src/crime_forecaster/xai/` |

---

## 2. Complete Repository Map

```text
crime-hotspot-forecaster/
├── configs/
│   ├── cities/              # One YAML per location (chicago, san_francisco, uk_met, toronto, madagascar)
│   ├── maps/                # Versioned CSVs mapping raw offense labels & area IDs to canonical names
│   └── pipeline.yaml        # Global split dates, feature lags, XAI audit params, and drift thresholds
├── data/
│   ├── raw/                 # Cached raw API downloads (git-ignored)
│   ├── processed/           # Cleaned Common Schema Parquet files (tracked by DVC/DagsHub)
│   └── predictions/         # Append-only JSONL logs of served forecasts for Stage 9 monitoring
├── artifacts/
│   ├── models/              # Saved model.pkl (DVC/MLflow) + tiny metadata.json metrics (Git)
│   └── reports/             # Generated Evidently AI HTML drift reports (git-ignored)
├── src/crime_forecaster/
│   ├── core/                # Shared Pydantic contracts, settings loader, custom exceptions, logging
│   ├── data/                # BaseCrimeAdapter registry, city adapters, schema/ethics validation, CLI
│   ├── features/            # Leak-free lag, rolling, seasonal, and holiday feature builder
│   ├── modeling/            # Temporal split, baselines, count metrics, training, portability experiments
│   ├── xai/                 # Local feature attributions + ICAI 2026 Robustness/Fidelity/Trust audit
│   ├── monitoring/          # JSONL prediction store, KS/Evidently drift checks, retrain trigger policy
│   └── api/                 # FastAPI app, lazy multi-city registry, OpenAPI v1 routes, /health telemetry
├── tests/
│   ├── conftest.py          # Session-scoped deterministic synthetic dataset fixture
│   ├── unit/                # Offline fast tests for contracts, lags/splits, XAI math, retrain trigger
│   └── integration/         # End-to-end HTTP tests against FastAPI TestClient
├── frontend/                # React + TypeScript + Vite + Leaflet interactive map and XAI/monitoring UI
├── docs/                    # Architecture, team dispatch, contributing, ethics, role guides, starter/
├── .github/                 # CODEOWNERS, PR template, and CI/CD + weekly MLOps workflows
├── pyproject.toml           # Python dependencies (core, ml, dev), CLI scripts, ruff/mypy/pytest settings
├── uv.lock                  # Exact pinned dependency lockfile
├── dvc.yaml & params.yaml   # Reproducible DVC pipeline stages and parameters
├── dvc.lock                 # Fingerprint receipt recording exact input/output hashes per DVC stage
├── Dockerfile               # Lean multi-stage production image (< 512 MB RAM)
├── docker-compose.yml       # Local API + local MLflow server stack
├── render.yaml              # Render deployment blueprint (autoDeploy: false, controlled by CD)
└── Makefile                 # Shortcut commands (`make setup`, `make test`, `make run-api`, etc.)
```

---

## 3. Reading Path

Read the 5 chapters in order, running the terminal snippets as you go:

| Chapter | Topic | What You Will Learn |
| :--- | :--- | :--- |
| [01-python-and-project-setup.md](01-python-and-project-setup.md) | Python Tooling, Types & Configs | `.venv`, `uv`, `pyproject.toml`, dependency splitting, `core/` contracts, Pydantic, `ruff`, `mypy`, `pytest` |
| [02-data-dvc-and-pandas.md](02-data-dvc-and-pandas.md) | Data, Parquet, `pandas` & DVC | Raw logs vs Common Schema, schema/PII gates, `.parquet`, `pandas` basics, DVC + DagsHub workflow |
| [03-tabular-ml-from-scratch.md](03-tabular-ml-from-scratch.md) | Tabular ML & Time Series | Feature matrices, causal lags, data leakage, temporal splits, `7.89` MAE baseline, Poisson models, MLflow |
| [04-xai-monitoring-and-mlops-loop.md](04-xai-monitoring-and-mlops-loop.md) | XAI, Drift, Serving & CI/CD | Additive attributions, ICAI 2026 Robustness/Fidelity/Trust Score, Evidently drift, FastAPI, Docker, CD |
| [05-data-visualization-and-eda.md](05-data-visualization-and-eda.md) | Visualization & EDA | The 4 industry visualization layers (Notebooks vs MLflow vs Evidently vs Frontend) + Chicago EDA recipes |

### Related Project Docs
- [docs/ARCHITECTURE.md](../ARCHITECTURE.md) — Formal contracts and system sequence diagram
- [docs/TEAM_DISPATCH.md](../TEAM_DISPATCH.md) — 5-member task split, phase gates, review pairing, defense outline
- [docs/CONTRIBUTING.md](../CONTRIBUTING.md) — Branching, PR rules, DVC setup, local quality commands
- [docs/ETHICS.md](../ETHICS.md) — Area-level boundary, reporting biases, Madagascar ACLED framing
- [docs/roles/](../roles/) — Track-specific checklists (`member-1-data.md` through `member-5-frontend.md`)
