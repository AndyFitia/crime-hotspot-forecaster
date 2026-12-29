# Crime Hotspot Forecaster

A country-agnostic spatiotemporal forecasting pipeline that predicts next week's (or next month's) reported incident counts per geographic area, explains forecasts with SHAP, audits explanations using the ICAI 2026 robustness/fidelity framework (Ralinirina et al.), and monitors drift with Evidently AI to trigger retraining.

> **Scope and Ethics:** This system forecasts area-level reported incident counts over time, never individuals. No personal data, faces, or individual risk scores are used. Every map and API response states that counts reflect reported incidents rather than total crime.

## Live Deployment

| Service | Platform | URL |
| :--- | :--- | :--- |
| Interactive Map Dashboard | Azure Static Web Apps (Global CDN) | https://crime.uncandy.studio |
| REST API & OpenAPI Docs | Azure Container Apps (`francecentral`) | https://crime-api.uncandy.studio/docs |
| API Health & Telemetry | Azure Container Apps | https://crime-api.uncandy.studio/health |
| Data & Experiment Registry | DagsHub (DVC + MLflow) | https://dagshub.com/andyfitia/crime-hotspot-forecaster |

## MLOps Pipeline

```mermaid
flowchart LR
    S1["1. Data & Adapters<br/>DVC + Common Schema"] --> S2["2. Features & Train<br/>scikit-learn / Boosting"]
    S2 --> S3["3. Track & Audit<br/>MLflow + XAI Audit"]
    S3 --> S4["4. Artifact<br/>model.pkl per city"]
    S4 --> S5["5. Serve<br/>FastAPI OpenAPI v1"]
    S5 --> S6["6. CI/CD<br/>GitHub Actions"]
    S6 --> S7["7. Build<br/>Docker"]
    S7 --> S8["8. Deploy<br/>Azure Container Apps + Static Web Apps"]
    S8 --> S9["9. Monitor<br/>Evidently AI"]
    S9 -- "MAE drop or drift -> retrain" --> S1
```

## Supported Locations

Adding a city or country requires a YAML config in `configs/cities/` and a category mapping CSV in `configs/maps/` (plus an adapter if the upstream API format is new). Feature engineering, modeling, XAI auditing, API serving, and monitoring are shared across all locations.

| Location | Config | Time Step | Target Scope | Serving Status | Role |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Chicago (USA) | `configs/cities/chicago.yaml` | Weekly | Reported crime | Trained (`hist_gradient_boosting_poisson`) | Primary dataset (test area-week MAE `7.49` vs. `7.93` baseline) |
| San Francisco (USA) | `configs/cities/san_francisco.yaml` | Weekly | Reported crime | Trained (`hist_gradient_boosting_poisson`) | Direct transfer vs. local retraining test |
| Toronto (Canada) | `configs/cities/toronto.yaml` | Weekly | Reported crime | Trained (`hist_gradient_boosting_poisson`) | Third country (quarterly ArcGIS data) |
| London Met (UK) | `configs/cities/uk_met.yaml` | Monthly | Reported crime | Fallback pending adapter ingestion | Second country (`data.police.uk`) |
| Madagascar (ACLED) | `configs/cities/madagascar.yaml` | Monthly | Unrest & political violence | Fallback pending adapter ingestion | Local deployment (same pipeline, related target) |

## Team Responsibilities

See [docs/TEAM_DISPATCH.md](docs/TEAM_DISPATCH.md) for the full milestone plan, review pairing, and presentation split.

| Member | Area | Pipeline Stages | Main Directories | Task Guide |
| :--- | :--- | :--- | :--- | :--- |
| Member 1 | Data & Adapters | Stage 1 (Ingestion, Schema Validation, DVC) | `src/.../data/`, `configs/cities/`, `configs/maps/` | [Guide](docs/roles/member-1-data.md) |
| Member 2 | Modeling & Experiments | Stages 2-4 (Features, Baselines, Models, MLflow) | `src/.../features/`, `src/.../modeling/` | [Guide](docs/roles/member-2-modeling.md) |
| Member 3 | XAI & Monitoring | Stage 9 (Evidently) + ICAI 2026 XAI Audit | `src/.../xai/`, `src/.../monitoring/` | [Guide](docs/roles/member-3-xai-monitoring.md) |
| Member 4 | API & DevOps | Stages 5-8 (Contracts, FastAPI, Docker, CI/CD, Deploy) | `src/.../core/`, `src/.../api/`, `.github/` | [Guide](docs/roles/member-4-api-devops.md) |
| Member 5 | Frontend & Visualization | Interactive Leaflet Map, XAI & Monitoring UI | `frontend/` | [Guide](docs/roles/member-5-frontend.md) |

## Local Setup

### Prerequisites
- Python 3.11 or 3.12 with [`uv`](https://docs.astral.sh/uv/)
- Node.js 20+ (for `frontend/`)
- Docker (optional, for container builds and local MLflow)

### Backend & Tests
```bash
cp .env.example .env
make setup          # Core + dev dependencies (use `make setup-ml` for MLflow/SHAP/Evidently/DVC)
make test           # Unit and FastAPI integration tests
make lint           # Ruff lint and format check
make typecheck      # Mypy check
make run-api        # FastAPI at http://localhost:8000/docs
```

### Frontend
```bash
cd frontend
cp .env.example .env
npm install
npm run dev         # React + Vite + Leaflet UI at http://localhost:5173
```

### Local Synthetic Run
```bash
uv run crime-ingest --city chicago --synthetic
uv run crime-train --city chicago --model hist_gradient_boosting_poisson
```

## Documentation
- [docs/starter/README.md](docs/starter/README.md): beginner handbook (system trace, Python tooling, DVC, tabular ML, XAI/monitoring, EDA)
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): system design, shared schemas, memory constraints, XAI equations
- [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md): Microsoft Azure deployment guide (ACR, Container Apps, Static Web Apps, OIDC CI/CD) plus Render + Vercel fallback setup
- [docs/TEAM_DISPATCH.md](docs/TEAM_DISPATCH.md): task breakdown, phase gates, PR pairing, defense plan
- [docs/CONTRIBUTING.md](docs/CONTRIBUTING.md): branching, PR checklist, DagsHub DVC/MLflow setup
- [docs/ETHICS.md](docs/ETHICS.md): ethical boundaries, reporting-bias notes, Madagascar ACLED framing
