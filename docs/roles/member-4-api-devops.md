# Member 4: API, Core Contracts & DevOps (Stages 5-8)

## Scope
- **Pipeline Stages**: Stage 5 (FastAPI Serving), Stage 6 (GitHub Actions CI/CD), Stage 7 (Docker), Stage 8 (Render -> Azure Container Apps Deployment)
- **Paths**: `src/crime_forecaster/core/`, `src/crime_forecaster/api/`, `.github/`, `Dockerfile`, `docker-compose.yml`, `render.yaml`, `pyproject.toml`
- **Primary Reviewer**: Member 5 (Frontend)

## Tasks by Phase

### Phase 0: Repository & Remote Setup
- [ ] Push initial repository to GitHub and configure branch protection on `main` (require PR, CI passing, 1 approval).
- [ ] Update `.github/CODEOWNERS` with all 5 teammates' GitHub usernames.
- [ ] Connect a public DagsHub repository (free DVC remote and MLflow tracking for 5 collaborators) and share remote setup commands.
- [ ] Open Phase 1 GitHub Issues from `docs/ISSUE_BACKLOG.md`.

### Phase 1: Live Render Deployment (Week 1)
- [ ] Deploy the Dockerized FastAPI service to Render using `render.yaml`, verifying clean startup and low container memory usage.
- [ ] Add `RENDER_DEPLOY_HOOK_URL` to GitHub Secrets so merges to `main` redeploy via `cd-deploy.yml`.
- [ ] Set `CORS_ORIGINS` on Render to allow Member 5's deployed frontend origin.
- [ ] Verify `/health`, `/docs`, `/api/v1/forecast?city=chicago`, and `/api/v1/explain?city=chicago&area_id=1` respond from a phone.

### Phase 2: Production Artifact Serving, Caching & Azure Migration (Week 2)
- [ ] Configure DVC artifact delivery (`data/processed/chicago.parquet`, `artifacts/models/chicago/model.pkl`) into the runtime container so `/api/v1/forecast` serves real model predictions (`is_demo_fallback: false`) instead of synthetic fallback.
- [ ] Add lightweight in-memory response caching on `/api/v1/forecast` and `/api/v1/explain`, and verify configurable `CORS_ORIGINS` handling.
- [ ] Migrate API deployment from Render to Microsoft Azure Container Apps + Azure Container Registry (ACR), updating deployment manifests and `.github/workflows/cd-deploy.yml` while keeping container memory usage lean and efficient.

### Phase 3: Multi-City Serving & Weekly Loop (Week 3)
- [ ] Verify all 5 locations (`chicago`, `san_francisco`, `uk_met`, `toronto`, `madagascar`) lazy-load cleanly on Azure Container Apps with minimal cold-start latency and memory overhead.
- [ ] Finalize `.github/workflows/weekly-mlops-loop.yml` with Members 1 and 3 (ingest -> score -> drift check -> conditional retrain -> redeploy).

### Phase 4: Demo Readiness (Week 4)
- [ ] Run end-to-end integration checks against the live Azure Container Apps endpoint and verify replica readiness before the final presentation.
