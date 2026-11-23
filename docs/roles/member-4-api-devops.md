# Member 4: API, Core Contracts & DevOps (Stages 5-8)

## Scope
- **Pipeline Stages**: Stage 5 (FastAPI Serving), Stage 6 (GitHub Actions CI/CD), Stage 7 (Docker), Stage 8 (Render Deployment)
- **Paths**: `src/crime_forecaster/core/`, `src/crime_forecaster/api/`, `.github/`, `Dockerfile`, `docker-compose.yml`, `render.yaml`, `pyproject.toml`
- **Primary Reviewer**: Member 5 (Frontend)

## Tasks by Phase

### Phase 0: Repository & Remote Setup
- [ ] Push initial repository to GitHub and configure branch protection on `main` (require PR, CI passing, 1 approval).
- [ ] Update `.github/CODEOWNERS` with all 5 teammates' GitHub usernames.
- [ ] Connect a public DagsHub repository (free DVC remote and MLflow tracking for 5 collaborators) and share remote setup commands.
- [ ] Open Phase 1 GitHub Issues from `docs/ISSUE_BACKLOG.md`.

### Phase 1: Live Render Deployment (Week 1)
- [ ] Deploy the Dockerized FastAPI service to Render free tier (512 MB RAM) using `render.yaml`.
- [ ] Add `RENDER_DEPLOY_HOOK_URL` to GitHub Secrets so merges to `main` redeploy via `cd-deploy.yml`.
- [ ] Set `CORS_ORIGINS` on Render to allow Member 5's deployed frontend origin.
- [ ] Verify `/health`, `/docs`, `/api/v1/forecast?city=chicago`, and `/api/v1/explain?city=chicago&area_id=1` respond from a phone.

### Phase 2: Artifact Loading & Caching (Week 2)
- [ ] Update `api/registry.py` to load promoted `Production` artifacts per city from MLflow/DVC at build or startup time, keeping container RSS memory under 400 MB.
- [ ] Add lightweight caching on `/api/v1/forecast` and `/api/v1/explain` for fast response times.

### Phase 3: Multi-City Serving & Weekly Loop (Week 3)
- [ ] Verify all 5 locations (`chicago`, `san_francisco`, `uk_met`, `toronto`, `madagascar`) lazy-load within Render's 512 MB RAM budget.
- [ ] Finalize `.github/workflows/weekly-mlops-loop.yml` with Members 1 and 3 (ingest -> score -> drift check -> conditional retrain -> redeploy).

### Phase 4: Demo Readiness (Week 4)
- [ ] Run end-to-end integration checks and warm up the Render instance before the presentation to avoid cold-start delay.
