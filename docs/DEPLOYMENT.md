# Deployment Guide

## 1. Phased Deployment Architecture

The system follows a two-stage cloud rollout designed for zero downtime and clean portability:

1. **Initial Production Baseline (Render + Vercel):**
   - **Backend API:** Dockerized FastAPI service hosted on Render (`render.yaml`), auto-deployed via `.github/workflows/cd-deploy.yml` (`RENDER_DEPLOY_HOOK_URL`) after CI and Docker smoke tests pass on `main`.
   - **Frontend SPA:** Static React + Vite + Leaflet bundle hosted on Vercel (`frontend/vercel.json`), communicating with the API over CORS (`VITE_API_BASE_URL`).
   - **Real Model Delivery:** At container startup, `crime_forecaster.core.artifacts` pulls MD5-verified Parquet and `.pkl` artifacts declared in `dvc.lock` from DagsHub so live endpoints serve trained artifacts (`is_demo_fallback: false`).

2. **Planned Cloud Migration (Microsoft Azure Container Apps + ACR):**
   - Once multi-city validation and automated monitoring mature, API hosting migrates from Render to **Microsoft Azure Container Apps** backed by **Azure Container Registry (ACR)** while keeping the Vercel frontend and the exact same Docker image, health probes, CORS configuration, and DVC runtime contract unchanged.

---

## 2. Reproducible DVC Model Delivery (`dvc.lock` -> Runtime Sync)

Processed datasets (`data/processed/*.parquet`) and trained models (`artifacts/models/<city>/model.pkl`) are versioned in DagsHub via DVC rather than committed to Git or baked into static Docker layers.

When `AUTO_FETCH_ARTIFACTS=true`, the FastAPI `lifespan` hook runs `sync_dvc_artifacts()`:
1. Reads `.dvc/config` (`url = https://dagshub.com/.../crime-hotspot-forecaster.dvc`) unless overridden by `DVC_REMOTE_URL`.
2. Parses `dvc.lock` and selects runtime outputs (`data/processed/*.parquet` and `artifacts/models/**/*.pkl`).
3. Compares local MD5 hashes against `dvc.lock` (skipping files already matching on disk).
4. Downloads missing/updated artifacts from `<remote>/files/md5/<prefix>/<rest>` using HTTP Basic Auth (`DVC_USERNAME` / `DVC_PASSWORD`, or falling back to `MLFLOW_TRACKING_USERNAME` / `MLFLOW_TRACKING_PASSWORD`).
5. Verifies the downloaded payload MD5 digest and writes each file atomically via a temporary file.

If the DVC remote is unreachable or credentials are omitted (for example in local development or offline CI Docker smoke tests), startup logs a warning and falls back gracefully to synthetic baseline data (`is_demo_fallback: true`) instead of crashing.

You can also test artifact sync manually:

```bash
AUTO_FETCH_ARTIFACTS=true uv run python -m crime_forecaster.core.artifacts
```

---

## 3. Render Backend Configuration

Render is configured via `render.yaml` (`autoDeploy: false` so deploys only run after `.github/workflows/cd-deploy.yml` finishes CI and container smoke tests).

### Required Dashboard Settings (Environment Tab)
In `render.yaml`, secret and origin-specific variables use `sync: false` so Blueprint updates never overwrite dashboard values:

| Variable | Description | Example |
| :--- | :--- | :--- |
| `DVC_USERNAME` | DagsHub username with read access to DVC storage | `<dagshub-username>` |
| `DVC_PASSWORD` | DagsHub personal access token | `<dagshub-token>` |
| `CORS_ORIGINS` | Comma-separated allowed frontend origins | `http://localhost:5173,https://<app>.vercel.app` |
| `CORS_ORIGIN_REGEX` | Optional regex for Vercel preview deployments | `^https://.*\.vercel\.app$` |

### Verification After Deploy

```bash
curl -fsS https://<your-render-service>.onrender.com/health
curl -fsS https://<your-render-service>.onrender.com/ready
curl -fsS "https://<your-render-service>.onrender.com/api/v1/forecast?city=chicago" | python -m json.tool | head -n 20
```

Confirm `"is_demo_fallback": false` and `"model_name": "hist_gradient_boosting_poisson"` in the `/api/v1/forecast` payload, and verify `/health` reports `"chicago"` in `active_bundles`.

---

## 4. Vercel Frontend Configuration

Deploy `frontend/` as a standalone static SPA on Vercel:

- **Root Directory:** `frontend`
- **Framework Preset:** `Vite`
- **Build Command:** `npm run build`
- **Output Directory:** `dist`
- **Environment Variable:** `VITE_API_BASE_URL=https://<your-render-service>.onrender.com`

`frontend/vercel.json` configures client-side SPA rewrites to `/index.html`. After Vercel finishes its initial deploy, copy the production domain into `CORS_ORIGINS` on Render and trigger a Render restart if needed.

---

## 5. Planned Migration to Microsoft Azure Container Apps + ACR

The runtime container is cloud-agnostic, so moving from Render to Microsoft Azure Container Apps requires no changes to FastAPI routes, DVC sync, or the Vercel frontend:

| Component | Initial Rollout (Render) | Target Azure Architecture |
| :--- | :--- | :--- |
| Container Image Registry | Built per CD run / Render Docker | **Azure Container Registry (ACR)** (`az acr build` / GitHub Actions push) |
| Compute Runtime | Render Docker Web Service | **Azure Container Apps** (managed Envoy HTTPS ingress, port `8000`) |
| Probes | `healthCheckPath: /health` | Liveness `/health`, Readiness `/ready` |
| Model & Data Artifacts | Startup sync via `dvc.lock` + DVC secrets | Startup sync via `dvc.lock` + Azure Container Apps secrets (`DVC_USERNAME`, `DVC_PASSWORD`) |
| Frontend & CORS | Vercel SPA + `CORS_ORIGINS` | Vercel SPA pointing `VITE_API_BASE_URL` to the Azure Container App FQDN |
| CD Pipeline | GitHub Actions -> `RENDER_DEPLOY_HOOK_URL` | GitHub Actions -> ACR push -> `az containerapp update` |
