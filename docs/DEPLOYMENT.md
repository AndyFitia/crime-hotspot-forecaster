# Deployment Guide

## 1. Phased Deployment Architecture

The runtime container and static SPA are designed to stay portable across cloud hosts with zero changes to FastAPI routes, DVC artifact loading, or React code:

1. **Primary Cloud Platform — Microsoft Azure (Target Architecture):**
   - **Backend API:** Dockerized FastAPI service on **Azure Container Apps** (Consumption plan, scale-to-zero `0..1` replicas, managed HTTPS ingress on port `8000`) pulling images from **Azure Container Registry (ACR)** via a User-Assigned Managed Identity (`AcrPull`).
   - **Frontend SPA:** Static React + Vite + Leaflet build (`frontend/dist/`) hosted on **Azure Static Web Apps** (global edge CDN, Free tier, SPA routing and `Referrer-Policy` via `frontend/public/staticwebapp.config.json`).
   - **CI/CD:** Automated via `.github/workflows/cd-deploy.yml` using passwordless **GitHub Actions OIDC** (`azure/login@v2`) scoped strictly to the project resource group.

2. **Initial Baseline & Optional Fallback — Render + Vercel:**
   - Phase 1 launched on **Render** (`render.yaml`) + **Vercel** (`frontend/vercel.json`).
   - Both configurations remain intact so teams can stand up an alternative deployment or keep a hot standby alongside Azure whenever desired.

| Component | Primary (Microsoft Azure) | Initial Baseline / Optional Fallback |
| :--- | :--- | :--- |
| Container Registry | **Azure Container Registry (ACR)** (`Basic`, `--admin-enabled false`) | Built per deploy by Render |
| Backend Runtime | **Azure Container Apps** (`0.5 vCPU / 1.0 GiB`, `min-replicas 0`) | Render Docker Web Service (`render.yaml`) |
| Frontend Hosting | **Azure Static Web Apps** (Free tier, global CDN) | Vercel static SPA (`frontend/vercel.json`) |
| SPA Config & Headers | `frontend/public/staticwebapp.config.json` | `frontend/vercel.json` |
| Artifact Sync | Toggleable: image-bundled (`BUNDLE_DVC_OUTPUTS=true`) or runtime sync from `dvc.lock` | Startup sync from `dvc.lock` + Render env vars |
| Auth for CD | Passwordless Entra ID OIDC Federated Credential | `RENDER_DEPLOY_HOOK_URL` webhook secret |

---

## 2. Reproducible DVC Output Delivery (`dvc.lock` -> Runtime Sync or Image Bundle)

Processed datasets (`data/processed/*.parquet`) and trained models (`artifacts/models/<city>/model.pkl`) are versioned in DagsHub via DVC rather than committed to Git. `.dockerignore` keeps local workspace binaries out of ad-hoc Docker builds.

The same image supports two interchangeable delivery modes with zero Python code changes:

| Mode | Toggle | How Outputs Arrive | Best For |
| :--- | :--- | :--- | :--- |
| **Runtime Sync (Default)** | `BUNDLE_DVC_OUTPUTS=false` | Downloaded from DagsHub at container startup when missing | Local builds, PR smoke tests, hosts without build-time secrets |
| **Image-Bundled** | `BUNDLE_DVC_OUTPUTS=true` | Fetched and MD5-verified during `docker build` via BuildKit secrets | Fast cold starts on scale-to-zero hosts and zero runtime dependency on DagsHub |

In both modes, when `AUTO_FETCH_ARTIFACTS=true`, the FastAPI `lifespan` hook runs `sync_dvc_artifacts()`:
1. Reads `dvc.lock` and selects runtime outputs (`data/processed/*.parquet` and `artifacts/models/**/*.pkl`).
2. Compares local MD5 hashes against `dvc.lock` **first** — when outputs were bundled into the image, every file returns `"cached"` in milliseconds with zero network calls (even if no remote URL is configured).
3. For any missing or outdated file, resolves `.dvc/config` (`url = https://dagshub.com/<dagshub-username>/crime-hotspot-forecaster.dvc`, unless overridden by `DVC_REMOTE_URL`) and downloads `<remote>/files/md5/<prefix>/<rest>` using HTTP Basic Auth (`DVC_USERNAME` / `DVC_PASSWORD`, or falling back to `MLFLOW_TRACKING_USERNAME` / `MLFLOW_TRACKING_PASSWORD`).
4. Verifies the downloaded payload MD5 digest and writes each file atomically via a temporary file.

When `BUNDLE_DVC_OUTPUTS=true`, the `Dockerfile` mounts `dvc_username` and `dvc_password` as ephemeral Docker BuildKit secrets (`/run/secrets/...`) and executes `python -m crime_forecaster.core.artifacts --strict`. BuildKit secrets are never written to image layers or visible in `docker history`. The `--strict` flag exits with code `1` if any `dvc.lock` runtime output cannot be verified or downloaded.

If runtime sync fails (for example in offline local development or PR Docker smoke tests where `BUNDLE_DVC_OUTPUTS=false`), startup logs a warning and falls back gracefully to synthetic baseline data (`is_demo_fallback: true`) instead of crashing.

Test artifact sync manually:

```bash
AUTO_FETCH_ARTIFACTS=true uv run python -m crime_forecaster.core.artifacts
```

Build an image with bundled DVC outputs locally (optional):

```bash
DOCKER_BUILDKIT=1 docker build \
  --build-arg BUNDLE_DVC_OUTPUTS=true \
  --secret id=dvc_username,env=DVC_USERNAME \
  --secret id=dvc_password,env=DVC_PASSWORD \
  -t crime-hotspot-api:bundled .
```

---

## 3. Primary Cloud Deployment: Microsoft Azure (ACR + ACA + SWA)

### 3.1 Resource Hierarchy & Region Selection

```text
Subscription
 └─ Resource Group (<rg-name>, e.g. francecentral)
     ├─ Azure Container Registry (<acr-name>, Basic SKU)
     ├─ User-Assigned Managed Identity (<identity-name>, AcrPull on ACR)
     ├─ Container Apps Environment (<cae-name>, Consumption + Log Analytics)
     │   └─ Container App (<aca-name>, port 8000, min=0, max=1)
     └─ Azure Static Web App (<swa-name>, Free tier, control plane e.g. westus2 / westeurope)
```

Azure Static Web Apps exposes its management control plane in a subset of regions (`westus2`, `centralus`, `eastus2`, `westeurope`, `eastasia`), while serving static bundles from Microsoft's global edge CDN. End users fetch static assets from the nearest edge node and call the Container App API directly over HTTPS.

Check active subscription and allowed regions before provisioning:

```bash
az login
az account show --output table
az policy assignment list --query "[].{name:displayName, params:parameters.listOfAllowedLocations.value}" -o json
```

### 3.2 Register Providers, Resource Group, and ACR

```bash
RG_NAME="<rg-name>"                 # e.g. rg-crime-hotspot-forecaster
LOCATION="francecentral"
ACR_NAME="<acr-name>"               # globally unique, lowercase alphanumeric only

az provider register --namespace Microsoft.ContainerRegistry
az provider register --namespace Microsoft.App
az provider register --namespace Microsoft.OperationalInsights
az provider register --namespace Microsoft.Web

az group create --name "$RG_NAME" --location "$LOCATION"

# Disable static admin passwords; use Managed Identity + RBAC AcrPull instead
az acr create \
  --resource-group "$RG_NAME" \
  --name "$ACR_NAME" \
  --sku Basic \
  --admin-enabled false \
  --location "$LOCATION"

# Authenticate Docker with a short-lived ACR token, build, and push initial image
az acr login --name "$ACR_NAME"
docker build -t "${ACR_NAME}.azurecr.io/crime-hotspot-api:v1" .
docker push "${ACR_NAME}.azurecr.io/crime-hotspot-api:v1"
az acr repository show-tags --name "$ACR_NAME" --repository crime-hotspot-api --output table
```

> On Linux, ensure your user belongs to the `docker` group (`sudo usermod -aG docker "$USER" && newgrp docker`) before running `az acr login`.

### 3.3 Managed Identity, Container Apps Environment, and Container App

```bash
az extension add --name containerapp --upgrade

IDENTITY_NAME="id-crime-hotspot-api"
CAE_NAME="cae-crime-hotspot-forecaster"
ACA_NAME="ca-crime-hotspot-api"

az identity create --name "$IDENTITY_NAME" --resource-group "$RG_NAME" --location "$LOCATION"
IDENTITY_ID="$(az identity show -g "$RG_NAME" -n "$IDENTITY_NAME" --query id -o tsv)"
IDENTITY_PRINCIPAL_ID="$(az identity show -g "$RG_NAME" -n "$IDENTITY_NAME" --query principalId -o tsv)"
ACR_ID="$(az acr show -g "$RG_NAME" -n "$ACR_NAME" --query id -o tsv)"

az role assignment create \
  --assignee-object-id "$IDENTITY_PRINCIPAL_ID" \
  --assignee-principal-type ServicePrincipal \
  --role AcrPull \
  --scope "$ACR_ID"

az containerapp env create \
  --name "$CAE_NAME" \
  --resource-group "$RG_NAME" \
  --location "$LOCATION" \
  --environment-mode WorkloadProfiles

# Newer containerapp CLI preview releases may default to Express mode, which
# does not support custom domains (ExpressCustomDomainsNotSupported).
# WorkloadProfiles keeps the same Consumption scale-to-zero profile while
# enabling custom domains and free managed TLS.

# Provide DagsHub credentials via shell prompts (never hardcode in files)
DVC_USER="<dagshub-username>"
read -s -p "DagsHub token: " DVC_PASS && echo ""

az containerapp create \
  --name "$ACA_NAME" \
  --resource-group "$RG_NAME" \
  --environment "$CAE_NAME" \
  --image "${ACR_NAME}.azurecr.io/crime-hotspot-api:v1" \
  --user-assigned "$IDENTITY_ID" \
  --registry-server "${ACR_NAME}.azurecr.io" \
  --registry-identity "$IDENTITY_ID" \
  --ingress external \
  --target-port 8000 \
  --cpu 0.5 \
  --memory 1.0Gi \
  --min-replicas 0 \
  --max-replicas 1 \
  --secrets "dvc-username=$DVC_USER" "dvc-password=$DVC_PASS" \
  --env-vars \
    APP_ENV=production \
    LOG_LEVEL=INFO \
    AUTO_FETCH_ARTIFACTS=true \
    MLFLOW_TRACKING_URI=https://dagshub.com/<dagshub-username>/crime-hotspot-forecaster.mlflow \
    DVC_USERNAME=secretref:dvc-username \
    DVC_PASSWORD=secretref:dvc-password \
    "CORS_ORIGINS=http://localhost:5173,https://<app-domain>" \
    'CORS_ORIGIN_REGEX=^https://.*\.(azurestaticapps\.net|vercel\.app)$'

unset DVC_PASS
```

Verify the live Azure API:

```bash
ACA_FQDN="$(az containerapp show -g "$RG_NAME" -n "$ACA_NAME" --query properties.configuration.ingress.fqdn -o tsv)"
curl -fsS "https://${ACA_FQDN}/health" && echo ""
curl -fsS "https://${ACA_FQDN}/ready" && echo ""
curl -fsS "https://${ACA_FQDN}/api/v1/forecast?city=chicago" | python3 -m json.tool | head -n 20
```

Confirm `"is_demo_fallback": false` and the winning trained model name (e.g. `"hist_gradient_boosting_poisson"`).

### 3.4 Azure Static Web Apps (Frontend SPA)

`frontend/public/staticwebapp.config.json` is automatically copied into `frontend/dist/` during `npm run build` and configures:
- **`navigationFallback`:** Rewrites SPA client routes to `/index.html` while excluding `/assets/*`, `/data/*`, and `/favicon.svg`.
- **`globalHeaders.Referrer-Policy`:** Sends `strict-origin-when-cross-origin` so third-party map tile providers receive the site origin in `Referer` headers.

Create the Free-tier Static Web App standalone (avoiding auto-generated commits against protected `main`) and deploy:

```bash
SWA_NAME="swa-crime-hotspot-ui"
SWA_LOCATION="westus2"              # Or another SWA control-plane region allowed by policy

az staticwebapp create \
  --name "$SWA_NAME" \
  --resource-group "$RG_NAME" \
  --location "$SWA_LOCATION" \
  --sku Free

SWA_HOST="$(az staticwebapp show -g "$RG_NAME" -n "$SWA_NAME" --query defaultHostname -o tsv)"
SWA_TOKEN="$(az staticwebapp secrets list -g "$RG_NAME" -n "$SWA_NAME" --query properties.apiKey -o tsv)"

cd frontend
VITE_API_BASE_URL="https://${ACA_FQDN}" npm run build
npx --yes @azure/static-web-apps-cli deploy ./dist \
  --deployment-token "$SWA_TOKEN" \
  --env production
cd ..
unset SWA_TOKEN
echo "Frontend live at: https://${SWA_HOST}"
```

### 3.5 Passwordless GitHub Actions OIDC CI/CD

`.github/workflows/cd-deploy.yml` runs a Docker smoke test on every PR and push to `main` (using Docker Buildx GitHub Actions layer caching, `type=gha`, to keep Python dependency layers warm across runs), then deploys automatically to ACR, Azure Container Apps, and Azure Static Web Apps using OpenID Connect (OIDC) without storing static Azure passwords in GitHub.

> **Path-based CD gating:** A `detect-changes` job inspects changed paths so backend changes (`src/`, `configs/`, `artifacts/models/`, `dvc.lock`, `.dvc/config`, `Dockerfile`, `.dockerignore`, `pyproject.toml`, `uv.lock`, `render.yaml`) build and deploy only ACR + Azure Container Apps, frontend changes (`frontend/`) deploy only Azure Static Web Apps, and docs-only commits skip both deploys. Manual `workflow_dispatch` runs let you target `all`, `backend`, or `frontend` explicitly.

Create the Entra ID App Registration, Service Principal, least-privilege RBAC assignments, and Federated Credential:

```bash
APP_ID="$(az ad app create --display-name "sp-github-crime-hotspot-cd" --query appId -o tsv)"
az ad sp create --id "$APP_ID"
SP_OBJECT_ID="$(az ad sp show --id "$APP_ID" --query id -o tsv)"
SUBSCRIPTION_ID="$(az account show --query id -o tsv)"
TENANT_ID="$(az account show --query tenantId -o tsv)"
RG_ID="$(az group show -n "$RG_NAME" --query id -o tsv)"
ACR_ID="$(az acr show -g "$RG_NAME" -n "$ACR_NAME" --query id -o tsv)"

az role assignment create \
  --assignee-object-id "$SP_OBJECT_ID" \
  --assignee-principal-type ServicePrincipal \
  --role Contributor \
  --scope "$RG_ID"

az role assignment create \
  --assignee-object-id "$SP_OBJECT_ID" \
  --assignee-principal-type ServicePrincipal \
  --role AcrPush \
  --scope "$ACR_ID"

az ad app federated-credential create \
  --id "$APP_ID" \
  --parameters '{
    "name": "github-main-deploy",
    "issuer": "https://token.actions.githubusercontent.com",
    "subject": "repo:<github-owner>/<repo>:ref:refs/heads/main",
    "description": "Allow GitHub Actions on main to deploy to Azure",
    "audiences": ["api://AzureADTokenExchange"]
  }'
```

> Newer GitHub repositories include immutable numeric IDs in the OIDC `subject` claim (for example `repo:<github-owner>@<owner-id>/<repo>@<repo-id>:ref:refs/heads/main`). If `azure/login@v2` rejects the claim with `AADSTS700213`, copy the exact `subject claim` printed in the workflow log and update it with `az ad app federated-credential update --id "$APP_ID" --federated-credential-id "github-main-deploy" --parameters ...`.

Configure these values under **GitHub -> Settings -> Secrets and variables -> Actions**:

**Repository secrets:**

| Name | Value |
| :--- | :--- |
| `AZURE_CLIENT_ID` | `$APP_ID` from `az ad app create` |
| `AZURE_TENANT_ID` | `$TENANT_ID` from `az account show` |
| `AZURE_SUBSCRIPTION_ID` | `$SUBSCRIPTION_ID` from `az account show` |
| `AZURE_STATIC_WEB_APPS_API_TOKEN` | Deployment key from `az staticwebapp secrets list` |
| `DVC_USERNAME` | *(Optional)* DagsHub username mounted as a BuildKit secret when `BUNDLE_DVC_OUTPUTS=true` |
| `DVC_PASSWORD` | *(Optional)* DagsHub access token mounted as a BuildKit secret when `BUNDLE_DVC_OUTPUTS=true` |
| `RENDER_DEPLOY_HOOK_URL` | *(Optional)* Keep only if triggering the Render fallback on `main` pushes |

**Repository variables:**

| Name | Example Value |
| :--- | :--- |
| `AZURE_RESOURCE_GROUP` | `rg-crime-hotspot-forecaster` |
| `AZURE_ACR_NAME` | `<acr-name>` |
| `AZURE_ACA_NAME` | `ca-crime-hotspot-api` |
| `BUNDLE_DVC_OUTPUTS` | `true` to bundle verified `dvc.lock` Parquet/model outputs at build time; `false` (or unset) for runtime sync |
| `VITE_API_BASE_URL` | `https://<api-domain>` (or default `https://${ACA_FQDN}`) |
| `APP_PUBLIC_URL` | `https://<app-domain>` (clickable URL for the `production` GitHub Deployment environment on `deploy-azure-frontend`) |

### 3.6 Custom Domains, Managed TLS & Operational Controls

#### Custom Domains (`CNAME` + Free Managed TLS)
Always point subdomains to Azure's managed hostname via `CNAME` rather than raw IP addresses:
- **Backend API (`<api-domain>`):**
  1. Create a `CNAME` record pointing `<api-domain>` to `$ACA_FQDN`.
  2. Create a `TXT` record `asuid.<api-domain>` set to the Container App's `customDomainVerificationId`.
  3. Bind the hostname and enable an Azure-managed TLS certificate in the Portal or via `az containerapp hostname add` + `az containerapp hostname bind --validation-method CNAME`.
- **Frontend SPA (`<app-domain>`):**
  1. Create a `CNAME` record pointing `<app-domain>` to `$SWA_HOST`.
  2. Add `<app-domain>` under **Static Web App -> Custom domains** (issues and auto-renews a free managed certificate).
  3. Update `CORS_ORIGINS` on the Container App and `VITE_API_BASE_URL` in GitHub Repository Variables to match `https://<app-domain>` and `https://<api-domain>`.

*(OpenStreetMap volunteer tile servers may block shared default PaaS domains such as `*.azurestaticapps.net`; binding a custom domain alongside `Referrer-Policy: strict-origin-when-cross-origin` resolves tile loading cleanly.)*

#### Scaling, Shutdown, Teardown & Optional GHCR Switch

```bash
# Pre-demo warm-up (avoids cold starts during live presentations)
az containerapp update -g "$RG_NAME" -n "$ACA_NAME" --min-replicas 1 --max-replicas 1

# Return to scale-to-zero after demo
az containerapp update -g "$RG_NAME" -n "$ACA_NAME" --min-replicas 0 --max-replicas 1

# Pause container manually
az containerapp revision deactivate -g "$RG_NAME" -n "$ACA_NAME" --revision "<revision-name>"

# Complete teardown (removes every Azure resource in the project cleanly)
az group delete --name "$RG_NAME" --yes --no-wait
```

To eliminate ACR hosting costs after initial testing, images can be pushed to GitHub Container Registry (`ghcr.io/<github-owner>/<repo>:tag`) instead of ACR, and the Container App registry configuration can be switched to `ghcr.io` before deleting the ACR resource.

---

## 4. Initial Baseline & Optional Fallback: Render + Vercel

### 4.1 Render Backend (`render.yaml`)

Render uses `render.yaml` (`autoDeploy: false`) so deployments run only after `.github/workflows/cd-deploy.yml` completes CI and container smoke tests. Secret and origin-specific variables use `sync: false` so Blueprint updates never overwrite dashboard values:

| Variable | Description | Example |
| :--- | :--- | :--- |
| `DVC_USERNAME` | DagsHub username with read access to DVC storage | `<dagshub-username>` |
| `DVC_PASSWORD` | DagsHub personal access token | `<dagshub-token>` |
| `CORS_ORIGINS` | Comma-separated allowed frontend origins | `http://localhost:5173,https://<app>.vercel.app` |
| `CORS_ORIGIN_REGEX` | Optional regex for preview deployments | `^https://.*\.vercel\.app$` |

Verify after deploy:

```bash
curl -fsS https://<your-render-service>.onrender.com/health
curl -fsS https://<your-render-service>.onrender.com/ready
curl -fsS "https://<your-render-service>.onrender.com/api/v1/forecast?city=chicago" | python3 -m json.tool | head -n 20
```

### 4.2 Vercel Frontend (`frontend/vercel.json`)

Deploy `frontend/` as a standalone static SPA on Vercel:
- **Root Directory:** `frontend`
- **Framework Preset:** `Vite`
- **Build Command:** `npm run build`
- **Output Directory:** `dist`
- **Environment Variable:** `VITE_API_BASE_URL=https://<your-render-service>.onrender.com`

`frontend/vercel.json` configures client-side SPA rewrites to `/index.html`. After the initial deploy, add the Vercel origin to `CORS_ORIGINS` on the backend service.
