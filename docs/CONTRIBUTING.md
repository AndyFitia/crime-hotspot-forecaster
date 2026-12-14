# Contributing Guidelines

## 1. Branching & Pull Requests

- `main` should always remain deployable (protected branch, no direct pushes).
- Create feature branches from `main` using descriptive names:
  - `feat/m1-chicago-socrata-adapter`
  - `feat/m2-xgboost-poisson-training`
  - `feat/m3-icai2026-treeshap-audit`
  - `feat/m4-render-deploy-pipeline`
  - `feat/m5-chicago-geojson-choropleth`
- Use clear commit messages (e.g., `feat(data): add quarterly cached Chicago pull`, `fix(xai): handle zero-attribution vectors`).
- Keep PRs focused on a single task. Every PR must pass CI (`ruff`, `mypy`, `pytest`, frontend `npm run build`) and get 1 teammate approval before merging.

## 2. Data, Models & Secrets

- Do not commit raw datasets, large Parquet files, or `.pkl` artifacts to Git.
- Track datasets and model files with DVC (`dvc add data/processed/chicago.parquet` and commit only the `.dvc` pointer) and MLflow.
- Use small committed fixtures or `generate_synthetic_city_dataset()` for CI tests so tests run offline and quickly.
- Never commit `.env` files or API tokens (ACLED, Socrata, DagsHub). Use `.env` locally and GitHub Secrets in workflows.

## 3. Shared DagsHub Setup (DVC + MLflow)

DagsHub's free plan limits private repos to 2 collaborators, whereas public repos support unlimited collaborators with 20 GB DVC storage and hosted MLflow. Because our city crime datasets are open government data, we use a public DagsHub repo (keeping any license-restricted raw ACLED exports in a separate private remote if needed/).

```bash
# Initial remote configuration - This is already done in the repo.
dvc init
dvc remote add -d origin https://dagshub.com/<org-or-user>/crime-hotspot-forecaster.dvc
dvc remote modify origin --local auth basic
dvc remote modify origin --local user <dagshub-username>
dvc remote modify origin --local password <dagshub-token>
```

Once configured, teammates fetch versioned data with:
```bash
dvc pull
```

## 4. Local Checks Before Opening a PR

```bash
make format       # Format Python code with ruff
make lint         # Lint and format check
make typecheck    # Run mypy
make test         # Run pytest suite
```

For frontend changes:
```bash
cd frontend
npm run typecheck
npm run build
```
