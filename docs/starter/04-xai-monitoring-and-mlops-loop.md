# Chapter 04: Explainability (ICAI 2026), Drift Monitoring, Serving & CI/CD

A trained `model.pkl` in a folder is only Stage 4 of the 9-stage MLOps loop. Stages 5–9 turn that file into an explainable, monitored, deployable service.

---

## 1. Explainability (XAI) and the ICAI 2026 Audit (`src/crime_forecaster/xai/`)

### A. How Local Feature Attributions Work

For a single prediction (e.g., `Loop / property -> 42.0 incidents`), local explainability breaks the forecast into additive contributions relative to an average baseline prediction:

$$\text{Baseline average } (35.0) + \underbrace{\text{lag\_1}: +4.8}_{\text{pushed up}} + \underbrace{\text{rolling\_mean\_4}: +3.1}_{\text{pushed up}} + \underbrace{\text{period\_sin}: -1.2}_{\text{winter dip}} + \dots = 42.0$$

- In `xai/explainer.py`, the live API uses **single-feature leave-one-out occlusion** (replacing each feature with its training mean and measuring `base_pred - perturbed_pred`) so inference fits cleanly inside Render's 512 MB RAM without loading heavy explanation graphs.
- Offline XAI benchmarks pair this with **TreeSHAP** (exact game-theoretic Shapley values for tree ensembles) and **LIME** (local surrogate models).

### B. The ICAI 2026 Trust Certification Framework (`xai/audit.py`)

Standard XAI plots can be misleading—two nearly identical inputs can produce wildly different feature rankings (**instability**), or a feature highlighted as "important" might barely affect the model's output (**unfaithfulness**).

`src/crime_forecaster/xai/audit.py` implements the formal auditing protocol of **Ralinirina et al. (ICAI 2026, University of Fianarantsoa)**:

1. **Robustness $R(x) \in [0, 1]$ (`compute_robustness`):**
   - Adds small Gaussian noise $\delta_i \sim \mathcal{N}(0, \sigma^2 \operatorname{diag}(s^2))$ ($N = 30$ trials, $\sigma = 0.1 \times \text{feature std}$) to input $x$.
   - Converts $|E(x)|$ and $|E(x + \delta_i)|$ into probability distributions (`normalize_attribution_distribution`) and measures their **Jensen-Shannon divergence** $D_{\text{JS}}$:
     $$R(x) = 1 - \frac{1}{N} \sum_{i=1}^{N} D_{\text{JS}}\big(E(x) \,\|\, E(x + \delta_i)\big)$$
   - *Implementation detail:* If an explainer returns all zeros, raw probability normalization divides `0 / 0 = NaN` (an edge case noted in Section 4.3.2 of the paper). Adding $\epsilon = 10^{-12}$ smoothing guarantees $D_{\text{JS}}$ is always finite.
2. **Fidelity $F(x) \in [0, 1]$ (`compute_fidelity`):**
   - Ranks features by $|E(x)|$ descending, masks the top-$k$ features to their training averages across multiple $k$ levels (`1`, `d//4`, `d//2`, `d`), and measures how faithfully the model output responds to ablation.
3. **Unified Trust Score $T(x) \in [0, 1]$ (`compute_trust_score`):**
   $$T(x) = \alpha R(x) + \beta F(x), \quad \alpha = \beta = 0.5$$
   Explanations scoring $T(x) \ge 0.75$ (configured in `configs/pipeline.yaml`) are marked `certified = True` in `XaiAuditScore`.

---

## 2. Stage 9 Monitoring & Automated Retraining (`src/crime_forecaster/monitoring/`)

Once deployed, real-world distributions shift over time. Four distinct kinds of shift appear in crime data:

| Type | What Changed | Project Example | Expected System Response |
| :--- | :--- | :--- | :--- |
| **Gradual Data Drift** | Input/count levels shift slowly | Chicago 2024 -> 2025 (~10% fewer incidents) | Evidently flags drift -> trigger retrain |
| **Sudden Data Drift** | Abrupt structural shock | March 2020 COVID-19 lockdowns | Evidently flags immediate drift -> trigger retrain |
| **Schema Drift** | Column names or formats change | LAPD UCR -> NIBRS switch (Mar 2024) | Stage 1 validation (`SchemaDriftError`) fails loudly in CI |
| **Expected Seasonality** | Predictable annual cycle | Summer vs. Winter crime levels | Learned via `period_sin`/`period_cos`/`month`, not false alarms |

### How the Monitoring Loop Works in Code
1. **`PredictionStore` (`monitoring/store.py`):** Every call to `GET /api/v1/forecast` appends timestamped predictions (`area_id`, `predicted_count`, `model_version`, `period_start`) to `data/predictions/<city>_predictions.jsonl`.
2. **Post-hoc Accuracy (Respecting Reporting Lag):** Chicago excludes the most recent 7 days of reports (`reporting_lag_days: 7`), so live accuracy scoring joins logged predictions against actuals once the lag window closes.
3. **Drift Detection (`monitoring/drift.py`):** Runs two-sample **Kolmogorov-Smirnov (KS) tests** per numeric feature (`p < 0.05` marks a feature as drifted) to compute `drifted_feature_share`, and optionally exports an **Evidently AI** `DataDriftPreset` HTML report when `evidently` is installed.
4. **Retrain Decision (`monitoring/trigger.py`):** `evaluate_retrain_policy()` sets `should_retrain = True` whenever **either**:
   - `drifted_feature_share >= 0.30` (30%+ features drifted), **or**
   - `live_mae / reference_mae >= 1.15` (error degraded by 15%+).

---

## 3. FastAPI Serving, Docker & CI/CD (Stages 5–8)

### A. FastAPI & Multi-City Lazy Registry (`api/main.py`, `api/registry.py`, `api/routes/`)
- **`ForecastService` (`api/registry.py`):** Holds `_bundles: dict[str, CityRuntimeBundle]`. Instead of loading all 5 cities into RAM on startup, a city's `model.pkl` + `parquet` history is loaded **lazily** on its first request (or falls back to a tiny synthetic Poisson model if no trained `model.pkl` exists yet).
- **Middleware & Error Handling (`api/main.py`):**
  - Adds `CORSMiddleware` so the separate React frontend can call the API safely.
  - Injects `X-Process-Time-Ms` into every HTTP response header for latency tracking.
  - Maps `CityNotFoundError` -> HTTP `404` and `ModelNotFoundError` -> HTTP `503`.
- **Telemetry (`api/routes/health.py`):** `GET /health` reports `active_bundles` and live process RSS memory (`memory_rss_mb` read from `/proc/self/status`) to monitor Render's 512 MB ceiling; `GET /ready` acts as a container readiness probe.

### B. Multi-Stage Docker Build (`Dockerfile`)
A two-stage build keeps the production image minimal:
1. **`builder` stage:** Copies `uv`, `pyproject.toml`, `uv.lock`, `README.md`, and `src/`, then runs `uv sync --frozen --no-dev --no-editable` (installing only lean serving dependencies).
2. **`runtime` stage:** Starts from a clean `python:3.12-slim` image, creates a non-root `appuser`, copies only `.venv` and `configs/`, sets `CONFIGS_DIR`/`DATA_DIR`/`ARTIFACTS_DIR`, and exposes port `8000` with a `/health` `HEALTHCHECK`.

### C. GitHub Actions Automation (`.github/workflows/`)
- **`ci.yml` (`CI Quality Gates`):** Runs on every push/PR to `main`—Python (`ruff`, `mypy`, offline `pytest --cov`) and Frontend (`npm ci`, `tsc --noEmit`, `vite build`).
- **`cd-deploy.yml` (`CD Build and Deploy`):** Builds the Docker image, starts the container, polls `http://127.0.0.1:8000/health` up to 15 times, and—on pushes to `main`—triggers `RENDER_DEPLOY_HOOK_URL` (because `render.yaml` sets `autoDeploy: false`, Render only deploys code that has already passed Docker smoke tests).
- **`weekly-mlops-loop.yml`:** Scheduled Monday `06:00 UTC` cron job (aligned with Chicago's 7-day lag) designed to run Stage 9 -> Stage 1 evaluation and retraining.
