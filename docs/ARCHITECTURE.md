# System Architecture & Contracts

## 1. Design Principles

The codebase is organized around explicit module boundaries and typed schemas so all 5 team members can work in parallel with minimal merge conflicts.

1. **Country-Agnostic Adapter Pattern**: Each upstream source implements `BaseCrimeAdapter` and registers itself with `@register_adapter("<name>")`. Adding a new location does not require editing feature, training, XAI, serving, or monitoring code.
2. **Separated Runtime vs. Training Dependencies**: Keeping the API container lean improves cold-start latency, resource efficiency, and cloud portability across hosts (Render in Phase 1, migrating to Microsoft Azure Container Apps + Azure Container Registry in Phase 2+). `pyproject.toml` keeps serving dependencies lightweight (`fastapi`, `scikit-learn`, `scipy`, `pandas`, `joblib`) and puts heavier offline tooling (`mlflow`, `evidently`, `shap`, `xgboost`, `dvc`) in `[project.optional-dependencies].ml`. The production `Dockerfile` installs only runtime packages and lazy-loads city bundles on demand.
3. **No Training/Serving Skew**: Preprocessing (`StandardScaler`, `OneHotEncoder`) is bundled inside the serialized `scikit-learn` `Pipeline` (`model.pkl`) rather than re-implemented in FastAPI.
4. **Leak-Free Time-Series Validation**: `modeling/split.py` enforces chronological splits and rejects overlapping dates. `features/builder.py` completes missing `(area, crime_family, period)` grid cells before applying `.shift(1)` lags.
5. **Quantitative XAI Auditing**: Explanations are audited using the robustness, fidelity, and trust score framework from Ralinirina et al. (ICAI 2026, University of Fianarantsoa).

## 2. Shared Contracts (`src/crime_forecaster/core/contracts.py`)

Changes to shared schemas affect multiple components and require review from both the API/platform owner and affected downstream owners.

### Contract 1: Common Schema (`data/processed/<city>.parquet`)
| Column | Type | Constraint |
| :--- | :--- | :--- |
| `city` | `string` | Matches YAML key (`chicago`, `san_francisco`, `uk_met`, `toronto`, `madagascar`) |
| `area_id` | `string` | Non-empty administrative identifier (Community Area, Region, Neighbourhood) |
| `area_name` | `string` | Human-readable area label |
| `period_start` | `date` | ISO Monday (weekly) or 1st of month (monthly) |
| `time_step` | `string` | `"week"` or `"month"` |
| `crime_family` | `string` | Canonical family (`violent`, `property`, `vehicle`, `drugs`, `public_order`, or ACLED unrest families) |
| `incident_count` | `int` | `>= 0` reported incident count |

### Contract 2: City Config (`configs/cities/<city>.yaml`)
Validated via Pydantic `CityConfig` at startup and in CI. Defines the adapter, fields, cadence, reporting lag, category mapping CSV, map center, target scope, and ethical caveat.

### Contract 3: Model Artifact (`artifacts/models/<city>/`)
- `model.pkl`: serialized scikit-learn `Pipeline` accepting `ALL_FEATURE_COLUMNS`.
- `metadata.json`: split cutoffs, validation/test metrics (`mae`, `area_period_mae`, `poisson_deviance`, `top10_hit_rate`), and baseline metrics.
- Logged in MLflow with tags: `city`, `dvc_data_hash`, `is_baseline`, `model_name`.

### Contract 4: XAI Audit Payload (`XaiAuditScore`)
Implemented in `src/crime_forecaster/xai/audit.py`:
- **Robustness $R(x) \in [0, 1]$**:
  $$R(x) = 1 - \frac{1}{N} \sum_{i=1}^{N} D_{\text{JS}}\big(E(x) \,\|\, E(x + \delta_i)\big), \quad \delta_i \sim \mathcal{N}(0, \sigma^2 \operatorname{diag}(s^2))$$
  Includes epsilon smoothing on $|E(x)|$ to avoid `NaN` divergence when attributions are all zeros or constant.
- **Fidelity $F(x) \in [0, 1]$**:
  Top-$k$ feature ablation replacing important features with training means across multiple $k$ values.
- **Trust Score $T(x)$**:
  $$T(x) = \alpha R(x) + \beta F(x), \quad \alpha = \beta = 0.5$$

### Contract 5: OpenAPI v1 Endpoints (`src/crime_forecaster/api/schemas.py`)
- `GET /health`: health status and `X-Process-Time-Ms` latency header
- `GET /api/v1/cities`: configured locations, scopes, and caveats
- `GET /api/v1/forecast?city=chicago&crime_family=all`: area forecasts with 95% Poisson uncertainty bounds plus horizon metadata (`data_through_period`, `forecast_horizon_steps`, `weather_source`)
- `GET /api/v1/hotspots?city=chicago&top=10`: top-$k$ highest-count areas
- `GET /api/v1/explain?city=chicago&area_id=1&crime_family=property`: local attributions and XAI audit score
- `GET /api/v1/monitoring/{city}`: feature drift share, live MAE vs. reference MAE, and retrain trigger state

#### Recursive Multi-Step Serving & Weather Inputs
When upstream reporting lag places the latest mature snapshot behind the current ISO week or month, `ForecastService` constructs strictly causal next-period features (`build_next_period_features`) and rolls forward recursively up to a lag-aware cap: `max(base_cap, ceil(reporting_lag_days / period_days) + buffer)` (using `forecasting.max_weekly_roll_forward_steps: 4` with a 4-week buffer, or `max_monthly_roll_forward_steps: 2` with a 2-month buffer in `configs/pipeline.yaml`). This lets quarterly-lag datasets (such as Toronto's 90-day ArcGIS cadence) still target the current week using real calendar/holiday features, year-ago `lag_52`, and live weather forecasts, while uncertainty bounds scale by $\sqrt{h}$ for horizon $h$. If a dataset falls genuinely stale beyond its expected lag plus buffer, serving falls back to $h = 1$ past the latest published period instead of extrapolating indefinitely.

Future weather inputs follow a three-tier fallback chain:
1. `observed`: matching period from `<city>_weather.parquet`.
2. `open_meteo_forecast`: short-timeout Open-Meteo Forecast API lookup (cached per city per day, disabled via `ENABLE_LIVE_WEATHER_FORECAST=false`).
3. `seasonal_climatology`: historical city mean for the matching ISO week (or calendar month fallback).

> **Caveat & Future Consideration (Long-Lag Publishing Cadences):** Bridging multi-month reporting lags (such as 90-day quarterly open-data releases) via multi-step weekly recursion compounds short-term lag error as $h$ grows. Today this is mitigated through bounded Poisson gradient-boosted trees, real year-ago `lag_52`, exact calendar/holiday features, live forecast weather, and $\sqrt{h}$ prediction-interval widening, with the horizon transparently surfaced in API responses and the UI. As a general rule for future iterations across any long-lag jurisdiction, consider **cadence-matched granularity** (e.g., adding a `quarter` / 3-month `TimeStep` for quarterly-published datasets) so $h = 1$ directly forecasts the active release window without multi-week recursion—falling back to a short 1-step recursive bridge only during the rollover gap before the next release is published. Note the tradeoff: coarser buckets sharply reduce historical time steps (~23 quarters vs. ~300 weeks over 2021–2026), so such models require stronger regularization (or direct multi-horizon lag offsets if keeping weekly resolution).

## 3. Weekly MLOps Loop (Stage 9 -> Stage 1)

```mermaid
sequenceDiagram
    participant GH as GitHub Actions (Cron)
    participant D as Stage 1: Adapter + DVC
    participant M as Stage 9: Evidently + Trigger
    participant T as Stages 2-4: Train + MLflow
    participant R as Stages 7-8: Docker + Render

    GH->>D: Pull newly available incidents (respecting reporting lag)
    D->>D: Validate raw and canonical schema
    D->>M: Score previous week's logged forecasts against actuals
    M->>M: Compute Evidently drift share and live MAE ratio
    alt MAE ratio >= 1.15 OR Drift share >= 0.30
        M->>T: Retrain on updated DVC snapshot (--split-mode rolling)
        T->>T: Check baseline comparison and XAI Trust Score
        T->>R: Promote model.pkl -> rebuild Docker -> deploy ACA
    else Healthy (new data available)
        M->>GH: Open data-refresh PR (dvc.lock only, model.pkl unchanged)
    end
```

Online monitoring (`/api/v1/monitoring/{city}`) and the weekly MLOps loop compare season-matched year-over-year windows (`yoy_window_weeks: 12` / `yoy_window_months: 6`), exclude pure calendar-clock features (`month`, `period_sin`, `period_cos`, `has_public_holiday`), deduplicate city-level weather columns (`temp_mean_c`, `precip_sum_mm`) by `period_start` to avoid pseudo-replication across areas, and enforce a minimum KS effect-size floor (`min_ks_stat_threshold: 0.08`). Automated weekly retrains pass `--split-mode rolling` so models incorporate newly matured data while manual/benchmark runs retain fixed cutoffs from `configs/pipeline.yaml`.
