# Chapter 01: Python Tooling, Environments, Types & Configs

If you are used to compiled languages or single-file scripts, Python project structure can look noisy at first (`pyproject.toml`, `uv.lock`, `.venv`, Pydantic, `src/` layout). Each piece solves one concrete engineering problem.

---

## 1. Virtual Environments (`.venv/`) and `uv`

In C++ or Java, project libraries live inside a local build directory per project. By default, Python installs libraries globally across your whole OS—so if Project A needs `pandas 1.5` and Project B needs `pandas 2.3`, one breaks the other.

A **virtual environment** (`.venv/` inside the repo) fixes this by giving the project its own isolated Python interpreter and package folder.

- **`uv`** is a fast package and environment manager (written in Rust) that replaces older `pip` + `venv` + `pip-tools` workflows.
- You rarely need to "activate" `.venv/` manually. Running `uv run <command>` automatically executes inside `.venv/`:
  ```bash
  uv run pytest                 # Runs pytest from .venv/bin/pytest
  uv run python --version       # Runs .venv's Python interpreter
  ```

---

## 2. Dissecting `pyproject.toml` and `uv.lock`

`pyproject.toml` is the single configuration manifest for the repository (comparable to `CMakeLists.txt` + `package.json`).

### A. Split Dependency Groups (Critical for 512 MB RAM Hosting)

Look at `[project]` in `pyproject.toml`:

1. **`dependencies` (Core Runtime):** Only libraries needed to serve forecasts over HTTP (`fastapi`, `uvicorn`, `pydantic`, `pandas`, `scikit-learn`, `scipy`, `joblib`, `httpx`, `holidays`).
2. **`[project.optional-dependencies].ml`:** Heavy offline libraries (`xgboost`, `mlflow`, `shap`, `evidently`, `dvc`, `pandera`).
3. **`[project.optional-dependencies].dev`:** Developer quality tools (`pytest`, `pytest-cov`, `ruff`, `mypy`, `pre-commit`).

**Why split them?**
Render's free tier gives the live API container only **512 MB RAM**. Installing `mlflow`, `evidently`, and `shap` inside the serving container would bloat image size and memory without being needed at HTTP inference time.

- For API work, frontend integration, or CI: `make setup` runs `uv sync --extra dev` (fast, light).
- For training models, running `dvc`, notebooks, or generating Evidently reports: `make setup-ml` runs `uv sync --extra ml --extra dev`.
- Inside `Dockerfile`: `uv sync --frozen --no-dev --no-editable` installs **only** core runtime dependencies.

### B. `uv.lock`

`pyproject.toml` specifies version ranges (e.g. `scikit-learn>=1.5.2,<1.7.0`). `uv.lock` records the **exact** resolved versions and cryptographic hashes of all ~60+ transitive packages. Committing `uv.lock` to Git guarantees every teammate's laptop, GitHub Actions, and Docker run identical library versions.

### C. CLI Entrypoints (`[project.scripts]`) and `src/` Layout

```toml
[project.scripts]
crime-ingest = "crime_forecaster.data.cli:main"
crime-train = "crime_forecaster.modeling.train:main"

[tool.hatch.build.targets.wheel]
packages = ["src/crime_forecaster"]
```

- Putting Python code inside `src/crime_forecaster/` (instead of the repo root) ensures tests import the properly installed package rather than accidentally importing relative files from the current working directory.
- `[project.scripts]` turns two Python `main()` functions into real terminal commands (`uv run crime-ingest ...`, `uv run crime-train ...`).

---

## 3. Root Helper Files

| File | Purpose |
| :--- | :--- |
| **`Makefile`** | Short aliases for everyday commands (`make setup`, `make lint`, `make typecheck`, `make test`, `make run-api`). Run `make help` to list all targets. |
| **`.env.example` / `.env`** | `.env.example` documents every environment variable safely in Git. Copy it to `.env` locally for your personal tokens (`SOCRATA_APP_TOKEN`, `ACLED_API_KEY`); `.env` is git-ignored. |
| **`.gitignore`** | Stops `.venv/`, `node_modules/`, `.env`, `.coverage`, `data/raw/*`, `data/processed/*.parquet`, and `artifacts/models/**/*.pkl` from entering Git while keeping tiny `.dvc` pointers and `metadata.json`. |
| **`.dockerignore`** | Excludes `.git`, `.venv`, `tests/`, `docs/`, `notebooks/`, `scripts/`, `frontend/`, and `*.md` (except `!README.md`, required by `hatchling` during `uv sync`) so Docker builds stay tiny and fast. |

---

## 4. Inside `src/crime_forecaster/core/`

`core/` is the shared foundation imported by every other module (`data`, `features`, `modeling`, `xai`, `monitoring`, `api`). It imports **none** of them—avoiding circular dependencies.

### A. Custom Exceptions (`core/exceptions.py`)

Instead of throwing generic `ValueError` everywhere, `exceptions.py` defines a hierarchy inheriting from `CrimeForecasterError(Exception)`:

- `CityNotFoundError`: raised when `?city=unknown` is requested; FastAPI catches it in `api/main.py` and maps it to HTTP `404`.
- `AdapterNotFoundError`: raised when a city YAML specifies an unregistered adapter name.
- `SchemaDriftError`: raised loudly if an upstream portal drops/renames expected columns or if forbidden PII columns appear.
- `DataLeakageError`: raised if temporal split cutoffs overlap or are inverted.
- `ModelNotFoundError`: mapped to HTTP `503` if a required model artifact cannot be loaded.

### B. Container-Friendly Logging (`core/logging.py`)

`configure_logging()` configures Python's standard `logging` module with ISO timestamps and `stream=sys.stdout`. Writing logs to `stdout` (rather than local `.log` files) is standard container practice because Docker, Render, and AWS CloudWatch automatically capture `stdout`.

### C. Runtime-Checked Contracts (`core/contracts.py`)

Because Python does not enforce struct field types at compile time, we use **Pydantic `BaseModel`** classes. Think of a `BaseModel` as a strongly-typed struct that **validates types and constraints at runtime** and converts cleanly to/from JSON:

- **`TimeStep` & `TargetScope` (`StrEnum`):** Fixed string enums (`"week"`, `"month"`, `"reported_crime"`, `"unrest_and_political_violence"`).
- **`CanonicalCrimeRecord`:** Validates one row of the Common Schema (`incident_count: int = Field(..., ge=0)` rejects negative counts; `@field_validator("crime_family")` rejects any family outside `CANONICAL_CRIME_FAMILIES`).
- **`CityConfig`:** Exact schema every YAML in `configs/cities/` must satisfy.
- **`AreaForecast`**, **`FeatureContribution`**, **`XaiAuditScore`**, **`MonitoringStatus`**: Typed payloads shared between backend logic, FastAPI OpenAPI responses, and TypeScript types in `frontend/src/types/api.ts`.

### D. Environment & Config Loader (`core/config.py`)

- **`_default_project_root()`:** Checks if `configs/` exists in the current directory (`Path.cwd()`); otherwise walks up from `__file__` (`parents[3]`). That way both local editable runs and containerized installs find `configs/` reliably.
- **`Settings(BaseSettings)`:** Reads environment variables first (e.g. `CORS_ORIGINS`, `MLFLOW_TRACKING_URI`, `CONFIGS_DIR`), falls back to `.env`, and finally falls back to defaults. `@lru_cache(maxsize=1)` on `get_settings()` caches a single shared instance in memory (singleton pattern).
- **`load_city_configs()`:** Scans `configs/cities/*.yaml`, parses each file with `yaml.safe_load()`, validates it through `CityConfig.model_validate(raw)`, and keeps `enabled: true` cities. Any typo in a city YAML fails fast on startup with an exact field error.

---

## 5. How `configs/` Makes the Pipeline Country-Agnostic

Adding a new city does **not** require `if city == ...` branches in modeling, XAI, API, or monitoring code:

- **`configs/cities/*.yaml`** (e.g., `chicago.yaml`, `madagascar.yaml`): Declares the `adapter` (`socrata`, `uk_police`, `toronto`, `acled`), raw field names (`community_area`, `date`, `primary_type`), `time_step` (`week` vs `month`), `reporting_lag_days` (`7` for Chicago), `country_code` (used by Python's `holidays` library), map center coordinates, `target_scope`, and `ethical_caveat`.
- **`configs/maps/*.csv`**: Maps raw agency labels (`THEFT`, `BATTERY`) into unified families (`property`, `violent`) and numeric area codes (`32`) into readable names (`Loop`).
- **`configs/pipeline.yaml`**: Stores global cutoffs (`train_end: "2024-12-31"`, `val_end: "2025-12-31"`), feature lags, ICAI 2026 XAI audit parameters (`perturbation_sigma: 0.1`, `n_perturbations: 30`), and monitoring retrain thresholds (`mae_degradation_ratio_threshold: 1.15`, `drift_share_threshold: 0.30`).

---

## 6. Code Quality Tools (`ruff`, `mypy`, `pytest`)

| Tool | Command | What It Checks |
| :--- | :--- | :--- |
| **`ruff`** | `make lint` / `make format` | Consistent formatting (100-char lines), sorted imports, unused variables, loop closure bugs (`B023`), Python 3.11+ idioms. |
| **`mypy`** | `make typecheck` | Verifies every function signature (`disallow_untyped_defs = true`) and return type across `src/` without running the code. |
| **`pytest`** | `make test` / `make test-cov` | Runs offline unit & FastAPI integration tests (`tests/`). `--cov` generates a temporary `.coverage` file (git-ignored) and prints per-file line coverage. |

### Quick Hands-On Check (2 Minutes)
Run these commands from the repo root to see all three quality gates in action:

```bash
uv run ruff check src tests
uv run mypy src
uv run pytest
```
