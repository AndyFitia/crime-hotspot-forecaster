# Exploratory Notebooks

This directory holds exploratory data analysis (EDA) notebooks for inspecting cleaned city datasets before modeling.

## Conventions

- **Topic-based & parameterized (never duplicate per city):** Because every location shares the exact same Common Schema (`<city>.parquet`) and weather schema (`<city>_weather.parquet`), single-city EDA lives in one reusable notebook—[01_eda_city.ipynb](01_eda_city.ipynb). Change `CITY = "chicago"` in the top `parameters` cell to inspect any configured location (`chicago`, `san_francisco`, `toronto`, `uk_met`, `madagascar`). Add new numbered notebooks (`02_...`) only for distinct analysis topics (such as cross-city comparison).
- **One-way dependency rule:** Notebooks may import from `crime_forecaster.*` (such as `validate_canonical_dataframe` and `build_features`). Production modules under `src/` must never import from `notebooks/`.
- **Clean Git diffs:** Always clear cell outputs before committing so embedded charts and interactive HTML do not bloat repository history:
  ```bash
  make strip-notebooks
  ```
- **Container isolation:** `notebooks/` is excluded from production Docker builds via `.dockerignore`, and plotting/Jupyter libraries live in the optional `eda` extra in `pyproject.toml`.

## Quickstart

```bash
make setup-eda
uvx dvc pull ingest_chicago ingest_chicago_weather   # Or e.g. ingest_san_francisco ingest_san_francisco_weather
make lab
```

Inside `01_eda_city.ipynb`, set `CITY = "<city>"` in cell 1 and run all cells.
