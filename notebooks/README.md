# Exploratory Notebooks

This directory holds exploratory data analysis (EDA) notebooks for inspecting cleaned city datasets before modeling.

## Conventions

- **Naming:** `NN_topic_city.ipynb` (for example, `01_eda_chicago.ipynb`, `02_eda_san_francisco.ipynb`).
- **One-way dependency rule:** Notebooks may import from `crime_forecaster.*` (such as `validate_canonical_dataframe` and `build_features`). Production modules under `src/` must never import from `notebooks/`.
- **Clean Git diffs:** Always clear cell outputs before committing so embedded charts and interactive HTML do not bloat repository history:
  ```bash
  make strip-notebooks
  ```
- **Container isolation:** `notebooks/` is excluded from production Docker builds via `.dockerignore`, and plotting/Jupyter libraries live in the optional `eda` extra in `pyproject.toml`.

## Quickstart

```bash
make setup-eda
uvx dvc pull ingest_chicago
make lab
```
