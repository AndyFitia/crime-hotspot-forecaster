# Member 1: Data & Adapters (Stage 1)

## Scope
- **Pipeline Stage**: Stage 1 (Data Ingestion, Common Schema Validation, DVC Versioning)
- **Paths**: `src/crime_forecaster/data/`, `configs/cities/`, `configs/maps/`, `dvc.yaml`
- **Primary Reviewer**: Member 2 (Modeling)

## Contract
Every source adapter outputs the Common Schema (`src/crime_forecaster/core/contracts.py`) saved to `data/processed/<city>.parquet`:
`city | area_id | area_name | period_start | time_step | crime_family | incident_count`

Downstream modules (features, training, XAI, API, monitoring) only read this canonical format.

## Tasks by Phase

### Phase 1: Chicago End-to-End Baseline (Week 1)
- [ ] Add retry/backoff (429/5xx) and quarterly local caching (`data/raw/chicago/YYYY_Q#.parquet`) to `SocrataAdapter.fetch_raw` to avoid Chicago API timeouts.
- [ ] Map Chicago Community Area numeric IDs (`1..77`) to official community area names.
- [ ] Pull Chicago 2021-2026 data, validate via `validate_canonical_dataframe()`, version with `dvc add data/processed/chicago.parquet`, and push to DagsHub.
- [ ] Confirm teammates can run `dvc pull` and retrieve the exact Parquet snapshot.

### Phase 2: Weather Enrichment & LA Schema Drift Test (Week 2)
- [ ] Add historical weather ingestion (Open-Meteo API) aggregating weekly/monthly temperature and precipitation per city.
- [ ] Add a Los Angeles UCR vs. NIBRS fixture test in `tests/unit/` showing `validate_raw_source_schema` catches LAPD's March 2024 schema change in CI.

### Phase 3: Multi-Country Adapters (Week 3)
- [ ] Run `SocrataAdapter` on San Francisco (`configs/cities/san_francisco.yaml`) and complete `configs/maps/san_francisco_categories.csv`.
- [ ] Implement `UkPoliceAdapter` (`data/adapters/uk_police.py`) for London Metropolitan Police (36-month window).
- [ ] Implement `TorontoAdapter` (`data/adapters/toronto.py`) for Toronto Major Crime Indicators.
- [ ] Set up an ACLED student account, check license terms, and implement `AcledAdapter` (`data/adapters/acled.py`) for Madagascar Admin1 regions.

## Acceptance Criteria
- `make test` runs fully offline (mocked HTTP or small fixtures).
- `dvc pull` reproduces every city's dataset on any teammate's machine.
