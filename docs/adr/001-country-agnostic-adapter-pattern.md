# ADR-001: Country-Agnostic Adapter Pattern & Common Schema

- **Status**: Accepted
- **Date**: 2026-11-22
- **Owners**: Member 1 (Data), Member 4 (API & DevOps)

## Context
Each open crime portal uses a different API protocol (Socrata SoQL, `data.police.uk` REST, Toronto ArcGIS, ACLED API), different spatial units (community areas, neighbourhoods, regions), different cadences (weekly vs. monthly), and different offense taxonomies. Furthermore, agencies periodically change schemas (e.g., LAPD UCR -> NIBRS on 7 Mar 2024).

## Decision
1. Define a single **Common Schema** (`city`, `area_id`, `area_name`, `period_start`, `time_step`, `crime_family`, `incident_count`) validated strictly before writing `data/processed/<city>.parquet`.
2. Implement each data source as a `BaseCrimeAdapter` registered via `@register_adapter("<name>")` and configured declaratively via `configs/cities/<city>.yaml` + version-controlled category mapping CSVs in `configs/maps/`.
3. Fail loudly (`SchemaDriftError`) whenever required raw columns change or forbidden PII columns appear.

## Consequences
- Adding a new city/country requires zero edits to feature engineering, modeling, XAI, FastAPI, Docker, or monitoring.
- Data quality failures are caught in Stage 1 / CI before corrupting trained models.
