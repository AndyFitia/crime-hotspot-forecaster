"""Data quality and schema-drift validation gates (Stage 1).

Fails loudly on:
1. External source schema changes (e.g. LAPD UCR -> NIBRS column renames)
2. Canonical contract violations (missing columns, negative counts, unknown families)
3. Ethics policy violations (any PII / person-level columns entering the pipeline)
"""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

from crime_forecaster.core.contracts import CANONICAL_COLUMNS, CANONICAL_CRIME_FAMILIES, TimeStep
from crime_forecaster.core.exceptions import SchemaDriftError

FORBIDDEN_PII_COLUMNS: frozenset[str] = frozenset(
    {
        "person_id",
        "suspect_name",
        "victim_name",
        "full_name",
        "ssn",
        "face_embedding",
        "risk_score_person",
        "mugshot_url",
    }
)

WEATHER_COLUMNS: tuple[str, ...] = (
    "city",
    "period_start",
    "time_step",
    "temp_mean_c",
    "precip_sum_mm",
)


def validate_raw_source_schema(
    df: pd.DataFrame,
    expected_columns: Iterable[str],
    city: str,
) -> None:
    """Validate raw external API payload before transformation.

    Explicitly catches breaking schema changes (like LA's March 2024 switch from
    UCR to NIBRS) and blocks any person-identifying columns from ingestion.
    """
    present = set(df.columns)
    lower_present = {c.lower() for c in present}

    pii_found = lower_present & FORBIDDEN_PII_COLUMNS
    if pii_found:
        raise SchemaDriftError(
            f"[{city}] ETHICS VIOLATION: Forbidden person-level columns detected: "
            f"{sorted(pii_found)}. Only area-level counts are allowed."
        )

    expected = set(expected_columns)
    missing = expected - present
    if missing:
        raise SchemaDriftError(
            f"[{city}] Source schema drift detected. Missing required columns: {sorted(missing)}. "
            f"Found columns: {sorted(present)}"
        )


def validate_canonical_dataframe(df: pd.DataFrame, expected_city: str | None = None) -> None:
    """Validate that a DataFrame conforms strictly to Contract 1 (Common Schema)."""
    missing_cols = [c for c in CANONICAL_COLUMNS if c not in df.columns]
    if missing_cols:
        raise SchemaDriftError(f"Canonical DataFrame missing required columns: {missing_cols}")

    if df.empty:
        return

    null_counts = df[list(CANONICAL_COLUMNS)].isna().sum()
    cols_with_nulls = null_counts[null_counts > 0].to_dict()
    if cols_with_nulls:
        raise SchemaDriftError(f"Canonical DataFrame contains null values: {cols_with_nulls}")

    if (df["incident_count"] < 0).any():
        raise SchemaDriftError("Canonical DataFrame contains negative incident_count values.")

    unknown_families = set(df["crime_family"].unique()) - CANONICAL_CRIME_FAMILIES
    if unknown_families:
        raise SchemaDriftError(
            f"Unknown crime_family values found: {sorted(unknown_families)}. "
            f"Allowed: {sorted(CANONICAL_CRIME_FAMILIES)}"
        )

    valid_steps = {ts.value for ts in TimeStep}
    unknown_steps = set(df["time_step"].unique()) - valid_steps
    if unknown_steps:
        raise SchemaDriftError(f"Invalid time_step values: {sorted(unknown_steps)}")

    if expected_city is not None:
        cities = set(df["city"].unique())
        if cities != {expected_city}:
            raise SchemaDriftError(
                f"Expected city='{expected_city}' only, but found cities={sorted(cities)}"
            )


def validate_weather_dataframe(df: pd.DataFrame, expected_city: str | None = None) -> None:
    missing_cols = [c for c in WEATHER_COLUMNS if c not in df.columns]
    if missing_cols:
        raise SchemaDriftError(f"Weather DataFrame missing required columns: {missing_cols}")

    if df.empty:
        return

    null_counts = df[list(WEATHER_COLUMNS)].isna().sum()
    cols_with_nulls = null_counts[null_counts > 0].to_dict()
    if cols_with_nulls:
        raise SchemaDriftError(f"Weather DataFrame contains null values: {cols_with_nulls}")

    if (df["precip_sum_mm"] < 0).any():
        raise SchemaDriftError("Weather DataFrame contains negative precip_sum_mm values.")

    valid_steps = {ts.value for ts in TimeStep}
    unknown_steps = set(df["time_step"].unique()) - valid_steps
    if unknown_steps:
        raise SchemaDriftError(f"Invalid weather time_step values: {sorted(unknown_steps)}")

    if expected_city is not None:
        cities = set(df["city"].unique())
        if cities != {expected_city}:
            raise SchemaDriftError(
                f"Expected city='{expected_city}' only, but found cities={sorted(cities)}"
            )
