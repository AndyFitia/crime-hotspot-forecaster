"""Shared pytest fixtures for fast, deterministic offline testing."""

from __future__ import annotations

import pandas as pd
import pytest

from crime_forecaster.data.cli import generate_synthetic_city_dataset


@pytest.fixture(scope="session")
def chicago_sample_df() -> pd.DataFrame:
    """Deterministic multi-week Common Schema dataset for fast CI tests."""
    return generate_synthetic_city_dataset(city="chicago", n_areas=12, n_weeks=90, seed=42)
