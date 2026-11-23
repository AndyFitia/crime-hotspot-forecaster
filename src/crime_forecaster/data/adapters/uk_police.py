"""UK Police (data.police.uk) monthly street-level crime adapter."""

from __future__ import annotations

from datetime import date

import pandas as pd

from crime_forecaster.data.base import BaseCrimeAdapter, register_adapter


@register_adapter("uk_police")
class UkPoliceAdapter(BaseCrimeAdapter):
    """Adapter for the data.police.uk monthly crime API.

    TODO:
    - Query `/crimes-street/all-crime` by neighbourhood polygon and YYYY-MM date.
    - Respect data.police.uk rate limits (15 req/sec, 30 burst).
    - Validate raw payloads with `validate_raw_source_schema`.
    """

    def fetch_raw(self, start_date: date, end_date: date) -> pd.DataFrame:
        raise NotImplementedError("UkPoliceAdapter.fetch_raw is not implemented yet.")
