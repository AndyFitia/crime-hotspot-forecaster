"""Toronto Major Crime Indicators (ArcGIS Open Data) adapter."""

from __future__ import annotations

from datetime import date

import pandas as pd

from crime_forecaster.data.base import BaseCrimeAdapter, register_adapter


@register_adapter("toronto")
class TorontoAdapter(BaseCrimeAdapter):
    """Adapter for Toronto Police Service Major Crime Indicators.

    TODO:
    - Query ArcGIS FeatureServer with pagination (`resultOffset`, `resultRecordCount=2000`)
      or load cached quarterly CSV snapshots.
    - Convert epoch-millisecond `OCC_DATE` to ISO dates.
    - Validate raw payloads with `validate_raw_source_schema`.
    """

    def fetch_raw(self, start_date: date, end_date: date) -> pd.DataFrame:
        raise NotImplementedError("TorontoAdapter.fetch_raw is not implemented yet.")
