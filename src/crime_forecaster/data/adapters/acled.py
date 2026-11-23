"""Madagascar ACLED political violence & unrest adapter (related target)."""

from __future__ import annotations

from datetime import date

import pandas as pd

from crime_forecaster.data.base import BaseCrimeAdapter, register_adapter


@register_adapter("acled")
class AcledAdapter(BaseCrimeAdapter):
    """Adapter for ACLED Madagascar conflict and unrest event data.

    Note: ACLED tracks political violence, battles, riots, and protests rather than
    everyday street crime. Remote regions may be under-counted.

    TODO:
    - Authenticate with ACLED credentials (`ACLED_API_EMAIL`, `ACLED_API_KEY`).
    - Pull `country=Madagascar` events aggregated by `admin1` region and month.
    - Keep raw ACLED exports out of public git if restricted by license.
    """

    def fetch_raw(self, start_date: date, end_date: date) -> pd.DataFrame:
        raise NotImplementedError("AcledAdapter.fetch_raw is not implemented yet.")
