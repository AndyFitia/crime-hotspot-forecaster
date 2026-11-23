"""Socrata Open Data API adapter (supports Chicago, San Francisco, NYC, etc.)."""

from __future__ import annotations

import logging
from datetime import date, timedelta

import httpx
import pandas as pd

from crime_forecaster.core.config import get_settings
from crime_forecaster.data.base import BaseCrimeAdapter, register_adapter
from crime_forecaster.data.validation import validate_raw_source_schema

logger = logging.getLogger(__name__)


@register_adapter("socrata")
class SocrataAdapter(BaseCrimeAdapter):
    """Pulls Socrata crime datasets in quarterly chunks to avoid API timeouts."""

    PAGE_SIZE: int = 50_000

    def fetch_raw(self, start_date: date, end_date: date) -> pd.DataFrame:
        """Fetch raw rows using server-side SoQL date filtering and pagination.

        TODO:
        - Add retry/backoff for transient 429/5xx Socrata responses.
        - Cache quarterly pulls to data/raw/<city>/<year>_Q<q>.parquet for DVC tracking.
        """
        settings = get_settings()
        headers: dict[str, str] = {}
        if settings.socrata_app_token:
            headers["X-App-Token"] = settings.socrata_app_token

        frames: list[pd.DataFrame] = []
        cursor = start_date
        with httpx.Client(timeout=60.0, headers=headers) as client:
            while cursor <= end_date:
                chunk_end = min(cursor + timedelta(days=90), end_date)
                offset = 0
                while True:
                    where_clause = (
                        f"{self.config.date_field} >= '{cursor.isoformat()}T00:00:00' "
                        f"AND {self.config.date_field} <= '{chunk_end.isoformat()}T23:59:59'"
                    )
                    params = {
                        "$select": (
                            f"{self.config.area_field}, "
                            f"{self.config.date_field}, "
                            f"{self.config.category_field}"
                        ),
                        "$where": where_clause,
                        "$limit": str(self.PAGE_SIZE),
                        "$offset": str(offset),
                    }
                    logger.info(
                        "[%s] Pulling Socrata chunk %s..%s (offset=%d)",
                        self.config.city,
                        cursor,
                        chunk_end,
                        offset,
                    )
                    response = client.get(self.config.source_url, params=params)
                    response.raise_for_status()
                    batch = response.json()
                    if not batch:
                        break
                    frames.append(pd.DataFrame(batch))
                    if len(batch) < self.PAGE_SIZE:
                        break
                    offset += self.PAGE_SIZE
                cursor = chunk_end + timedelta(days=1)

        if not frames:
            return pd.DataFrame(
                columns=[self.config.area_field, self.config.date_field, self.config.category_field]
            )

        raw_df = pd.concat(frames, ignore_index=True)
        validate_raw_source_schema(
            raw_df,
            expected_columns=[
                self.config.area_field,
                self.config.date_field,
                self.config.category_field,
            ],
            city=self.config.city,
        )
        return raw_df
