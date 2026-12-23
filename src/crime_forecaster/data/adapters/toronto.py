from __future__ import annotations

import logging
from datetime import date

import httpx
import pandas as pd

from crime_forecaster.core.exceptions import SchemaDriftError
from crime_forecaster.data.base import BaseCrimeAdapter, register_adapter
from crime_forecaster.data.http import get_with_retry

logger = logging.getLogger(__name__)


@register_adapter("toronto")
class TorontoAdapter(BaseCrimeAdapter):
    PAGE_SIZE: int = 2_000
    TORONTO_TZ: str = "America/Toronto"

    def _fetch_quarter_from_api(
        self,
        client: httpx.Client,
        q_start: date,
        q_end: date,
    ) -> pd.DataFrame:
        expected_cols = self.expected_source_columns
        where_clause = (
            f"{self.config.date_field} BETWEEN timestamp '{q_start.isoformat()} 00:00:00' "
            f"AND timestamp '{q_end.isoformat()} 23:59:59'"
        )
        frames: list[pd.DataFrame] = []
        offset = 0

        while True:
            params = {
                "where": where_clause,
                "outFields": ",".join(expected_cols),
                "returnGeometry": "false",
                "resultOffset": str(offset),
                "resultRecordCount": str(self.PAGE_SIZE),
                "orderByFields": "OBJECTID ASC",
                "f": "json",
            }
            logger.info(
                "[%s] Pulling ArcGIS chunk %s..%s (offset=%d)",
                self.config.city,
                q_start,
                q_end,
                offset,
            )
            response = get_with_retry(
                client,
                self.config.source_url,
                params=params,
                source_label=self.config.city,
            )
            payload = response.json()
            if "error" in payload:
                raise SchemaDriftError(f"[{self.config.city}] ArcGIS API error: {payload['error']}")

            features = payload.get("features")
            if not isinstance(features, list):
                raise SchemaDriftError(
                    f"[{self.config.city}] Missing 'features' in ArcGIS response."
                )
            if not features:
                break

            rows = [feat["attributes"] for feat in features if isinstance(feat, dict)]
            if not rows:
                break
            frames.append(pd.DataFrame(rows))

            if not payload.get("exceededTransferLimit", False):
                break
            offset += len(features)

        if not frames:
            return pd.DataFrame(columns=expected_cols)

        df = pd.concat(frames, ignore_index=True)
        if self.config.date_field in df.columns:
            ms_series = pd.to_numeric(df[self.config.date_field], errors="coerce")
            parsed = pd.to_datetime(ms_series, unit="ms", utc=True)
            df[self.config.date_field] = parsed.dt.tz_convert(self.TORONTO_TZ).dt.strftime(
                "%Y-%m-%dT%H:%M:%S"
            )
        return df

    def fetch_raw(
        self,
        start_date: date,
        end_date: date,
        *,
        use_cache: bool = True,
        today: date | None = None,
    ) -> pd.DataFrame:
        return self.fetch_cached_chunks(
            start_date,
            end_date,
            self.iter_quarters(start_date, end_date),
            self._fetch_quarter_from_api,
            use_cache=use_cache,
            today=today,
        )
