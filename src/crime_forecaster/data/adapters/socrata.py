"""Socrata Open Data API adapter (supports Chicago, San Francisco, NYC, etc.)."""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Callable, Iterator
from datetime import date, timedelta
from pathlib import Path

import httpx
import pandas as pd

from crime_forecaster.core.config import get_settings
from crime_forecaster.data.base import BaseCrimeAdapter, register_adapter
from crime_forecaster.data.validation import validate_raw_source_schema

logger = logging.getLogger(__name__)


@register_adapter("socrata")
class SocrataAdapter(BaseCrimeAdapter):
    PAGE_SIZE: int = 50_000
    MAX_RETRIES: int = 4
    BASE_RETRY_DELAY_SECONDS: float = 1.0
    MAX_RETRY_DELAY_SECONDS: float = 60.0
    RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({428, 429, 500, 502, 503, 504})

    @staticmethod
    def _iter_quarters(start_date: date, end_date: date) -> Iterator[tuple[int, int, date, date]]:
        if start_date > end_date:
            return

        year = start_date.year
        quarter = (start_date.month - 1) // 3 + 1

        while True:
            q_start = date(year, 3 * (quarter - 1) + 1, 1)
            next_q_start = date(year + 1, 1, 1) if quarter == 4 else date(year, 3 * quarter + 1, 1)
            q_end = next_q_start - timedelta(days=1)

            if q_start > end_date:
                break

            yield year, quarter, q_start, q_end

            if quarter == 4:
                year += 1
                quarter = 1
            else:
                quarter += 1

    @staticmethod
    def _parse_retry_after(response: httpx.Response, max_delay: float) -> float | None:
        raw_value = response.headers.get("Retry-After")
        if raw_value is None:
            return None
        try:
            seconds = float(raw_value.strip())
        except ValueError:
            return None
        return min(max(0.0, seconds), max_delay)

    def _get_with_retry(
        self,
        client: httpx.Client,
        url: str,
        params: dict[str, str],
        *,
        max_retries: int = MAX_RETRIES,
        base_delay: float = BASE_RETRY_DELAY_SECONDS,
        max_delay: float = MAX_RETRY_DELAY_SECONDS,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> httpx.Response:
        for attempt in range(max_retries + 1):
            try:
                response = client.get(url, params=params)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                if attempt >= max_retries:
                    raise
                delay = min(base_delay * (2**attempt) + random.uniform(0.0, 0.5), max_delay)
                logger.warning(
                    "[%s] Transient HTTP error (%s). Retry %d/%d in %.2fs.",
                    self.config.city,
                    exc,
                    attempt + 1,
                    max_retries,
                    delay,
                )
                sleep_fn(delay)
                continue
            if response.status_code in self.RETRYABLE_STATUS_CODES:
                if attempt >= max_retries:
                    response.raise_for_status()
                retry_after = self._parse_retry_after(response, max_delay)
                delay = (
                    retry_after
                    if retry_after is not None
                    else min(base_delay * (2**attempt) + random.uniform(0.0, 0.5), max_delay)
                )
                logger.warning(
                    "[%s] Received HTTP %d from Socrata. Retry %d/%d in %.2fs.",
                    self.config.city,
                    response.status_code,
                    attempt + 1,
                    max_retries,
                    delay,
                )
                sleep_fn(delay)
                continue
            response.raise_for_status()
            return response
        raise RuntimeError("Exhausted HTTP retries unexpectedly.")

    def _fetch_quarter_from_api(
        self,
        client: httpx.Client,
        q_start: date,
        q_end: date,
    ) -> pd.DataFrame:
        expected_cols = [
            self.config.area_field,
            self.config.date_field,
            self.config.category_field,
        ]
        frames: list[pd.DataFrame] = []
        offset = 0
        where_clause = (
            f"{self.config.date_field} >= '{q_start.isoformat()}T00:00:00' "
            f"AND {self.config.date_field} <= '{q_end.isoformat()}T23:59:59'"
        )

        while True:
            params = {
                "$select": ", ".join(expected_cols),
                "$where": where_clause,
                "$limit": str(self.PAGE_SIZE),
                "$offset": str(offset),
            }
            logger.info(
                "[%s] Pulling Socrata chunk %s..%s (offset=%d)",
                self.config.city,
                q_start,
                q_end,
                offset,
            )
            response = self._get_with_retry(client, self.config.source_url, params=params)
            batch = response.json()
            if not batch:
                break
            frames.append(pd.DataFrame(batch))
            if len(batch) < self.PAGE_SIZE:
                break
            offset += self.PAGE_SIZE

        if not frames:
            return pd.DataFrame(columns=expected_cols)

        return pd.concat(frames, ignore_index=True)

    @staticmethod
    def _write_parquet_atomic(df: pd.DataFrame, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(".parquet.tmp")
        df.to_parquet(tmp_path, index=False)
        tmp_path.replace(path)

    def _filter_date_range(
        self,
        df: pd.DataFrame,
        start_date: date,
        end_date: date,
    ) -> pd.DataFrame:
        if df.empty:
            return df
        parsed_dates = (
            pd.to_datetime(df[self.config.date_field], errors="coerce", utc=True)
            .dt.tz_convert(None)
            .dt.normalize()
        )
        mask = (
            parsed_dates.notna()
            & (parsed_dates >= pd.Timestamp(start_date))
            & (parsed_dates <= pd.Timestamp(end_date))
        )
        filtered: pd.DataFrame = df.loc[mask].reset_index(drop=True)
        return filtered

    def fetch_raw(
        self, start_date: date, end_date: date, *, use_cache: bool = True, today: date | None = None
    ) -> pd.DataFrame:
        settings = get_settings()
        headers: dict[str, str] = {}
        if settings.socrata_app_token:
            headers["X-App-Token"] = settings.socrata_app_token

        raw_dir = settings.data_dir / "raw" / self.config.city
        ref_today = today or date.today()

        frames: list[pd.DataFrame] = []
        with httpx.Client(timeout=60.0, headers=headers, follow_redirects=True) as client:
            for year, quarter, q_start, q_end in self._iter_quarters(start_date, end_date):
                cache_path = raw_dir / f"{year}_Q{quarter}.parquet"
                is_completed = q_end < ref_today

                if use_cache and is_completed and cache_path.exists():
                    logger.info("[%s] Reading cached quarter %s", self.config.city, cache_path)
                    quarter_df = pd.read_parquet(cache_path)
                else:
                    fetch_end = q_end if is_completed else min(q_end, end_date)
                    quarter_df = self._fetch_quarter_from_api(client, q_start, fetch_end)
                    if use_cache:
                        self._write_parquet_atomic(quarter_df, cache_path)

                if not quarter_df.empty:
                    frames.append(quarter_df)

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
        return self._filter_date_range(raw_df, start_date, end_date)
