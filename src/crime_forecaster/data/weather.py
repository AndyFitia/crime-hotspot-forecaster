from __future__ import annotations

from datetime import date
from typing import Any

import httpx
import pandas as pd

from crime_forecaster.core.contracts import CityConfig, TimeStep
from crime_forecaster.core.exceptions import SchemaDriftError
from crime_forecaster.data.http import get_with_retry
from crime_forecaster.data.validation import WEATHER_COLUMNS, validate_weather_dataframe


class OpenMeteoWeatherClient:
    ARCHIVE_URL: str = "https://archive-api.open-meteo.com/v1/archive"
    FORECAST_URL: str = "https://api.open-meteo.com/v1/forecast"

    def __init__(self, config: CityConfig, client: httpx.Client | None = None) -> None:
        self.config = config
        self._client = client

    def _parse_daily_payload(self, payload: dict[str, Any]) -> pd.DataFrame:
        daily = payload.get("daily")
        expected_keys = {"time", "temperature_2m_mean", "precipitation_sum"}
        if not isinstance(daily, dict) or not expected_keys.issubset(daily.keys()):
            raise SchemaDriftError(
                f"[{self.config.city}] Unexpected Open-Meteo payload structure: "
                f"keys={sorted(payload.keys())}"
            )

        df = pd.DataFrame(
            {
                "date": daily["time"],
                "temperature_2m_mean": pd.to_numeric(daily["temperature_2m_mean"], errors="coerce"),
                "precipitation_sum": pd.to_numeric(daily["precipitation_sum"], errors="coerce"),
            }
        )
        return df.dropna(subset=["date", "temperature_2m_mean", "precipitation_sum"]).reset_index(
            drop=True
        )

    def fetch_daily(self, start_date: date, end_date: date) -> pd.DataFrame:
        params = {
            "latitude": str(self.config.center_lat),
            "longitude": str(self.config.center_lon),
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(),
            "daily": "temperature_2m_mean,precipitation_sum",
            "timezone": "auto",
        }
        source_label = f"{self.config.city}:weather"
        if self._client is not None:
            response = get_with_retry(
                self._client, self.ARCHIVE_URL, params=params, source_label=source_label
            )
            payload = response.json()
        else:
            with httpx.Client(timeout=30.0, follow_redirects=True) as client:
                response = get_with_retry(
                    client, self.ARCHIVE_URL, params=params, source_label=source_label
                )
                payload = response.json()

        return self._parse_daily_payload(payload)

    def fetch_forecast_daily(
        self,
        past_days: int = 14,
        forecast_days: int = 14,
        *,
        timeout: float = 3.5,
        max_retries: int = 0,
    ) -> pd.DataFrame:
        params = {
            "latitude": str(self.config.center_lat),
            "longitude": str(self.config.center_lon),
            "daily": "temperature_2m_mean,precipitation_sum",
            "timezone": "auto",
            "past_days": str(past_days),
            "forecast_days": str(forecast_days),
        }
        source_label = f"{self.config.city}:weather-forecast"
        if self._client is not None:
            response = get_with_retry(
                self._client,
                self.FORECAST_URL,
                params=params,
                source_label=source_label,
                max_retries=max_retries,
            )
            payload = response.json()
        else:
            with httpx.Client(timeout=timeout, follow_redirects=True) as client:
                response = get_with_retry(
                    client,
                    self.FORECAST_URL,
                    params=params,
                    source_label=source_label,
                    max_retries=max_retries,
                )
                payload = response.json()

        return self._parse_daily_payload(payload)

    def aggregate(self, daily_df: pd.DataFrame) -> pd.DataFrame:
        if daily_df.empty:
            return pd.DataFrame(columns=list(WEATHER_COLUMNS))

        parsed_dates = pd.to_datetime(daily_df["date"], errors="coerce")
        work = daily_df.loc[parsed_dates.notna()].copy()
        parsed_dates = parsed_dates.loc[parsed_dates.notna()]

        if self.config.time_step == TimeStep.WEEK:
            work["period_start"] = parsed_dates.dt.to_period("W-SUN").apply(
                lambda p: p.start_time.date()
            )
        else:
            work["period_start"] = parsed_dates.dt.to_period("M").dt.start_time.dt.date

        grouped = work.groupby("period_start", as_index=False).agg(
            temp_mean_c=("temperature_2m_mean", "mean"),
            precip_sum_mm=("precipitation_sum", "sum"),
        )
        grouped["temp_mean_c"] = grouped["temp_mean_c"].round(2)
        grouped["precip_sum_mm"] = grouped["precip_sum_mm"].round(2)
        grouped["city"] = self.config.city
        grouped["time_step"] = self.config.time_step.value
        return grouped[list(WEATHER_COLUMNS)].sort_values("period_start", ignore_index=True)

    def fetch_and_aggregate(self, start_date: date, end_date: date) -> pd.DataFrame:
        daily_df = self.fetch_daily(start_date, end_date)
        agg_df = self.aggregate(daily_df)
        validate_weather_dataframe(agg_df, expected_city=self.config.city)
        return agg_df

    def fetch_and_aggregate_forecast(
        self,
        past_days: int = 14,
        forecast_days: int = 14,
        *,
        timeout: float = 3.5,
        max_retries: int = 0,
    ) -> pd.DataFrame:
        daily_df = self.fetch_forecast_daily(
            past_days=past_days,
            forecast_days=forecast_days,
            timeout=timeout,
            max_retries=max_retries,
        )
        if daily_df.empty:
            return pd.DataFrame(columns=list(WEATHER_COLUMNS))

        parsed_dates = pd.to_datetime(daily_df["date"], errors="coerce")
        work = daily_df.loc[parsed_dates.notna()].copy()
        parsed_dates = parsed_dates.loc[parsed_dates.notna()]
        if self.config.time_step == TimeStep.WEEK:
            work["_period_start"] = parsed_dates.dt.to_period("W-SUN").apply(
                lambda p: p.start_time.date()
            )
            min_days = 4
        else:
            work["_period_start"] = parsed_dates.dt.to_period("M").dt.start_time.dt.date
            min_days = 7

        counts = work.groupby("_period_start").size()
        valid_periods = set(counts[counts >= min_days].index)
        filtered = work[work["_period_start"].isin(valid_periods)].drop(columns=["_period_start"])
        agg_df = self.aggregate(filtered)
        validate_weather_dataframe(agg_df, expected_city=self.config.city)
        return agg_df
