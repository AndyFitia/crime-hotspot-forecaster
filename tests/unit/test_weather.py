from __future__ import annotations

from datetime import date

import httpx
import pandas as pd
import pytest

from crime_forecaster.core.config import get_city_config
from crime_forecaster.core.exceptions import SchemaDriftError
from crime_forecaster.data.weather import OpenMeteoWeatherClient


def test_open_meteo_fetch_and_aggregate_weekly_offline() -> None:
    payload = {
        "daily": {
            "time": [f"2025-01-{day:02d}" for day in range(6, 13)],
            "temperature_2m_mean": [-2.2, -6.2, -7.1, -7.5, -3.5, -3.3, -1.5],
            "precipitation_sum": [3.0, 0.0, 0.0, 0.0, 4.0, 0.0, 2.1],
        }
    }
    transport = httpx.MockTransport(lambda _req: httpx.Response(200, json=payload))
    cfg = get_city_config("chicago")
    with httpx.Client(transport=transport) as client:
        df = OpenMeteoWeatherClient(cfg, client=client).fetch_and_aggregate(
            date(2025, 1, 6), date(2025, 1, 12)
        )

    assert len(df) == 1
    assert df["city"].iloc[0] == "chicago"
    assert df["period_start"].iloc[0] == date(2025, 1, 6)
    assert df["time_step"].iloc[0] == "week"
    assert float(df["temp_mean_c"].iloc[0]) == pytest.approx(-4.47)
    assert float(df["precip_sum_mm"].iloc[0]) == pytest.approx(9.1)


def test_open_meteo_aggregate_monthly_aligns_to_first_of_month() -> None:
    cfg = get_city_config("uk_met")
    daily_df = pd.DataFrame(
        {
            "date": ["2025-02-04", "2025-02-18"],
            "temperature_2m_mean": [6.0, 8.0],
            "precipitation_sum": [1.5, 2.5],
        }
    )
    agg = OpenMeteoWeatherClient(cfg).aggregate(daily_df)
    assert len(agg) == 1
    assert agg["period_start"].iloc[0] == date(2025, 2, 1)
    assert agg["time_step"].iloc[0] == "month"
    assert float(agg["temp_mean_c"].iloc[0]) == pytest.approx(7.0)
    assert float(agg["precip_sum_mm"].iloc[0]) == pytest.approx(4.0)


def test_open_meteo_missing_daily_keys_raises_schema_drift() -> None:
    transport = httpx.MockTransport(lambda _req: httpx.Response(200, json={"unexpected": {}}))
    cfg = get_city_config("chicago")
    with (
        httpx.Client(transport=transport) as client,
        pytest.raises(SchemaDriftError, match="Unexpected Open-Meteo payload"),
    ):
        OpenMeteoWeatherClient(cfg, client=client).fetch_daily(date(2025, 1, 6), date(2025, 1, 12))


def test_open_meteo_fetch_and_aggregate_forecast_filters_partial_tail_week() -> None:
    captured_urls: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        captured_urls.append(str(req.url))
        # 7 days in 2026-12-21..2026-12-27 (kept) + 3 days in 2026-12-28..2026-12-30 (filtered)
        days = [f"2026-12-{d:02d}" for d in range(21, 31)]
        payload = {
            "daily": {
                "time": days,
                "temperature_2m_mean": [-1.0] * 7 + [2.0] * 3,
                "precipitation_sum": [1.0] * 7 + [5.0] * 3,
            }
        }
        return httpx.Response(200, json=payload)

    cfg = get_city_config("chicago")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        df = OpenMeteoWeatherClient(cfg, client=client).fetch_and_aggregate_forecast(
            past_days=14, forecast_days=14
        )

    assert len(captured_urls) == 1
    assert "api.open-meteo.com/v1/forecast" in captured_urls[0]
    assert "past_days=14" in captured_urls[0]
    assert "forecast_days=14" in captured_urls[0]
    assert list(df["period_start"]) == [date(2026, 12, 21)]
    assert float(df["temp_mean_c"].iloc[0]) == pytest.approx(-1.0)
    assert float(df["precip_sum_mm"].iloc[0]) == pytest.approx(7.0)


def test_open_meteo_fetch_and_aggregate_forecast_keeps_week_with_four_or_more_days() -> None:
    # 4 days in 2026-12-28..2026-12-31 meets the >=4 daily observation threshold
    days = [f"2026-12-{d:02d}" for d in range(28, 32)]
    payload = {
        "daily": {
            "time": days,
            "temperature_2m_mean": [0.0, 2.0, 4.0, 6.0],
            "precipitation_sum": [1.5, 0.5, 0.0, 2.0],
        }
    }
    transport = httpx.MockTransport(lambda _req: httpx.Response(200, json=payload))
    cfg = get_city_config("chicago")
    with httpx.Client(transport=transport) as client:
        df = OpenMeteoWeatherClient(cfg, client=client).fetch_and_aggregate_forecast()

    assert list(df["period_start"]) == [date(2026, 12, 28)]
    assert float(df["temp_mean_c"].iloc[0]) == pytest.approx(3.0)
    assert float(df["precip_sum_mm"].iloc[0]) == pytest.approx(4.0)
