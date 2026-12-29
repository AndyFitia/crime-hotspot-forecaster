"""Unit tests for causal next-period features, recursive roll-forward, and weather tiers."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from crime_forecaster.api import registry as registry_mod
from crime_forecaster.core.config import Settings, get_settings
from crime_forecaster.data.cli import generate_synthetic_city_dataset
from crime_forecaster.features.builder import (
    NUMERIC_FEATURE_COLUMNS,
    build_features,
    build_next_period_features,
    complete_panel_grid,
)
from crime_forecaster.modeling.train import train_city_model


def _make_city_ending_on(
    city: str,
    end_period: date,
    *,
    n_areas: int = 4,
    n_weeks: int = 65,
    seed: int = 11,
) -> pd.DataFrame:
    df = generate_synthetic_city_dataset(city=city, n_areas=n_areas, n_weeks=n_weeks, seed=seed)
    current_max = max(pd.to_datetime(df["period_start"]).dt.date)
    shift = end_period - current_max
    df["period_start"] = [d + shift for d in pd.to_datetime(df["period_start"]).dt.date]
    return df


def _make_service_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    city: str,
    end_period: date,
    *,
    weather_df: pd.DataFrame | None = None,
    enable_live_weather: bool = False,
) -> registry_mod.ForecastService:
    data_dir = tmp_path / "data"
    artifacts_dir = tmp_path / "artifacts"
    processed_dir = data_dir / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    canonical_df = _make_city_ending_on(city, end_period)
    canonical_df.to_parquet(processed_dir / f"{city}.parquet", index=False)

    weather_path: Path | None = None
    if weather_df is not None:
        weather_path = processed_dir / f"{city}_weather.parquet"
        weather_df.to_parquet(weather_path, index=False)

    train_city_model(
        city=city,
        canonical_df=canonical_df,
        model_name="poisson_regression",
        output_dir=artifacts_dir / "models" / city,
        weather_path=weather_path,
    )

    base_settings = get_settings()
    custom_settings = Settings(
        data_dir=data_dir,
        artifacts_dir=artifacts_dir,
        configs_dir=base_settings.configs_dir,
        enable_live_weather_forecast=enable_live_weather,
    )
    monkeypatch.setattr(registry_mod, "get_settings", lambda: custom_settings)
    return registry_mod.ForecastService()


def test_build_next_period_features_matches_build_features_and_cross_year_holiday() -> None:
    end_period = date(2026, 12, 28)
    canonical_df = _make_city_ending_on("chicago", end_period, n_areas=3, n_weeks=65, seed=5)
    periods = sorted(pd.to_datetime(canonical_df["period_start"]).dt.date.unique())
    weather_df = pd.DataFrame(
        {
            "city": ["chicago"] * len(periods),
            "period_start": periods,
            "time_step": ["week"] * len(periods),
            "temp_mean_c": [2.5 + (i % 5) for i in range(len(periods))],
            "precip_sum_mm": [1.0 + (i % 3) for i in range(len(periods))],
        }
    )

    featured = build_features(canonical_df, country_code="US", weather_df=weather_df)
    target_rows = (
        featured[featured["period_start"] == end_period]
        .sort_values(["area_id", "crime_family"])
        .reset_index(drop=True)
    )
    assert len(target_rows) > 0
    # 2026-12-28 ISO week spans 2026-12-28..2027-01-03, which includes New Year's Day 2027-01-01
    assert (target_rows["has_public_holiday"] == 1.0).all()

    panel = complete_panel_grid(canonical_df)
    panel["period_start"] = pd.to_datetime(panel["period_start"]).dt.date
    prior_panel = panel[panel["period_start"] < end_period].copy()
    target_weather = weather_df[weather_df["period_start"] == end_period].iloc[0]

    rebuilt = (
        build_next_period_features(
            prior_panel,
            end_period,
            country_code="US",
            temp_mean_c=float(target_weather["temp_mean_c"]),
            precip_sum_mm=float(target_weather["precip_sum_mm"]),
        )
        .sort_values(["area_id", "crime_family"])
        .reset_index(drop=True)
    )

    assert list(rebuilt["area_id"]) == list(target_rows["area_id"])
    assert list(rebuilt["crime_family"]) == list(target_rows["crime_family"])
    for col in NUMERIC_FEATURE_COLUMNS:
        np.testing.assert_allclose(
            rebuilt[col].to_numpy(dtype=float),
            target_rows[col].to_numpy(dtype=float),
            rtol=0.0,
            atol=1e-9,
            err_msg=f"Mismatch on feature column '{col}'",
        )


def test_recursive_roll_forward_to_current_week_and_next_week_rollover(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _make_service_env(tmp_path, monkeypatch, "chicago", date(2026, 12, 14))

    # On 2026-12-29 (week of 2026-12-28), data through 2026-12-14 rolls forward 2 steps
    _bundle, frame_h2, forecasts_h2 = service.forecast_city(
        "chicago", crime_family="property", as_of=date(2026, 12, 29)
    )
    assert frame_h2.data_through_period == date(2026, 12, 14)
    assert frame_h2.target_period == date(2026, 12, 28)
    assert frame_h2.horizon_steps == 2

    # Compare uncertainty interval width against h=1 (as_of 2026-12-21)
    _b1, frame_h1, forecasts_h1 = service.forecast_city(
        "chicago", crime_family="property", as_of=date(2026, 12, 21)
    )
    assert frame_h1.horizon_steps == 1
    assert frame_h1.target_period == date(2026, 12, 21)

    first_area_h2 = forecasts_h2[0]
    first_area_h1 = next(f for f in forecasts_h1 if f.area_id == first_area_h2.area_id)
    width_h2 = first_area_h2.upper_bound - first_area_h2.lower_bound
    width_h1 = first_area_h1.upper_bound - first_area_h1.lower_bound
    assert width_h2 > width_h1

    # explain_area uses the exact same rolled-forward frame and prediction
    explanation = service.explain_area(
        "chicago", first_area_h2.area_id, crime_family="property", as_of=date(2026, 12, 29)
    )
    assert explanation["target_period"] == date(2026, 12, 28)
    assert explanation["data_through_period"] == date(2026, 12, 14)
    assert explanation["forecast_horizon_steps"] == 2
    assert explanation["predicted_count"] == first_area_h2.predicted_count

    # Next week rollover (2027-01-04): rolls forward 3 steps
    _b3, frame_h3, _fc_h3 = service.forecast_city(
        "chicago", crime_family="property", as_of=date(2027, 1, 4)
    )
    assert frame_h3.data_through_period == date(2026, 12, 14)
    assert frame_h3.target_period == date(2027, 1, 4)
    assert frame_h3.horizon_steps == 3


def test_quarterly_lag_city_rolls_forward_across_expected_lag_to_current_week(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _make_service_env(tmp_path, monkeypatch, "toronto", date(2026, 9, 21))
    _bundle, frame_result, forecasts = service.forecast_city(
        "toronto", crime_family="property", as_of=date(2026, 12, 29)
    )
    assert frame_result.data_through_period == date(2026, 9, 21)
    assert frame_result.target_period == date(2026, 12, 28)
    assert frame_result.horizon_steps == 14

    _b1, frame_h1, forecasts_h1 = service.forecast_city(
        "toronto", crime_family="property", as_of=date(2026, 9, 28)
    )
    assert frame_h1.horizon_steps == 1
    first_h14 = forecasts[0]
    first_h1 = next(f for f in forecasts_h1 if f.area_id == first_h14.area_id)
    assert (first_h14.upper_bound - first_h14.lower_bound) > (
        first_h1.upper_bound - first_h1.lower_bound
    )

    explanation = service.explain_area(
        "toronto", first_h14.area_id, crime_family="property", as_of=date(2026, 12, 29)
    )
    assert explanation["target_period"] == date(2026, 12, 28)
    assert explanation["data_through_period"] == date(2026, 9, 21)
    assert explanation["forecast_horizon_steps"] == 14


def test_stale_dataset_beyond_lag_aware_cap_falls_back_to_one_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _make_service_env(tmp_path, monkeypatch, "toronto", date(2026, 9, 21))
    # 2027-06-01 is ~36 weeks past 2026-09-21 (> 17-step lag-aware cap for 90d lag)
    _bundle, frame_result, _forecasts = service.forecast_city(
        "toronto", crime_family="all", as_of=date(2027, 6, 1)
    )
    assert frame_result.data_through_period == date(2026, 9, 21)
    assert frame_result.target_period == date(2026, 9, 28)
    assert frame_result.horizon_steps == 1


def test_three_tier_weather_resolution_observed_live_and_climatology(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    end_period = date(2026, 12, 14)
    start_period = end_period - timedelta(days=7 * 64)
    periods = [start_period + timedelta(days=7 * i) for i in range(65)]
    # Historical weather through 2026-12-21 (so 2026-12-21 is observed, 2026-12-28 is missing)
    obs_periods = [*periods, date(2026, 12, 21)]
    weather_df = pd.DataFrame(
        {
            "city": ["chicago"] * len(obs_periods),
            "period_start": obs_periods,
            "time_step": ["week"] * len(obs_periods),
            "temp_mean_c": [12.3] * len(obs_periods),
            "precip_sum_mm": [4.5] * len(obs_periods),
        }
    )

    service = _make_service_env(
        tmp_path,
        monkeypatch,
        "chicago",
        end_period,
        weather_df=weather_df,
        enable_live_weather=True,
    )
    bundle = service.get_bundle("chicago")

    # Tier 1: observed weather hit
    t_obs, p_obs, src_obs = service._resolve_weather_for_period(
        bundle, date(2026, 12, 21), as_of=date(2026, 12, 29)
    )
    assert (t_obs, p_obs, src_obs) == (12.3, 4.5, "observed")

    # Tier 2: Open-Meteo Forecast API hit
    class _FakeForecastClient:
        def __init__(self, _cfg: object) -> None:
            pass

        def fetch_and_aggregate_forecast(self, **_kwargs: object) -> pd.DataFrame:
            return pd.DataFrame(
                {
                    "city": ["chicago"],
                    "period_start": [date(2026, 12, 28)],
                    "time_step": ["week"],
                    "temp_mean_c": [-3.4],
                    "precip_sum_mm": [8.2],
                }
            )

    monkeypatch.setattr(registry_mod, "OpenMeteoWeatherClient", _FakeForecastClient)
    t_live, p_live, src_live = service._resolve_weather_for_period(
        bundle, date(2026, 12, 28), as_of=date(2026, 12, 29)
    )
    assert (t_live, p_live, src_live) == (-3.4, 8.2, "open_meteo_forecast")

    # Tier 3: Open-Meteo failure falls back cleanly to historical seasonal climatology (never 0.0)
    service.clear_caches()

    class _FailingForecastClient:
        def __init__(self, _cfg: object) -> None:
            pass

        def fetch_and_aggregate_forecast(self, **_kwargs: object) -> pd.DataFrame:
            raise RuntimeError("Open-Meteo unavailable")

    monkeypatch.setattr(registry_mod, "OpenMeteoWeatherClient", _FailingForecastClient)
    t_clim, p_clim, src_clim = service._resolve_weather_for_period(
        bundle, date(2026, 12, 28), as_of=date(2026, 12, 29)
    )
    assert src_clim == "seasonal_climatology"
    assert t_clim == pytest.approx(12.3)
    assert p_clim == pytest.approx(4.5)
