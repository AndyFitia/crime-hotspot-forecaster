"""Unit tests for season-matched YoY drift monitoring and rolling temporal splits."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest

from crime_forecaster.api import registry as registry_mod
from crime_forecaster.core.config import Settings, get_settings
from crime_forecaster.core.contracts import TimeStep
from crime_forecaster.data.cli import generate_synthetic_city_dataset
from crime_forecaster.features.builder import build_features
from crime_forecaster.modeling.train import resolve_temporal_cutoffs, train_city_model
from crime_forecaster.monitoring.drift import (
    CALENDAR_CLOCK_FEATURES,
    CITY_LEVEL_WEATHER_FEATURES,
    compute_feature_drift_share,
    select_yoy_monitoring_windows,
)


def test_select_yoy_monitoring_windows_matches_prior_year_and_falls_back() -> None:
    start = date(2024, 1, 1)
    periods = [start + timedelta(days=7 * i) for i in range(104)]
    df = pd.DataFrame({"period_start": periods, "incident_count": range(len(periods))})

    ref_df, cur_df = select_yoy_monitoring_windows(df, time_step=TimeStep.WEEK, window_periods=12)
    cur_dates = sorted(cur_df["period_start"].unique())
    ref_dates = sorted(ref_df["period_start"].unique())

    assert len(cur_dates) == 12
    assert len(ref_dates) == 12
    assert cur_dates[0] - ref_dates[0] == timedelta(days=364)
    assert cur_dates[-1] - ref_dates[-1] == timedelta(days=364)

    # Short history falls back cleanly to 75/25 chronological split
    short_df = df.iloc[:20].copy()
    short_ref, short_cur = select_yoy_monitoring_windows(
        short_df, time_step=TimeStep.WEEK, window_periods=12
    )
    assert max(short_ref["period_start"]) < min(short_cur["period_start"])
    assert len(short_ref) + len(short_cur) == 20


def test_drift_share_deduplicates_weather_and_catches_real_shock() -> None:
    # 12 weekly periods replicated across 40 areas (480 rows per window)
    ref_periods = [date(2025, 6, 30) + timedelta(days=7 * i) for i in range(12)]
    cur_periods = [date(2026, 6, 29) + timedelta(days=7 * i) for i in range(12)]

    ref_rows = []
    cur_rows = []
    for i in range(12):
        # Slight city-level weather difference that looks significant if replicated 40x
        w_ref = 20.0 + (i % 4)
        w_cur = 20.6 + (i % 4)
        for area in range(40):
            base = 10.0 + (area % 5) + (i % 3)
            ref_rows.append(
                {
                    "period_start": ref_periods[i],
                    "temp_mean_c": w_ref,
                    "incident_count": base,
                }
            )
            cur_rows.append(
                {
                    "period_start": cur_periods[i],
                    "temp_mean_c": w_cur,
                    "incident_count": base,
                }
            )

    ref_df = pd.DataFrame(ref_rows)
    cur_df = pd.DataFrame(cur_rows)

    share_raw, _ = compute_feature_drift_share(ref_df, cur_df, ["temp_mean_c", "incident_count"])
    share_dedup, _ = compute_feature_drift_share(
        ref_df,
        cur_df,
        ["temp_mean_c", "incident_count"],
        min_ks_stat=0.08,
        deduplicate_by_period_columns=tuple(CITY_LEVEL_WEATHER_FEATURES),
    )
    assert share_raw == pytest.approx(0.5)
    assert share_dedup == pytest.approx(0.0)

    # Genuine +40% incident count shock must still be flagged
    shock_cur = cur_df.copy()
    shock_cur["incident_count"] = shock_cur["incident_count"] * 1.4
    share_shock, _ = compute_feature_drift_share(
        ref_df,
        shock_cur,
        ["temp_mean_c", "incident_count"],
        min_ks_stat=0.08,
        deduplicate_by_period_columns=tuple(CITY_LEVEL_WEATHER_FEATURES),
    )
    assert share_shock == pytest.approx(0.5)


def test_monitoring_summary_excludes_calendar_features_and_stays_healthy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "data"
    artifacts_dir = tmp_path / "artifacts"
    processed_dir = data_dir / "processed"
    processed_dir.mkdir(parents=True)

    # Stable 2.5-year weekly city so YoY comparison shows healthy features & MAE
    canonical_df = generate_synthetic_city_dataset(
        city="chicago", n_areas=5, n_weeks=130, start_date=date(2024, 1, 1), seed=21
    )
    canonical_df.to_parquet(processed_dir / "chicago.parquet", index=False)

    train_city_model(
        city="chicago",
        canonical_df=canonical_df,
        model_name="poisson_regression",
        output_dir=artifacts_dir / "models" / "chicago",
    )

    base_settings = get_settings()
    custom_settings = Settings(
        data_dir=data_dir,
        artifacts_dir=artifacts_dir,
        configs_dir=base_settings.configs_dir,
        enable_live_weather_forecast=False,
    )
    monkeypatch.setattr(registry_mod, "get_settings", lambda: custom_settings)

    service = registry_mod.ForecastService()
    summary = service.monitoring_summary("chicago")
    p_values = summary["p_values"]
    status = summary["status"]

    assert CALENDAR_CLOCK_FEATURES.isdisjoint(p_values.keys())
    assert "lag_1" in p_values
    assert status.drift_detected is False
    assert status.should_retrain is False


def test_rolling_split_advances_cutoffs_and_records_split_mode(
    tmp_path: Path,
) -> None:
    canonical_df = generate_synthetic_city_dataset(
        city="chicago", n_areas=4, n_weeks=150, start_date=date(2024, 1, 1), seed=3
    )
    featured = build_features(canonical_df, country_code="US")

    fixed_train_end, fixed_val_end = resolve_temporal_cutoffs(featured, split_mode="fixed")
    rolling_train_end, rolling_val_end = resolve_temporal_cutoffs(featured, split_mode="rolling")

    assert fixed_train_end == date(2024, 12, 31)
    assert fixed_val_end == date(2025, 12, 31)
    assert rolling_train_end > date(2024, 12, 31)
    assert rolling_val_end > rolling_train_end

    meta = train_city_model(
        city="chicago",
        canonical_df=canonical_df,
        model_name="poisson_regression",
        output_dir=tmp_path,
        split_mode="rolling",
    )
    assert meta["split_mode"] == "rolling"
    assert date.fromisoformat(meta["train_end"]) == rolling_train_end
    assert date.fromisoformat(meta["val_end"]) == rolling_val_end
