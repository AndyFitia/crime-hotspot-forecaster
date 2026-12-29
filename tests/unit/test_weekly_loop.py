"""Offline unit tests for the weekly MLOps loop helpers and runner."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from crime_forecaster.core.config import Settings, get_settings
from crime_forecaster.core.contracts import TimeStep
from crime_forecaster.data.cli import generate_synthetic_city_dataset, generate_synthetic_weather
from crime_forecaster.monitoring import weekly_loop
from crime_forecaster.monitoring.store import PredictionStore
from crime_forecaster.monitoring.weekly_loop import (
    compute_lag_safe_end_date,
    merge_incremental_canonical,
    merge_incremental_weather,
    run_weekly_loop,
)


@pytest.mark.parametrize(
    ("as_of", "expected"),
    [
        (date(2026, 9, 27), date(2026, 9, 20)),  # Sunday -> previous Sunday
        (date(2026, 9, 28), date(2026, 9, 20)),  # Monday -> latest completed Sunday
        (date(2026, 9, 29), date(2026, 9, 20)),  # Tuesday -> latest completed Sunday
        (date(2026, 10, 3), date(2026, 9, 20)),  # Saturday -> latest completed Sunday
    ],
)
def test_compute_lag_safe_end_date_weekly_aligns_to_completed_sunday(
    as_of: date, expected: date
) -> None:
    assert compute_lag_safe_end_date(as_of, 7, TimeStep.WEEK) == expected


@pytest.mark.parametrize(
    ("as_of", "lag_days", "expected"),
    [
        (date(2026, 10, 15), 15, date(2026, 9, 30)),  # cutoff Sep 30 (exact month end)
        (date(2026, 10, 20), 15, date(2026, 9, 30)),  # cutoff Oct 5 -> Sep 30
        (date(2026, 3, 10), 15, date(2026, 1, 31)),  # cutoff Feb 23 -> Jan 31
    ],
)
def test_compute_lag_safe_end_date_monthly_aligns_to_completed_month(
    as_of: date, lag_days: int, expected: date
) -> None:
    assert compute_lag_safe_end_date(as_of, lag_days, TimeStep.MONTH) == expected


def test_merge_incremental_canonical_replaces_overlap_and_validates() -> None:
    existing = pd.DataFrame(
        [
            {
                "city": "chicago",
                "area_id": "1",
                "area_name": "Rogers Park",
                "period_start": date(2026, 9, 7),
                "time_step": "week",
                "crime_family": "property",
                "incident_count": 10,
            },
            {
                "city": "chicago",
                "area_id": "1",
                "area_name": "Rogers Park",
                "period_start": date(2026, 9, 14),
                "time_step": "week",
                "crime_family": "property",
                "incident_count": 12,
            },
        ]
    )
    incoming = pd.DataFrame(
        [
            {
                "city": "chicago",
                "area_id": "1",
                "area_name": "Rogers Park",
                "period_start": date(2026, 9, 14),
                "time_step": "week",
                "crime_family": "property",
                "incident_count": 15,
            },
            {
                "city": "chicago",
                "area_id": "1",
                "area_name": "Rogers Park",
                "period_start": date(2026, 9, 21),
                "time_step": "week",
                "crime_family": "property",
                "incident_count": 18,
            },
        ]
    )

    merged = merge_incremental_canonical(existing, incoming, city="chicago")
    assert len(merged) == 3
    counts_by_date = dict(zip(merged["period_start"], merged["incident_count"], strict=True))
    assert counts_by_date == {
        date(2026, 9, 7): 10,
        date(2026, 9, 14): 15,
        date(2026, 9, 21): 18,
    }


def test_merge_incremental_weather_handles_empty_and_overlap() -> None:
    existing = pd.DataFrame(
        [
            {
                "city": "chicago",
                "period_start": date(2026, 9, 7),
                "time_step": "week",
                "temp_mean_c": 20.0,
                "precip_sum_mm": 5.0,
            },
            {
                "city": "chicago",
                "period_start": date(2026, 9, 14),
                "time_step": "week",
                "temp_mean_c": 18.0,
                "precip_sum_mm": 2.0,
            },
        ]
    )

    unchanged = merge_incremental_weather(existing, pd.DataFrame(), city="chicago")
    assert len(unchanged) == 2

    incoming = pd.DataFrame(
        [
            {
                "city": "chicago",
                "period_start": date(2026, 9, 14),
                "time_step": "week",
                "temp_mean_c": 19.5,
                "precip_sum_mm": 1.0,
            },
            {
                "city": "chicago",
                "period_start": date(2026, 9, 21),
                "time_step": "week",
                "temp_mean_c": 16.0,
                "precip_sum_mm": 8.0,
            },
        ]
    )
    merged = merge_incremental_weather(existing, incoming, city="chicago")
    assert len(merged) == 3
    temps = dict(zip(merged["period_start"], merged["temp_mean_c"], strict=True))
    assert temps[date(2026, 9, 14)] == 19.5
    assert temps[date(2026, 9, 21)] == 16.0


def test_run_weekly_loop_skip_refresh_evaluates_drift_and_scores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "data"
    artifacts_dir = tmp_path / "artifacts"
    processed_dir = data_dir / "processed"
    model_dir = artifacts_dir / "models" / "chicago"
    processed_dir.mkdir(parents=True)
    model_dir.mkdir(parents=True)

    canonical_df = generate_synthetic_city_dataset(
        city="chicago", n_areas=4, n_weeks=70, start_date=date(2024, 1, 1), seed=11
    )
    canonical_df.to_parquet(processed_dir / "chicago.parquet", index=False)
    weather_df = generate_synthetic_weather(
        city="chicago", time_step="week", n_periods=70, start_date=date(2024, 1, 1), seed=11
    )
    weather_df.to_parquet(processed_dir / "chicago_weather.parquet", index=False)

    metadata = {
        "city": "chicago",
        "model_name": "hist_gradient_boosting_poisson",
        "train_end": "2024-12-31",
        "val_metrics": {"mae": 10.0},
    }
    (model_dir / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")

    # Log one mature prediction against a real period in the synthetic dataset
    sample_row = canonical_df.loc[
        (canonical_df["period_start"] == date(2025, 1, 6))
        & (canonical_df["area_id"] == "1")
        & (canonical_df["crime_family"] == "property")
    ].iloc[0]
    store = PredictionStore(data_dir / "predictions")
    store.log_predictions(
        city="chicago",
        model_version="hist_gradient_boosting_poisson",
        records=[
            {
                "area_id": "1",
                "area_name": str(sample_row["area_name"]),
                "period_start": "2025-01-06",
                "crime_family": "property",
                "predicted_count": float(sample_row["incident_count"]) + 15.0,
            }
        ],
    )

    base_settings = get_settings()
    custom_settings = Settings(
        data_dir=data_dir,
        artifacts_dir=artifacts_dir,
        configs_dir=base_settings.configs_dir,
    )
    monkeypatch.setattr(weekly_loop, "get_settings", lambda: custom_settings)
    monkeypatch.setattr("crime_forecaster.monitoring.scoring.get_settings", lambda: custom_settings)

    summary_path = tmp_path / "summary.json"
    result = run_weekly_loop(
        "chicago",
        as_of=date(2025, 2, 1),
        skip_refresh=True,
        output_path=summary_path,
    )

    assert summary_path.is_file()
    assert result["city"] == "chicago"
    assert result["refreshed"] is False
    assert isinstance(result["should_retrain"], bool)
    assert result["should_retrain"] is True
    assert result["live_mae"] == pytest.approx(15.0)
    assert result["reference_mae"] == pytest.approx(10.0)
    assert result["mae_degradation_ratio"] == pytest.approx(1.5)
    assert "p_values" in result
