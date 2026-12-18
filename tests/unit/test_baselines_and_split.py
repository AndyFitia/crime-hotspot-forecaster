"""Unit tests for causal feature building, temporal split anti-leakage, baselines, and training."""

from __future__ import annotations

import hashlib
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from crime_forecaster.core.exceptions import DataLeakageError
from crime_forecaster.features.builder import build_features
from crime_forecaster.modeling.metrics import evaluate_predictions
from crime_forecaster.modeling.split import temporal_train_val_test_split
from crime_forecaster.modeling.train import (
    build_model_pipeline,
    compute_data_hash,
    train_city_model,
)


def test_lag_features_are_strictly_causal(chicago_sample_df: pd.DataFrame) -> None:
    featured = build_features(chicago_sample_df, country_code="US", dropna_lags=False)
    one_series = (
        featured[(featured["area_id"] == "1") & (featured["crime_family"] == "property")]
        .sort_values("period_start")
        .reset_index(drop=True)
    )
    # lag_1 at row i MUST equal incident_count at row i - 1
    for idx in range(1, 10):
        assert one_series.loc[idx, "lag_1"] == float(one_series.loc[idx - 1, "incident_count"])


def test_temporal_split_enforces_chronological_order(chicago_sample_df: pd.DataFrame) -> None:
    splits = temporal_train_val_test_split(
        chicago_sample_df,
        train_end=date(2024, 12, 31),
        val_end=date(2025, 6, 30),
    )
    assert not splits.train.empty and not splits.val.empty and not splits.test.empty
    assert max(splits.train["period_start"]) < min(splits.val["period_start"])
    assert max(splits.val["period_start"]) < min(splits.test["period_start"])


def test_temporal_split_rejects_inverted_cutoffs(chicago_sample_df: pd.DataFrame) -> None:
    with pytest.raises(DataLeakageError):
        temporal_train_val_test_split(
            chicago_sample_df,
            train_end=date(2025, 6, 30),
            val_end=date(2024, 12, 31),
        )


def test_train_city_model_exports_model_pkl_and_metrics(
    chicago_sample_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    meta = train_city_model(
        city="chicago",
        canonical_df=chicago_sample_df,
        model_name="poisson_regression",
        output_dir=tmp_path,
        data_hash="abc123",
    )
    assert (tmp_path / "model.pkl").exists()
    assert (tmp_path / "metadata.json").exists()
    assert meta["val_metrics"]["mae"] >= 0.0
    assert 0.0 <= meta["val_metrics"]["top10_hit_rate"] <= 1.0
    expected_baselines = {
        "baseline_last_period",
        "baseline_rolling_4_avg",
        "baseline_same_period_last_year",
    }
    assert set(meta["baseline_val_metrics"]) == expected_baselines
    assert set(meta["baseline_test_metrics"]) == expected_baselines
    assert meta["baseline_test_metrics"]["baseline_rolling_4_avg"]["area_period_mae"] >= 0.0
    assert meta["dvc_data_hash"] == "abc123"


def test_compute_data_hash_matches_plain_md5(tmp_path: Path) -> None:
    data_file = tmp_path / "sample.parquet"
    data_file.write_bytes(b"crime-hotspot")
    assert compute_data_hash(data_file) == hashlib.md5(b"crime-hotspot").hexdigest()


def test_evaluate_predictions_handles_zero_and_positive_counts() -> None:
    df = pd.DataFrame(
        {
            "period_start": [date(2025, 1, 6), date(2025, 1, 6)],
            "area_id": ["1", "2"],
            "incident_count": [10, 0],
        }
    )
    scores = evaluate_predictions(df, df["incident_count"].to_numpy(dtype=float), top_k=2)
    assert scores["mae"] == pytest.approx(0.0)
    assert scores["top2_hit_rate"] == pytest.approx(1.0)


def test_weather_features_merge_by_city_and_period(
    chicago_sample_df: pd.DataFrame,
    tmp_path: Path,
) -> None:
    periods = sorted(chicago_sample_df["period_start"].unique())[:2]
    weather = pd.DataFrame(
        {
            "city": ["chicago", "chicago"],
            "period_start": periods,
            "time_step": ["week", "week"],
            "temp_mean_c": [12.5, 13.0],
            "precip_sum_mm": [4.2, 0.0],
        }
    )
    weather_path = tmp_path / "chicago_weather.parquet"
    weather.to_parquet(weather_path, index=False)

    featured = build_features(chicago_sample_df, weather_path=weather_path, dropna_lags=False)
    assert {"temp_mean_c", "precip_sum_mm"}.issubset(featured.columns)
    first = featured[featured["period_start"] == pd.Timestamp(periods[0]).date()].iloc[0]
    assert first["temp_mean_c"] == pytest.approx(12.5)
    assert first["precip_sum_mm"] == pytest.approx(4.2)


def test_xgboost_poisson_pipeline() -> None:
    pytest.importorskip("xgboost")
    pipeline = build_model_pipeline("xgboost_poisson")
    assert pipeline.steps[-1][0] == "model"
