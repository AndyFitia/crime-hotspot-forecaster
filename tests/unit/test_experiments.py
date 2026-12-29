"""Offline tests for the portability experiments and monthly-series support."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from crime_forecaster.core.contracts import TimeStep
from crime_forecaster.features.builder import ALL_FEATURE_COLUMNS, build_features
from crime_forecaster.modeling import experiments
from crime_forecaster.modeling.experiments import (
    LearningCurvePoint,
    build_summary_table,
    evaluate_direct_transfer,
    minimum_weeks_to_beat_baseline,
    run_learning_curve,
)
from crime_forecaster.modeling.train import (
    beats_all_baselines,
    build_model_pipeline,
    default_candidates,
)


@pytest.fixture(scope="module")
def monthly_df() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = [
        {
            "city": "uk_met",
            "area_id": str(area),
            "area_name": f"Area {area}",
            "period_start": period.date(),
            "time_step": "month",
            "crime_family": family,
            "incident_count": int(rng.poisson(10 * area)),
        }
        for period in pd.date_range("2023-01-01", periods=36, freq="MS")
        for area in range(1, 5)
        for family in ("violent", "property")
    ]
    return pd.DataFrame(rows)


def test_monthly_seasonal_lag_is_twelve_months(monthly_df: pd.DataFrame) -> None:
    featured = build_features(monthly_df, country_code="GB", dropna_lags=False)
    series = featured[(featured["area_id"] == "1") & (featured["crime_family"] == "violent")]
    counts = series["incident_count"].to_numpy(dtype=float)
    np.testing.assert_array_equal(series["lag_52"].to_numpy()[12:], counts[:-12])


@pytest.mark.parametrize("model_name", default_candidates(TimeStep.MONTH))
def test_monthly_candidates_fit_and_predict(monthly_df: pd.DataFrame, model_name: str) -> None:
    featured = build_features(monthly_df, country_code="GB")
    x = featured[list(ALL_FEATURE_COLUMNS)]
    preds = build_model_pipeline(model_name).fit(x, featured["incident_count"]).predict(x)
    assert np.isfinite(preds).all() and (preds >= 0).all()


def test_learning_curve_ignores_history_outside_window(chicago_sample_df: pd.DataFrame) -> None:
    kwargs = {"country_code": "US", "window_weeks": (4, 8), "eval_weeks": 4}
    reference = run_learning_curve(chicago_sample_df, **kwargs)
    assert [p.train_weeks for p in reference] == [4, 8]

    # Corrupting weeks older than window + warm-up must not change the model's scores
    periods = sorted(chicago_sample_df["period_start"].unique())
    corrupted = chicago_sample_df.copy()
    corrupted.loc[corrupted["period_start"] < periods[-(8 + 4 + 4)], "incident_count"] = 999
    altered = run_learning_curve(corrupted, **kwargs)
    assert [p.val_mae for p in altered] == [p.val_mae for p in reference]


def test_learning_curve_rejects_short_history(chicago_sample_df: pd.DataFrame) -> None:
    periods = sorted(chicago_sample_df["period_start"].unique())[:10]
    short = chicago_sample_df[chicago_sample_df["period_start"].isin(periods)]
    with pytest.raises(ValueError, match="Not enough"):
        run_learning_curve(short, country_code="US")


def test_minimum_weeks_requires_all_longer_windows_to_win() -> None:
    base = LearningCurvePoint(4, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, True, 1, 1)
    points = [
        base,
        replace(base, train_weeks=8, beats_baseline=False),
        replace(base, train_weeks=12),
        replace(base, train_weeks=26),
    ]
    assert minimum_weeks_to_beat_baseline(points) == 12
    assert minimum_weeks_to_beat_baseline([replace(base, beats_baseline=False)]) is None


def test_direct_transfer_reports_gap_and_bias(chicago_sample_df: pd.DataFrame) -> None:
    featured = build_features(chicago_sample_df)
    x = featured[list(ALL_FEATURE_COLUMNS)]
    local = build_model_pipeline("hist_gradient_boosting_regularized")
    local.fit(x, featured["incident_count"])
    foreign = build_model_pipeline("hist_gradient_boosting_regularized")
    foreign.fit(x, featured["incident_count"] * 3)

    result = evaluate_direct_transfer(foreign, local, featured)
    assert result["mae_gap"] == pytest.approx(result["transfer"]["mae"] - result["local"]["mae"])
    assert 0 < result["mae_gap_ci95"][0] <= result["mae_gap"] <= result["mae_gap_ci95"][1]
    assert all(bias > 100 for bias in result["transfer_bias_pct_by_family"].values())

    same = evaluate_direct_transfer(local, local, featured)
    assert same["mae_gap_ci95"] == [0.0, 0.0]


def test_beats_all_baselines_needs_every_baseline_and_metric() -> None:
    model = {"mae": 1.0, "area_period_mae": 2.0}
    weak = {"mae": 1.5, "area_period_mae": 2.5}
    assert beats_all_baselines(model, {"a": weak})
    assert not beats_all_baselines(model, {"a": weak, "b": {"mae": 1.5, "area_period_mae": 1.9}})


def test_summary_marks_untrained_cities_pending(tmp_path: Path) -> None:
    scores = {"mae": 1.0, "area_period_mae": 2.0, "poisson_deviance": 1.0, "top10_hit_rate": 0.9}
    meta = {
        "model_name": "random_forest",
        "val_metrics": scores,
        "test_metrics": scores,
        "baseline_test_metrics": {"baseline_last_period": {**scores, "mae": 2.0}},
        "beats_all_baselines": {"val": True, "test": True},
        "dvc_data_hash": "abc",
    }
    (tmp_path / "chicago").mkdir()
    (tmp_path / "chicago" / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    table = build_summary_table(tmp_path, ["chicago", "uk_met"]).set_index("city")
    assert table.loc["chicago", "test_mae_gain_pct"] == pytest.approx(50.0)
    assert table.loc["uk_met", "status"] == "pending"
    assert "| - |" in experiments._to_markdown(table.reset_index())
