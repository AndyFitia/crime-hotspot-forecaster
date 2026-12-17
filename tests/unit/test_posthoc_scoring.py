"""Unit tests for PredictionStore and post-hoc lag-aware forecast scoring."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from crime_forecaster.core.config import Settings
from crime_forecaster.core.contracts import TimeStep
from crime_forecaster.monitoring.scoring import run_scoring, score_predictions
from crime_forecaster.monitoring.store import PredictionStore


def test_prediction_store_logs_and_loads_jsonl(tmp_path: Path) -> None:
    store = PredictionStore(tmp_path)
    assert store.load_predictions("chicago").empty

    store.log_predictions(
        city="chicago",
        model_version="poisson_v1",
        records=[
            {
                "area_id": "1",
                "period_start": "2025-05-05",
                "crime_family": "all",
                "predicted_count": 12.5,
            }
        ],
        latency_ms=4.2,
    )
    loaded = store.load_predictions("chicago")
    assert len(loaded) == 1
    assert loaded.loc[0, "city"] == "chicago"
    assert loaded.loc[0, "model_version"] == "poisson_v1"
    assert float(loaded.loc[0, "latency_ms"]) == pytest.approx(4.2)
    assert float(loaded.loc[0, "predicted_count"]) == pytest.approx(12.5)


def test_score_predictions_respects_chicago_7_day_lag() -> None:
    predictions = pd.DataFrame(
        [
            {
                "city": "chicago",
                "area_id": "1",
                "period_start": "2025-05-05",
                "crime_family": "all",
                "predicted_count": 15.0,
            },
            {
                "city": "chicago",
                "area_id": "1",
                "period_start": "2025-05-05",
                "crime_family": "property",
                "predicted_count": 10.0,
            },
        ]
    )
    actuals = pd.DataFrame(
        [
            {
                "city": "chicago",
                "area_id": "1",
                "period_start": "2025-05-05",
                "crime_family": "property",
                "incident_count": 8,
            },
            {
                "city": "chicago",
                "area_id": "1",
                "period_start": "2025-05-05",
                "crime_family": "violent",
                "incident_count": 5,
            },
        ]
    )

    # Week 2025-05-05..2025-05-12 + 7-day lag matures on 2025-05-19
    immature_df, immature_summary = score_predictions(
        predictions,
        actuals,
        time_step=TimeStep.WEEK,
        reporting_lag_days=7,
        as_of=date(2025, 5, 18),
    )
    assert immature_df.empty
    assert immature_summary["matured"] == 0
    assert immature_summary["not_yet_matured"] == 2
    assert immature_summary["mae"] is None

    scored_df, summary = score_predictions(
        predictions,
        actuals,
        time_step=TimeStep.WEEK,
        reporting_lag_days=7,
        as_of=date(2025, 5, 19),
    )
    assert summary["matured"] == 2
    assert summary["not_yet_matured"] == 0
    assert summary["scored"] == 2
    assert list(scored_df["actual_count"]) == [13, 8]
    # Errors: (15 - 13) = 2, (10 - 8) = 2 -> MAE = 2.0, RMSE = 2.0
    assert summary["mae"] == pytest.approx(2.0)
    assert summary["rmse"] == pytest.approx(2.0)
    assert summary["mean_error"] == pytest.approx(2.0)


def test_run_scoring_writes_csv_for_chicago(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    processed_dir = tmp_path / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "city": "chicago",
                "area_id": "1",
                "period_start": "2025-05-05",
                "crime_family": "property",
                "incident_count": 9,
            }
        ]
    ).to_parquet(processed_dir / "chicago.parquet", index=False)

    store = PredictionStore(tmp_path / "predictions")
    store.log_predictions(
        city="chicago",
        model_version="test_model",
        records=[
            {
                "area_id": "1",
                "period_start": "2025-05-05",
                "crime_family": "all",
                "predicted_count": 11.0,
            }
        ],
    )

    configs_dir = Path(__file__).resolve().parents[2] / "configs"
    monkeypatch.setattr(
        "crime_forecaster.monitoring.scoring.get_settings",
        lambda: Settings(data_dir=tmp_path, configs_dir=configs_dir),
    )

    out_path, summary = run_scoring("chicago", as_of=date(2025, 5, 19))
    assert out_path.is_file()
    assert summary["scored"] == 1
    assert summary["mae"] == pytest.approx(2.0)
