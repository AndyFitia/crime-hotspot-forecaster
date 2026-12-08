from __future__ import annotations

from datetime import date

import pandas as pd

from crime_forecaster.core.contracts import TimeStep
from crime_forecaster.monitoring.scoring import score_predictions


def test_scoring_waits_for_week_to_close_and_chicago_reporting_lag() -> None:
    predictions = pd.DataFrame(
        [
            {
                "city": "chicago",
                "period_start": "2025-01-06",
                "area_id": "1",
                "crime_family": "all",
                "predicted_count": 10.0,
            },
            {
                "city": "chicago",
                "period_start": "2025-01-13",
                "area_id": "1",
                "crime_family": "all",
                "predicted_count": 12.0,
            },
        ]
    )
    actuals = pd.DataFrame(
        [
            {
                "city": "chicago",
                "period_start": "2025-01-06",
                "area_id": "1",
                "crime_family": "violent",
                "incident_count": 4,
            },
            {
                "city": "chicago",
                "period_start": "2025-01-06",
                "area_id": "1",
                "crime_family": "property",
                "incident_count": 8,
            },
        ]
    )

    scores, summary = score_predictions(
        predictions,
        actuals,
        time_step=TimeStep.WEEK,
        reporting_lag_days=7,
        as_of=date(2025, 1, 20),
    )

    assert len(scores) == 1
    assert scores.iloc[0]["actual_count"] == 12
    assert scores.iloc[0]["error"] == -2
    assert summary == {
        "predictions": 2,
        "not_yet_matured": 1,
        "matured": 1,
        "scored": 1,
        "missing_actuals": 0,
        "mae": 2.0,
        "rmse": 2.0,
        "mean_error": -2.0,
    }


def test_scoring_joins_family_predictions_and_keeps_missing_actuals_unscored() -> None:
    predictions = pd.DataFrame(
        [
            {
                "period_start": "2025-01-06",
                "area_id": 1,
                "crime_family": "violent",
                "predicted_count": 5.0,
            },
            {
                "period_start": "2025-01-06",
                "area_id": 2,
                "crime_family": "violent",
                "predicted_count": 6.0,
            },
        ]
    )
    actuals = pd.DataFrame(
        [
            {
                "period_start": "2025-01-06",
                "area_id": "1",
                "crime_family": "violent",
                "incident_count": 7,
            }
        ]
    )

    scores, summary = score_predictions(
        predictions,
        actuals,
        time_step=TimeStep.WEEK,
        reporting_lag_days=7,
        as_of=date(2025, 1, 20),
    )

    assert scores.iloc[0]["actual_count"] == 7
    assert pd.isna(scores.iloc[1]["actual_count"])
    assert summary["scored"] == 1
    assert summary["missing_actuals"] == 1
    assert summary["mae"] == 2.0
