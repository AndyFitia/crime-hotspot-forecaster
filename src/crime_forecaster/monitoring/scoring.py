"""Post-hoc scoring of served forecasts against processed actuals."""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from crime_forecaster.core.config import get_city_config, get_settings
from crime_forecaster.core.contracts import TimeStep
from crime_forecaster.monitoring.store import PredictionStore

logger = logging.getLogger(__name__)


def _period_availability_date(
    period_start: pd.Series,
    time_step: TimeStep,
    reporting_lag_days: int,
) -> pd.Series:
    if time_step == TimeStep.WEEK:
        return period_start + pd.Timedelta(days=7 + reporting_lag_days)
    if time_step == TimeStep.MONTH:
        return period_start + pd.DateOffset(months=1) + pd.Timedelta(days=reporting_lag_days)
    raise ValueError(f"Unsupported time step: {time_step}")


def score_predictions(
    predictions: pd.DataFrame,
    actuals: pd.DataFrame,
    *,
    time_step: TimeStep,
    reporting_lag_days: int,
    as_of: date,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Join mature forecasts to actual counts and calculate post-hoc error metrics."""
    required_prediction_columns = {
        "period_start",
        "area_id",
        "crime_family",
        "predicted_count",
    }
    missing_prediction_columns = required_prediction_columns.difference(predictions.columns)
    if missing_prediction_columns:
        raise ValueError(
            f"Prediction data is missing columns: {sorted(missing_prediction_columns)}"
        )
    required_actual_columns = {"period_start", "area_id", "crime_family", "incident_count"}
    missing_actual_columns = required_actual_columns.difference(actuals.columns)
    if missing_actual_columns:
        raise ValueError(f"Actual data is missing columns: {sorted(missing_actual_columns)}")
    if reporting_lag_days < 0:
        raise ValueError("reporting_lag_days cannot be negative")

    prediction_rows = predictions.copy().reset_index(drop=True)
    prediction_rows["period_start"] = pd.to_datetime(
        prediction_rows["period_start"], errors="raise"
    ).dt.normalize()
    prediction_rows["area_id"] = prediction_rows["area_id"].astype(str)
    prediction_rows["_prediction_order"] = np.arange(len(prediction_rows))

    cutoff = pd.Timestamp(as_of)
    availability_date = _period_availability_date(
        prediction_rows["period_start"],
        time_step,
        reporting_lag_days,
    )
    mature_mask = availability_date <= cutoff
    mature_predictions = prediction_rows.loc[mature_mask].copy()

    actual_rows = actuals.copy()
    actual_rows["period_start"] = pd.to_datetime(
        actual_rows["period_start"], errors="raise"
    ).dt.normalize()
    actual_rows["area_id"] = actual_rows["area_id"].astype(str)
    if "city" in actual_rows.columns and "city" in predictions.columns and not predictions.empty:
        cities = predictions["city"].dropna().unique()
        if len(cities) == 1:
            actual_rows = actual_rows[actual_rows["city"] == cities[0]]

    actual_rows["incident_count"] = pd.to_numeric(actual_rows["incident_count"], errors="raise")
    actual_by_family = (
        actual_rows.groupby(["area_id", "period_start", "crime_family"], as_index=False)[
            "incident_count"
        ]
        .sum()
        .rename(columns={"incident_count": "actual_count"})
    )
    actual_all_families = (
        actual_by_family.groupby(["area_id", "period_start"], as_index=False)["actual_count"]
        .sum()
    )

    all_family_mask = mature_predictions["crime_family"] == "all"
    all_family_predictions = mature_predictions.loc[all_family_mask].merge(
        actual_all_families,
        on=["area_id", "period_start"],
        how="left",
        validate="many_to_one",
    )
    family_predictions = mature_predictions.loc[~all_family_mask].merge(
        actual_by_family,
        on=["area_id", "period_start", "crime_family"],
        how="left",
        validate="many_to_one",
    )
    scored_rows = pd.concat(
        [all_family_predictions, family_predictions],
        ignore_index=True,
    ).sort_values("_prediction_order")
    scored_rows["error"] = scored_rows["predicted_count"] - scored_rows["actual_count"]
    scored_rows["absolute_error"] = scored_rows["error"].abs()
    scored_rows["squared_error"] = scored_rows["error"] ** 2
    scored_rows = scored_rows.drop(columns="_prediction_order")

    matched = scored_rows.dropna(subset=["actual_count"])
    mae: float | None
    rmse: float | None
    mean_error: float | None
    if not matched.empty:
        mae = float(matched["absolute_error"].mean())
        rmse = float(np.sqrt(matched["squared_error"].mean()))
        mean_error = float(matched["error"].mean())
    else:
        mae = rmse = mean_error = None

    summary: dict[str, Any] = {
        "predictions": len(prediction_rows),
        "not_yet_matured": int((~mature_mask).sum()),
        "matured": int(mature_mask.sum()),
        "scored": len(matched),
        "missing_actuals": int(scored_rows["actual_count"].isna().sum()),
        "mae": mae,
        "rmse": rmse,
        "mean_error": mean_error,
    }
    return scored_rows, summary


def run_scoring(
    city: str,
    *,
    as_of: date,
    output_path: Path | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Load stored forecasts and processed actuals, score, and write a CSV."""
    settings = get_settings()
    city_config = get_city_config(city, settings.configs_dir)
    actuals_path = settings.data_dir / "processed" / f"{city}.parquet"
    if not actuals_path.is_file():
        raise FileNotFoundError(f"Processed actuals not found: {actuals_path}")

    predictions = PredictionStore(settings.data_dir / "predictions").load_predictions(city)
    if predictions.empty:
        raise ValueError(f"No stored predictions found for city '{city}'")

    actuals = pd.read_parquet(actuals_path)
    scored_rows, summary = score_predictions(
        predictions,
        actuals,
        time_step=city_config.time_step,
        reporting_lag_days=city_config.reporting_lag_days,
        as_of=as_of,
    )
    target_path = output_path or (
        settings.data_dir / "predictions" / city / "posthoc_scores.csv"
    )
    target_path.parent.mkdir(parents=True, exist_ok=True)
    scored_rows.to_csv(target_path, index=False)
    return target_path, summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score mature stored forecasts against processed actual counts."
    )
    parser.add_argument("--city", default="chicago", help="Configured city key (default: chicago)")
    parser.add_argument(
        "--as-of",
        type=date.fromisoformat,
        default=datetime.now(UTC).date(),
        help="Treat actuals as available through this date (YYYY-MM-DD; defaults to UTC today)",
    )
    parser.add_argument("--output", type=Path, default=None, help="Optional scored CSV output path")
    args = parser.parse_args()

    output_path, summary = run_scoring(args.city, as_of=args.as_of, output_path=args.output)
    print(json.dumps({"city": args.city, "output": str(output_path), **summary}, indent=2))


if __name__ == "__main__":
    main()
