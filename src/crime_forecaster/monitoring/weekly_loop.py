"""Automated weekly MLOps loop runner (Stage 9 -> Stage 1 incremental refresh & drift check)."""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv

from crime_forecaster.core.config import get_city_config, get_settings, load_pipeline_config
from crime_forecaster.core.contracts import TimeStep
from crime_forecaster.core.logging import configure_logging
from crime_forecaster.data.base import get_adapter
from crime_forecaster.data.validation import (
    validate_canonical_dataframe,
    validate_weather_dataframe,
)
from crime_forecaster.data.weather import OpenMeteoWeatherClient
from crime_forecaster.features.builder import NUMERIC_FEATURE_COLUMNS
from crime_forecaster.monitoring.drift import (
    CALENDAR_CLOCK_FEATURES,
    CITY_LEVEL_WEATHER_FEATURES,
    evaluate_city_drift,
    load_live_and_reference_mae,
)
from crime_forecaster.monitoring.scoring import run_scoring

logger = logging.getLogger(__name__)


def compute_lag_safe_end_date(
    as_of: date,
    reporting_lag_days: int,
    time_step: TimeStep,
) -> date:
    """Compute the latest completed period end date respecting upstream reporting lag."""
    raw_cutoff = as_of - timedelta(days=reporting_lag_days)
    if time_step == TimeStep.WEEK:
        # Align backward to the latest completed ISO Sunday (<= raw_cutoff)
        days_since_sunday = (raw_cutoff.weekday() + 1) % 7
        return raw_cutoff - timedelta(days=days_since_sunday)
    if time_step == TimeStep.MONTH:
        if (raw_cutoff + timedelta(days=1)).day == 1:
            return raw_cutoff
        return raw_cutoff.replace(day=1) - timedelta(days=1)
    raise ValueError(f"Unsupported time_step: {time_step}")


def _write_parquet_atomic(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    try:
        df.to_parquet(tmp_path, index=False)
        tmp_path.replace(path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _next_period_start(period_start: date, time_step: TimeStep) -> date:
    if time_step == TimeStep.WEEK:
        return period_start + timedelta(days=7)
    if time_step == TimeStep.MONTH:
        if period_start.month == 12:
            return date(period_start.year + 1, 1, 1)
        return date(period_start.year, period_start.month + 1, 1)
    raise ValueError(f"Unsupported time_step: {time_step}")


def merge_incremental_canonical(
    existing_df: pd.DataFrame,
    new_df: pd.DataFrame,
    city: str,
) -> pd.DataFrame:
    """Merge refreshed canonical rows, replacing any overlapping period range atomically."""
    base = existing_df.copy()
    if not base.empty:
        base["period_start"] = pd.to_datetime(base["period_start"]).dt.date

    if new_df.empty:
        validate_canonical_dataframe(base, expected_city=city)
        return base

    incoming = new_df.copy()
    incoming["period_start"] = pd.to_datetime(incoming["period_start"]).dt.date
    overlap_start = min(incoming["period_start"])

    kept = base.loc[base["period_start"] < overlap_start] if not base.empty else base
    merged = (
        pd.concat([kept, incoming], ignore_index=True)
        .sort_values(["period_start", "area_id", "crime_family"])
        .reset_index(drop=True)
    )
    validate_canonical_dataframe(merged, expected_city=city)
    return merged


def merge_incremental_weather(
    existing_df: pd.DataFrame,
    new_df: pd.DataFrame,
    city: str,
) -> pd.DataFrame:
    """Merge refreshed weather rows, replacing any overlapping period range atomically."""
    base = existing_df.copy()
    if not base.empty:
        base["period_start"] = pd.to_datetime(base["period_start"]).dt.date

    if new_df.empty:
        validate_weather_dataframe(base, expected_city=city)
        return base

    incoming = new_df.copy()
    incoming["period_start"] = pd.to_datetime(incoming["period_start"]).dt.date
    overlap_start = min(incoming["period_start"])

    kept = base.loc[base["period_start"] < overlap_start] if not base.empty else base
    merged = (
        pd.concat([kept, incoming], ignore_index=True)
        .sort_values(["period_start"])
        .reset_index(drop=True)
    )
    validate_weather_dataframe(merged, expected_city=city)
    return merged


def refresh_city_data(
    city: str,
    as_of: date,
    *,
    data_dir: Path | None = None,
    configs_dir: Path | None = None,
) -> dict[str, Any]:
    """Incrementally fetch newly matured incidents (and weather) for a configured city."""
    settings = get_settings()
    resolved_configs_dir = configs_dir or settings.configs_dir
    resolved_data_dir = data_dir or settings.data_dir
    cfg = get_city_config(city, resolved_configs_dir)

    data_path = resolved_data_dir / "processed" / f"{city}.parquet"
    if not data_path.is_file():
        raise FileNotFoundError(f"Processed dataset not found: {data_path}")
    weather_path = resolved_data_dir / "processed" / f"{city}_weather.parquet"

    existing_df = pd.read_parquet(data_path)
    prev_max_period: date = max(pd.to_datetime(existing_df["period_start"]).dt.date)
    prev_row_count = len(existing_df)
    aligned_end = compute_lag_safe_end_date(as_of, cfg.reporting_lag_days, cfg.time_step)
    refresh_start = _next_period_start(prev_max_period, cfg.time_step)

    if refresh_start > aligned_end:
        logger.info(
            "[%s] Dataset already current through %s (lag-safe cutoff %s).",
            city,
            prev_max_period,
            aligned_end,
        )
        return {
            "aligned_end_date": aligned_end.isoformat(),
            "previous_max_period": prev_max_period.isoformat(),
            "updated_max_period": prev_max_period.isoformat(),
            "new_rows_added": 0,
            "refreshed": False,
        }

    adapter = get_adapter(cfg)
    raw_df = adapter.fetch_raw(refresh_start, aligned_end)
    if raw_df.empty:
        logger.info(
            "[%s] No new rows returned between %s and %s.",
            city,
            refresh_start,
            aligned_end,
        )
        return {
            "aligned_end_date": aligned_end.isoformat(),
            "previous_max_period": prev_max_period.isoformat(),
            "updated_max_period": prev_max_period.isoformat(),
            "new_rows_added": 0,
            "refreshed": False,
        }

    normalized_df = adapter.normalize(raw_df)
    merged_df = merge_incremental_canonical(existing_df, normalized_df, city=city)
    _write_parquet_atomic(merged_df, data_path)

    updated_max_period: date = max(pd.to_datetime(merged_df["period_start"]).dt.date)
    new_rows_added = max(0, len(merged_df) - prev_row_count)

    # Refresh weather best-effort so transient Open-Meteo lag never blocks the loop
    try:
        new_weather_df = OpenMeteoWeatherClient(cfg).fetch_and_aggregate(refresh_start, aligned_end)
        if not new_weather_df.empty:
            if weather_path.is_file():
                existing_weather = pd.read_parquet(weather_path)
                merged_weather = merge_incremental_weather(
                    existing_weather, new_weather_df, city=city
                )
            else:
                validate_weather_dataframe(new_weather_df, expected_city=city)
                merged_weather = new_weather_df.copy()
                merged_weather["period_start"] = pd.to_datetime(
                    merged_weather["period_start"]
                ).dt.date
            _write_parquet_atomic(merged_weather, weather_path)
    except Exception as exc:  # pragma: no cover
        logger.warning(
            "[%s] Weather refresh failed for %s..%s (%s); keeping existing weather snapshot.",
            city,
            refresh_start,
            aligned_end,
            exc,
        )

    logger.info(
        "[%s] Refreshed dataset %s -> %s (+%d rows).",
        city,
        prev_max_period,
        updated_max_period,
        new_rows_added,
    )
    return {
        "aligned_end_date": aligned_end.isoformat(),
        "previous_max_period": prev_max_period.isoformat(),
        "updated_max_period": updated_max_period.isoformat(),
        "new_rows_added": new_rows_added,
        "refreshed": True,
    }


def run_weekly_loop(
    city: str,
    *,
    as_of: date,
    skip_refresh: bool = False,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Run incremental refresh, optional post-hoc scoring, drift evaluation, and policy check."""
    settings = get_settings()
    cfg = get_city_config(city, settings.configs_dir)
    pipeline_config = load_pipeline_config(settings.configs_dir)
    monitoring_config = pipeline_config["monitoring"]

    data_path = settings.data_dir / "processed" / f"{city}.parquet"
    if not data_path.is_file():
        raise FileNotFoundError(f"Processed dataset not found: {data_path}")
    weather_candidate = settings.data_dir / "processed" / f"{city}_weather.parquet"
    weather_path = weather_candidate if weather_candidate.is_file() else None
    metadata_path = settings.artifacts_dir / "models" / city / "metadata.json"

    if skip_refresh:
        existing_df = pd.read_parquet(data_path)
        max_period: date = max(pd.to_datetime(existing_df["period_start"]).dt.date)
        aligned_end = compute_lag_safe_end_date(as_of, cfg.reporting_lag_days, cfg.time_step)
        refresh_stats: dict[str, Any] = {
            "aligned_end_date": aligned_end.isoformat(),
            "previous_max_period": max_period.isoformat(),
            "updated_max_period": max_period.isoformat(),
            "new_rows_added": 0,
            "refreshed": False,
        }
    else:
        refresh_stats = refresh_city_data(
            city,
            as_of=as_of,
            data_dir=settings.data_dir,
            configs_dir=settings.configs_dir,
        )
        weather_path = weather_candidate if weather_candidate.is_file() else None

    live_mae: float | None = None
    reference_mae: float | None = None
    predictions_jsonl = settings.data_dir / "predictions" / f"{city}_predictions.jsonl"
    if predictions_jsonl.is_file() and predictions_jsonl.stat().st_size > 0:
        scores_csv, score_summary = run_scoring(city, as_of=as_of)
        live_mae, reference_mae = load_live_and_reference_mae(scores_csv, metadata_path)
        logger.info("[%s] Post-hoc scoring completed: %s", city, score_summary)
    else:
        logger.info(
            "[%s] No stored predictions at %s; evaluating drift without live MAE.",
            city,
            predictions_jsonl,
        )

    ref_end_raw = str(monitoring_config["reference_period_end"])
    if metadata_path.is_file():
        meta = json.loads(metadata_path.read_text(encoding="utf-8"))
        if meta.get("train_end"):
            ref_end_raw = str(meta["train_end"])

    ref_end = pd.Timestamp(ref_end_raw)
    cur_start = ref_end + pd.Timedelta(days=1)

    reports_dir = settings.artifacts_dir / "reports"
    summary_path = output_path or (reports_dir / f"weekly_{city}_loop_summary.json")
    report_path = reports_dir / f"weekly_{city}_drift.html"

    source_df = pd.read_parquet(data_path)
    source_dates = pd.to_datetime(source_df["period_start"]).dt.date
    unique_periods = sorted(source_dates.unique())
    win = int(
        monitoring_config.get("yoy_window_weeks", 12)
        if cfg.time_step == TimeStep.WEEK
        else monitoring_config.get("yoy_window_months", 6)
    )
    ref_start_ts: pd.Timestamp | None = None
    cur_end_ts: pd.Timestamp | None = None
    if unique_periods:
        cur_periods = unique_periods[-win:]
        cur_start_d, cur_end_d = cur_periods[0], cur_periods[-1]
        if cfg.time_step == TimeStep.WEEK:
            yoy_ref_start = cur_start_d - timedelta(days=364)
            yoy_ref_end = cur_end_d - timedelta(days=364)
        else:
            yoy_ref_start = date(cur_start_d.year - 1, cur_start_d.month, 1)
            yoy_ref_end = date(cur_end_d.year - 1, cur_end_d.month, 1)
        ref_period_count = sum(1 for p in unique_periods if yoy_ref_start <= p <= yoy_ref_end)
        if yoy_ref_end < cur_start_d and ref_period_count >= 4:
            ref_start_ts = pd.Timestamp(yoy_ref_start)
            ref_end = pd.Timestamp(yoy_ref_end)
            cur_start = pd.Timestamp(cur_start_d)
            cur_end_ts = pd.Timestamp(cur_end_d)

    monitored_cols = tuple(
        c for c in (*NUMERIC_FEATURE_COLUMNS, "incident_count") if c not in CALENDAR_CLOCK_FEATURES
    )
    drift_summary = evaluate_city_drift(
        city=city,
        source_df=source_df,
        country_code=cfg.country_code,
        ref_start=ref_start_ts,
        ref_end=ref_end,
        cur_start=cur_start,
        cur_end=cur_end_ts,
        monitoring_config=monitoring_config,
        report_path=report_path,
        weather_path=weather_path,
        live_mae=live_mae,
        reference_mae=reference_mae,
        feature_columns=monitored_cols,
        min_ks_stat=float(monitoring_config.get("min_ks_stat_threshold", 0.08)),
        deduplicate_by_period_columns=tuple(CITY_LEVEL_WEATHER_FEATURES),
    )

    payload: dict[str, Any] = {
        "city": city,
        "as_of": as_of.isoformat(),
        **refresh_stats,
        **drift_summary,
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    """CLI entrypoint for the weekly incremental refresh and drift monitoring loop."""
    parser = argparse.ArgumentParser(
        description="Refresh newly matured city data, score predictions, and check drift."
    )
    parser.add_argument("--city", default="chicago", help="Configured city key (default: chicago)")
    parser.add_argument(
        "--as-of",
        type=date.fromisoformat,
        default=datetime.now(UTC).date(),
        help="Evaluation date (YYYY-MM-DD; defaults to UTC today)",
    )
    parser.add_argument(
        "--skip-refresh",
        action="store_true",
        help="Skip upstream API ingestion and evaluate drift on local Parquet files",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Summary JSON path (defaults to artifacts/reports/weekly_<city>_loop_summary.json)",
    )
    args = parser.parse_args()

    load_dotenv(override=False)
    settings = get_settings()
    configure_logging(settings.log_level)

    payload = run_weekly_loop(
        args.city,
        as_of=args.as_of,
        skip_refresh=args.skip_refresh,
        output_path=args.output,
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
