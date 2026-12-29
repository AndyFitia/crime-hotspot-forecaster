"""Data drift detection via Evidently AI (with fast KS-test fallback for slim runtimes)."""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
from scipy.stats import ks_2samp

from crime_forecaster.core.contracts import TimeStep

logger = logging.getLogger(__name__)

CALENDAR_CLOCK_FEATURES: frozenset[str] = frozenset(
    {"month", "period_sin", "period_cos", "has_public_holiday"}
)
CITY_LEVEL_WEATHER_FEATURES: frozenset[str] = frozenset({"temp_mean_c", "precip_sum_mm"})


def select_yoy_monitoring_windows(
    featured: pd.DataFrame,
    *,
    time_step: TimeStep,
    window_periods: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select season-matched year-over-year reference and current windows.

    Falls back to a 75%/25% chronological split when fewer than 4 reference periods
    are available in the year-ago window.
    """
    win = window_periods or (12 if time_step == TimeStep.WEEK else 6)
    period_dates = pd.to_datetime(featured["period_start"]).dt.date
    periods = sorted(period_dates.unique())
    if not periods:
        return featured.iloc[0:0].copy(), featured.iloc[0:0].copy()

    cur_periods = periods[-win:]
    cur_start, cur_end = cur_periods[0], cur_periods[-1]
    if time_step == TimeStep.WEEK:
        ref_start = cur_start - timedelta(days=364)
        ref_end = cur_end - timedelta(days=364)
    elif time_step == TimeStep.MONTH:
        ref_start = date(cur_start.year - 1, cur_start.month, 1)
        ref_end = date(cur_end.year - 1, cur_end.month, 1)
    else:
        raise ValueError(f"Unsupported time_step: {time_step}")

    cur_df = featured.loc[(period_dates >= cur_start) & (period_dates <= cur_end)]
    ref_df = featured.loc[(period_dates >= ref_start) & (period_dates <= ref_end)]
    if ref_end >= cur_start or period_dates.loc[ref_df.index].nunique() < 4 or cur_df.empty:
        cutoff = periods[int(len(periods) * 0.75)]
        ref_df = featured.loc[period_dates <= cutoff]
        cur_df = featured.loc[period_dates > cutoff]
    return ref_df, cur_df


def compute_feature_drift_share(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    feature_columns: Sequence[str],
    p_value_threshold: float = 0.05,
    html_report_path: Path | None = None,
    *,
    min_ks_stat: float = 0.0,
    deduplicate_by_period_columns: Sequence[str] = (),
) -> tuple[float, dict[str, float]]:
    """Compare reference vs current feature distributions and return (drift_share, p_values).

    Generates an Evidently HTML report when `evidently` is installed and
    `html_report_path` is provided; always computes per-feature KS p-values.
    """
    valid_cols = [
        c for c in feature_columns if c in reference_df.columns and c in current_df.columns
    ]
    if not valid_cols or reference_df.empty or current_df.empty:
        return 0.0, {}

    dedup_set = set(deduplicate_by_period_columns)
    can_dedup = "period_start" in reference_df.columns and "period_start" in current_df.columns

    p_values: dict[str, float] = {}
    drifted_count = 0
    for col in valid_cols:
        if can_dedup and col in dedup_set:
            ref_series = reference_df[["period_start", col]].drop_duplicates(
                subset=["period_start"]
            )[col]
            cur_series = current_df[["period_start", col]].drop_duplicates(subset=["period_start"])[
                col
            ]
        else:
            ref_series = reference_df[col]
            cur_series = current_df[col]
        ref_vals = ref_series.dropna().to_numpy(dtype=float)
        cur_vals = cur_series.dropna().to_numpy(dtype=float)
        if ref_vals.size < 2 or cur_vals.size < 2:
            continue
        ks_stat, p_val = ks_2samp(ref_vals, cur_vals)
        p_values[col] = round(float(p_val), 6)
        if p_val < p_value_threshold and float(ks_stat) >= min_ks_stat:
            drifted_count += 1

    drift_share = drifted_count / len(p_values) if p_values else 0.0

    if html_report_path is not None:
        try:
            from evidently.metric_preset import DataDriftPreset
            from evidently.report import Report

            report = Report(metrics=[DataDriftPreset()])
            report.run(reference_data=reference_df[valid_cols], current_data=current_df[valid_cols])
            html_report_path.parent.mkdir(parents=True, exist_ok=True)
            report.save_html(str(html_report_path))
            logger.info("Saved Evidently drift report to %s", html_report_path)
        except ImportError:
            logger.info("Evidently not installed; skipping HTML report export.")

    return drift_share, p_values


def load_live_and_reference_mae(
    scores_csv: Path,
    metadata_path: Path,
) -> tuple[float | None, float | None]:
    """Load live MAE from post-hoc scores CSV and reference val MAE from model metadata."""
    scores_df = pd.read_csv(scores_csv)
    if "absolute_error" not in scores_df.columns:
        raise ValueError(f"Scores CSV missing required 'absolute_error' column: {scores_csv}")

    abs_err = pd.to_numeric(scores_df["absolute_error"], errors="coerce").dropna()
    live_mae = float(abs_err.mean()) if not abs_err.empty else None

    reference_mae: float | None = None
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        val_metrics = metadata.get("val_metrics")
        if isinstance(val_metrics, dict) and val_metrics.get("mae") is not None:
            reference_mae = float(val_metrics["mae"])

    return live_mae, reference_mae


def evaluate_city_drift(
    *,
    city: str,
    source_df: pd.DataFrame,
    country_code: str,
    ref_end: pd.Timestamp,
    cur_start: pd.Timestamp,
    monitoring_config: dict[str, Any],
    report_path: Path | None = None,
    ref_start: pd.Timestamp | None = None,
    cur_end: pd.Timestamp | None = None,
    weather_path: Path | None = None,
    live_mae: float | None = None,
    reference_mae: float | None = None,
    feature_columns: Sequence[str] | None = None,
    min_ks_stat: float = 0.0,
    deduplicate_by_period_columns: Sequence[str] = (),
) -> dict[str, Any]:
    """Evaluate feature drift between two date windows and apply the retrain policy."""
    from crime_forecaster.features.builder import NUMERIC_FEATURE_COLUMNS, build_features
    from crime_forecaster.monitoring.trigger import evaluate_retrain_policy

    if ref_end >= cur_start:
        raise ValueError("ref_end must be earlier than cur_start")
    if ref_start is not None and ref_start > ref_end:
        raise ValueError("ref_start must be on or before ref_end")
    if cur_end is not None and cur_end < cur_start:
        raise ValueError("cur_end must be on or after cur_start")

    featured = build_features(
        source_df,
        country_code=country_code,
        weather_path=weather_path,
    )
    period_starts = pd.to_datetime(featured["period_start"])

    ref_mask = period_starts <= ref_end
    if ref_start is not None:
        ref_mask &= period_starts >= ref_start

    cur_mask = period_starts >= cur_start
    if cur_end is not None:
        cur_mask &= period_starts <= cur_end

    reference_df = featured.loc[ref_mask].copy()
    current_df = featured.loc[cur_mask].copy()
    if reference_df.empty or current_df.empty:
        raise ValueError("Date ranges must each include at least one featured observation")

    resolved_cols: Sequence[str] = (
        feature_columns
        if feature_columns is not None
        else (*NUMERIC_FEATURE_COLUMNS, "incident_count")
    )
    extra_kwargs: dict[str, Any] = {}
    if min_ks_stat > 0.0 or bool(deduplicate_by_period_columns):
        extra_kwargs["min_ks_stat"] = min_ks_stat
        extra_kwargs["deduplicate_by_period_columns"] = deduplicate_by_period_columns
    drift_share, p_values = compute_feature_drift_share(
        reference_df,
        current_df,
        resolved_cols,
        p_value_threshold=float(monitoring_config.get("p_value_threshold", 0.05)),
        html_report_path=report_path,
        **extra_kwargs,
    )
    status = evaluate_retrain_policy(
        city=city,
        drifted_feature_share=drift_share,
        live_mae=live_mae,
        reference_mae=reference_mae,
        mae_degradation_ratio_threshold=float(monitoring_config["mae_degradation_ratio_threshold"]),
        drift_share_threshold=float(monitoring_config["drift_share_threshold"]),
        report_url=report_path.as_posix() if report_path is not None else None,
    )
    summary: dict[str, Any] = status.model_dump(mode="json")
    summary["p_values"] = p_values
    if ref_start is not None:
        summary["reference_period_start"] = ref_start.date().isoformat()
    summary["reference_period_end"] = ref_end.date().isoformat()
    summary["current_period_start"] = cur_start.date().isoformat()
    if cur_end is not None:
        summary["current_period_end"] = cur_end.date().isoformat()
    return summary


def main() -> None:
    """Run the offline city drift report and retrain-trigger policy CLI."""
    from crime_forecaster.core.config import (
        get_city_config,
        get_settings,
        load_pipeline_config,
    )

    parser = argparse.ArgumentParser(description="Compare processed city data for feature drift.")
    parser.add_argument(
        "--city",
        default=None,
        help="Configured city and parquet filename (defaults to pipeline YAML)",
    )
    parser.add_argument("--ref-start", default=None, help="Optional reference start (YYYY-MM-DD)")
    parser.add_argument("--ref-end", default=None, help="Reference period end (YYYY-MM-DD)")
    parser.add_argument("--cur-start", default=None, help="Current period start (YYYY-MM-DD)")
    parser.add_argument("--cur-end", default=None, help="Optional current end (YYYY-MM-DD)")
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Optional input Parquet path (defaults to data/processed/<city>.parquet)",
    )
    parser.add_argument(
        "--weather",
        type=Path,
        default=None,
        help="Optional weather Parquet path (defaults to data/processed/<city>_weather.parquet)",
    )
    parser.add_argument(
        "--scores-csv",
        type=Path,
        default=None,
        help="Optional posthoc_scores.csv path to include live vs reference MAE in trigger policy",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="JSON summary path (HTML report is written beside it)",
    )
    args = parser.parse_args()

    settings = get_settings()
    pipeline_config = load_pipeline_config(settings.configs_dir)
    monitoring_config = pipeline_config["monitoring"]
    city = args.city or pipeline_config["pipeline"]["default_city"]
    ref_start = pd.Timestamp(args.ref_start) if args.ref_start else None
    ref_end = pd.Timestamp(args.ref_end or monitoring_config["reference_period_end"])
    cur_start = pd.Timestamp(args.cur_start or monitoring_config["current_period_start"])
    cur_end = pd.Timestamp(args.cur_end) if args.cur_end else None

    if ref_end >= cur_start:
        parser.error("--ref-end must be earlier than --cur-start")
    if ref_start is not None and ref_start > ref_end:
        parser.error("--ref-start must be on or before --ref-end")
    if cur_end is not None and cur_end < cur_start:
        parser.error("--cur-end must be on or after --cur-start")

    input_path = args.data or (settings.data_dir / "processed" / f"{city}.parquet")
    if not input_path.is_file():
        parser.error(f"Processed data file not found: {input_path}")

    weather_path: Path | None
    if args.weather is not None:
        if not args.weather.is_file():
            parser.error(f"Weather data file not found: {args.weather}")
        weather_path = args.weather
    else:
        weather_candidate = settings.data_dir / "processed" / f"{city}_weather.parquet"
        weather_path = weather_candidate if weather_candidate.is_file() else None

    live_mae: float | None = None
    reference_mae: float | None = None
    if args.scores_csv is not None:
        if not args.scores_csv.is_file():
            parser.error(f"Scores CSV file not found: {args.scores_csv}")
        metadata_path = settings.artifacts_dir / "models" / city / "metadata.json"
        live_mae, reference_mae = load_live_and_reference_mae(args.scores_csv, metadata_path)

    city_config = get_city_config(city, settings.configs_dir)
    source_df = pd.read_parquet(input_path)
    output_path = args.output or (
        settings.artifacts_dir / "reports" / f"{city}_drift_{ref_end.year}_vs_{cur_start.year}.json"
    )
    report_path = (
        output_path.with_suffix(".html")
        if args.output is not None
        else (
            settings.artifacts_dir
            / "reports"
            / f"{city}_drift_{ref_end.year}_vs_{cur_start.year}.html"
        )
    )

    try:
        summary = evaluate_city_drift(
            city=city,
            source_df=source_df,
            country_code=city_config.country_code,
            ref_start=ref_start,
            ref_end=ref_end,
            cur_start=cur_start,
            cur_end=cur_end,
            monitoring_config=monitoring_config,
            report_path=report_path,
            weather_path=weather_path,
            live_mae=live_mae,
            reference_mae=reference_mae,
        )
    except ValueError as exc:
        parser.error(str(exc))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
