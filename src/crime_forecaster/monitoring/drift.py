"""Data drift detection via Evidently AI (with fast KS-test fallback for slim runtimes)."""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
from scipy.stats import ks_2samp

logger = logging.getLogger(__name__)


def compute_feature_drift_share(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    feature_columns: Sequence[str],
    p_value_threshold: float = 0.05,
    html_report_path: Path | None = None,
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

    p_values: dict[str, float] = {}
    drifted_count = 0
    for col in valid_cols:
        ref_vals = reference_df[col].dropna().to_numpy(dtype=float)
        cur_vals = current_df[col].dropna().to_numpy(dtype=float)
        if ref_vals.size < 2 or cur_vals.size < 2:
            continue
        _, p_val = ks_2samp(ref_vals, cur_vals)
        p_values[col] = round(float(p_val), 6)
        if p_val < p_value_threshold:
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


def main() -> None:
    """Run the offline 2024-vs-2025 city drift report from one CLI command."""
    from crime_forecaster.core.config import (
        get_city_config,
        get_settings,
        load_pipeline_config,
    )
    from crime_forecaster.features.builder import NUMERIC_FEATURE_COLUMNS, build_features
    from crime_forecaster.monitoring.trigger import evaluate_retrain_policy

    parser = argparse.ArgumentParser(description="Compare processed city data for feature drift.")
    parser.add_argument(
        "--city",
        default=None,
        help="Configured city and parquet filename (defaults to pipeline YAML)",
    )
    parser.add_argument("--ref-end", default=None, help="Reference period end (YYYY-MM-DD)")
    parser.add_argument("--cur-start", default=None, help="Current period start (YYYY-MM-DD)")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="JSON summary path (HTML remains beside it)",
    )
    args = parser.parse_args()

    settings = get_settings()
    pipeline_config = load_pipeline_config(settings.configs_dir)
    monitoring_config = pipeline_config["monitoring"]
    city = args.city or pipeline_config["pipeline"]["default_city"]
    ref_end = pd.Timestamp(args.ref_end or monitoring_config["reference_period_end"])
    cur_start = pd.Timestamp(args.cur_start or monitoring_config["current_period_start"])
    if ref_end >= cur_start:
        parser.error("--ref-end must be earlier than --cur-start")

    input_path = settings.data_dir / "processed" / f"{city}.parquet"
    if not input_path.is_file():
        parser.error(f"Processed data file not found: {input_path}")

    city_config = get_city_config(city, settings.configs_dir)
    source_df = pd.read_parquet(input_path)
    weather_candidate = settings.data_dir / "processed" / f"{city}_weather.parquet"
    weather_path = weather_candidate if weather_candidate.is_file() else None
    featured = build_features(
        source_df,
        country_code=city_config.country_code,
        weather_path=weather_path,
    )
    period_starts = pd.to_datetime(featured["period_start"])
    reference_df = featured.loc[period_starts <= ref_end].copy()
    current_df = featured.loc[period_starts >= cur_start].copy()
    if reference_df.empty or current_df.empty:
        parser.error("Date ranges must each include at least one featured observation")

    report_path = (
        settings.artifacts_dir / "reports" / f"{city}_drift_{ref_end.year}_vs_{cur_start.year}.html"
    )
    feature_columns = (*NUMERIC_FEATURE_COLUMNS, "incident_count")
    drift_share, p_values = compute_feature_drift_share(
        reference_df,
        current_df,
        feature_columns,
        p_value_threshold=float(monitoring_config.get("p_value_threshold", 0.05)),
        html_report_path=report_path,
    )
    status = evaluate_retrain_policy(
        city=city,
        drifted_feature_share=drift_share,
        live_mae=None,
        reference_mae=None,
        mae_degradation_ratio_threshold=float(monitoring_config["mae_degradation_ratio_threshold"]),
        drift_share_threshold=float(monitoring_config["drift_share_threshold"]),
        report_url=report_path.as_posix(),
    )
    output_path = args.output or (
        settings.artifacts_dir / "reports" / f"{city}_drift_{ref_end.year}_vs_{cur_start.year}.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary = status.model_dump(mode="json")
    summary["p_values"] = p_values
    summary["reference_period_end"] = ref_end.date().isoformat()
    summary["current_period_start"] = cur_start.date().isoformat()
    output_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
