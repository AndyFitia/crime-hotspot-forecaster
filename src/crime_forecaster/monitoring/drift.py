"""Data drift detection via Evidently AI (with fast KS-test fallback for slim runtimes)."""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, TypedDict, cast
from uuid import uuid4

import pandas as pd
from scipy.stats import ks_2samp

logger = logging.getLogger(__name__)

ReportType = Literal["predictions", "processed"]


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


class DriftReportResult(TypedDict):
    type: ReportType
    html_report: str
    json_summary: str
    reference_file: str
    current_file: str
    summary: dict[str, object]


def _create_evidently_report(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    feature_columns: Sequence[str],
) -> Any:
    try:
        from evidently.metric_preset import DataDriftPreset
        from evidently.report import Report
    except ImportError:
        try:
            from evidently import Report  # type: ignore[no-redef,attr-defined]
            from evidently.presets import DataDriftPreset  # type: ignore[no-redef,import-not-found]
        except ImportError as exc:
            raise ImportError("Evidently is required to create drift reports") from exc

    report = Report(metrics=[DataDriftPreset()])
    result = report.run(
        current_data=current_df[list(feature_columns)],
        reference_data=reference_df[list(feature_columns)],
    )
    return result if result is not None else report


def _load_comparison_file(path: Path, report_type: ReportType) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if report_type == "predictions" and suffix == ".jsonl":
        return pd.read_json(path, lines=True)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".json":
        return pd.read_json(path)
    raise ValueError(
        f"Unsupported {report_type} file format '{suffix}'. "
        "Use .jsonl for predictions or .parquet, .csv, or .json for processed data."
    )


def _prediction_columns(df: pd.DataFrame) -> list[str]:
    preferred = [
        "predicted_count",
        "lower_bound",
        "upper_bound",
        "previous_period_count",
        "delta_pct",
        "latency_ms",
    ]
    return [column for column in preferred if column in df.columns]


def create_drift_report(
    report_type: str,
    reference_file: Path,
    current_file: Path,
    reference_label: str,
    current_label: str,
    output_dir: Path,
) -> DriftReportResult:
    """Compare two files and save Evidently HTML and JSON reports."""
    if report_type not in {"predictions", "processed"}:
        raise ValueError("type must be either 'predictions' or 'processed'")
    typed_report_type = cast(ReportType, report_type)

    output_dir.mkdir(parents=True, exist_ok=True)
    reference_df = _load_comparison_file(reference_file, typed_report_type)
    current_df = _load_comparison_file(current_file, typed_report_type)
    if typed_report_type == "predictions":
        columns = _prediction_columns(reference_df)
        columns = [column for column in columns if column in current_df.columns]
    else:
        columns = sorted(set(reference_df.columns).intersection(current_df.columns))

    numeric_columns = [
        column
        for column in columns
        if pd.api.types.is_numeric_dtype(reference_df[column])
        and pd.api.types.is_numeric_dtype(current_df[column])
        and reference_df[column].dropna().size >= 2
        and current_df[column].dropna().size >= 2
    ]
    if not numeric_columns:
        raise ValueError("No shared numeric columns are available for drift comparison")

    report_name = f"drift_report_{uuid4().hex}"
    html_path = output_dir / f"{report_name}.html"
    json_path = output_dir / f"{report_name}.json"

    report = _create_evidently_report(reference_df, current_df, numeric_columns)
    report.save_html(str(html_path))
    summary = report.as_dict() if hasattr(report, "as_dict") else report.dict()
    json_path.write_text(json.dumps(summary, default=str), encoding="utf-8")

    return {
        "type": typed_report_type,
        "html_report": html_path.as_posix(),
        "json_summary": json_path.as_posix(),
        "reference_file": reference_label,
        "current_file": current_label,
        "summary": summary,
    }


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
    featured = build_features(source_df, country_code=city_config.country_code)
    period_starts = pd.to_datetime(featured["period_start"])
    reference_df = featured.loc[period_starts <= ref_end].copy()
    current_df = featured.loc[period_starts >= cur_start].copy()
    if reference_df.empty or current_df.empty:
        parser.error("Date ranges must each include at least one featured observation")

    report_path = (
        settings.artifacts_dir
        / "reports"
        / f"{city}_drift_{ref_end.year}_vs_{cur_start.year}.html"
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
        mae_degradation_ratio_threshold=float(
            monitoring_config["mae_degradation_ratio_threshold"]
        ),
        drift_share_threshold=float(monitoring_config["drift_share_threshold"]),
        report_url=report_path.as_posix(),
    )
    output_path = args.output or (
        settings.artifacts_dir
        / "reports"
        / f"{city}_drift_{ref_end.year}_vs_{cur_start.year}.json"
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
