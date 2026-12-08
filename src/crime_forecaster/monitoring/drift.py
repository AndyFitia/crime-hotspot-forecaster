"""Data drift detection and Evidently report generation."""

from __future__ import annotations

import json
import logging
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, TypedDict, cast
from uuid import uuid4

import pandas as pd
from fastapi import UploadFile
from scipy.stats import ks_2samp

logger = logging.getLogger(__name__)

ReportType = Literal["predictions", "processed"]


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
        from evidently import Report
        from evidently.presets import DataDriftPreset
    except ImportError as exc:
        raise ImportError("Evidently is required to create drift reports") from exc

    report = Report(metrics=[DataDriftPreset()])
    return report.run(
        current_data=current_df[list(feature_columns)],
        reference_data=reference_df[list(feature_columns)],
    )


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
            report = _create_evidently_report(reference_df, current_df, valid_cols)
        except ImportError:
            logger.info("Evidently not installed; skipping HTML report export.")
        else:
            html_report_path.parent.mkdir(parents=True, exist_ok=True)
            report.save_html(str(html_report_path))
            logger.info("Saved Evidently drift report to %s", html_report_path)

    return drift_share, p_values


def _resolve_input_file(data_dir: Path, report_type: ReportType, file_name: str) -> Path:
    data_dir = data_dir.resolve()
    base_dir = data_dir / report_type
    candidate = Path(file_name)
    if not candidate.is_absolute():
        candidate = base_dir / candidate
    candidate = candidate.resolve()

    if not candidate.is_relative_to(base_dir.resolve()):
        raise ValueError(f"File must be under data/{report_type}/")
    if not candidate.is_file():
        raise FileNotFoundError(f"Comparison file not found: {file_name}")
    return candidate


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


async def _save_upload(
    upload: UploadFile,
    report_type: ReportType,
    directory: Path,
) -> Path:
    suffix = Path(upload.filename or "").suffix.lower()
    allowed = {".jsonl", ".json"} if report_type == "predictions" else {
        ".parquet",
        ".csv",
        ".json",
    }
    if suffix not in allowed:
        raise ValueError(f"Unsupported uploaded {report_type} file format '{suffix}'")

    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="wb",
        suffix=suffix,
        prefix=f"{report_type}_",
        dir=directory,
        delete=False,
    ) as tmp:
        temp_path = Path(tmp.name)
        while True:
            chunk = await upload.read(1024 * 1024)
            if not chunk:
                break
            tmp.write(chunk)
    return temp_path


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


async def create_drift_report(
    data_dir: Path,
    report_type: str,
    reference_file: str | UploadFile,
    current_file: str | UploadFile,
) -> DriftReportResult:
    """Compare two files and save Evidently HTML and JSON reports."""
    if report_type not in {"predictions", "processed"}:
        raise ValueError("type must be either 'predictions' or 'processed'")
    typed_report_type = cast(ReportType, report_type)

    report_dir = data_dir / typed_report_type / "Report"
    report_dir.mkdir(parents=True, exist_ok=True)

    temp_paths: list[Path] = []
    try:
        if isinstance(reference_file, str) and isinstance(current_file, str):
            reference_path = _resolve_input_file(data_dir, typed_report_type, reference_file)
            current_path = _resolve_input_file(data_dir, typed_report_type, current_file)
            reference_label = reference_path.name
            current_label = current_path.name
        elif isinstance(reference_file, UploadFile) and isinstance(current_file, UploadFile):
            reference_path = await _save_upload(reference_file, typed_report_type, report_dir)
            temp_paths.append(reference_path)
            current_path = await _save_upload(current_file, typed_report_type, report_dir)
            temp_paths.append(current_path)
            reference_label = reference_file.filename or reference_path.name
            current_label = current_file.filename or current_path.name
        else:
            raise ValueError("Both comparison files must be supplied using the same input method")

        reference_df = _load_comparison_file(reference_path, typed_report_type)
        current_df = _load_comparison_file(current_path, typed_report_type)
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
        html_path = report_dir / f"{report_name}.html"
        json_path = report_dir / f"{report_name}.json"

        report = _create_evidently_report(reference_df, current_df, numeric_columns)
        report.save_html(str(html_path))
        summary = report.dict()
        json_path.write_text(json.dumps(summary, default=str), encoding="utf-8")
    finally:
        for temp_path in temp_paths:
            temp_path.unlink(missing_ok=True)

    data_dir = data_dir.resolve()
    html_relative = html_path.resolve().relative_to(data_dir).as_posix()
    json_relative = json_path.resolve().relative_to(data_dir).as_posix()
    return {
        "type": typed_report_type,
        "html_report": html_relative,
        "json_summary": json_relative,
        "reference_file": reference_label,
        "current_file": current_label,
        "summary": summary,
    }


def create_chicago_phase1_drift_report(
    data_dir: Path,
    configs_dir: Path,
) -> DriftReportResult:
    """Compare Chicago's engineered features from 2024 with those from 2025."""
    from crime_forecaster.core.config import get_city_config
    from crime_forecaster.features.builder import ALL_FEATURE_COLUMNS, build_features

    source_path = data_dir / "processed" / "chicago.parquet"
    if not source_path.is_file():
        raise FileNotFoundError(f"Processed Chicago data not found: {source_path}")

    city_config = get_city_config("chicago", configs_dir)
    canonical_df = pd.read_parquet(source_path)
    featured_df = build_features(canonical_df, country_code=city_config.country_code)
    if featured_df.empty:
        raise ValueError("Processed Chicago data contains no feature rows")

    period_years = pd.to_datetime(featured_df["period_start"]).dt.year
    reference_df = featured_df.loc[period_years == 2024]
    current_df = featured_df.loc[period_years == 2025]
    if reference_df.empty or current_df.empty:
        raise ValueError("Chicago feature data must contain rows for both 2024 and 2025")

    feature_columns = [
        column
        for column in ALL_FEATURE_COLUMNS
        if column in reference_df.columns and column in current_df.columns
    ]
    if not feature_columns:
        raise ValueError("No model feature columns are available for drift comparison")

    report_dir = data_dir / "processed" / "Report"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_name = f"chicago_2024_vs_2025_{uuid4().hex}"
    html_path = report_dir / f"{report_name}.html"
    json_path = report_dir / f"{report_name}.json"

    report = _create_evidently_report(reference_df, current_df, feature_columns)
    report.save_html(str(html_path))
    summary = report.dict()
    json_path.write_text(json.dumps(summary, default=str), encoding="utf-8")

    resolved_data_dir = data_dir.resolve()
    return {
        "type": "processed",
        "html_report": html_path.resolve().relative_to(resolved_data_dir).as_posix(),
        "json_summary": json_path.resolve().relative_to(resolved_data_dir).as_posix(),
        "reference_file": "chicago.parquet (built features, 2024)",
        "current_file": "chicago.parquet (built features, 2025)",
        "summary": summary,
    }
