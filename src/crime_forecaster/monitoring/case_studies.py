"""Reproducible runner for the 4 Stage 9 Evidently AI drift case studies."""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv

from crime_forecaster.core.config import get_city_config, get_settings, load_pipeline_config
from crime_forecaster.core.exceptions import SchemaDriftError
from crime_forecaster.core.logging import configure_logging
from crime_forecaster.data.validation import validate_raw_source_schema
from crime_forecaster.monitoring.drift import evaluate_city_drift

logger = logging.getLogger(__name__)

SEASONAL_FEATURES: frozenset[str] = frozenset(
    {
        "temp_mean_c",
        "precip_sum_mm",
        "month",
        "period_sin",
        "period_cos",
        "has_public_holiday",
    }
)


def _window_incident_means(
    source_df: pd.DataFrame,
    ref_start: pd.Timestamp,
    ref_end: pd.Timestamp,
    cur_start: pd.Timestamp,
    cur_end: pd.Timestamp,
) -> dict[str, float | None]:
    dates = pd.to_datetime(source_df["period_start"])
    ref_vals = pd.to_numeric(
        source_df.loc[(dates >= ref_start) & (dates <= ref_end), "incident_count"],
        errors="coerce",
    ).dropna()
    cur_vals = pd.to_numeric(
        source_df.loc[(dates >= cur_start) & (dates <= cur_end), "incident_count"],
        errors="coerce",
    ).dropna()
    ref_mean = float(ref_vals.mean()) if not ref_vals.empty else None
    cur_mean = float(cur_vals.mean()) if not cur_vals.empty else None
    change_pct: float | None = None
    if ref_mean is not None and cur_mean is not None and ref_mean > 0:
        change_pct = round(((cur_mean - ref_mean) / ref_mean) * 100.0, 2)
    return {
        "mean_incident_count_ref": round(ref_mean, 4) if ref_mean is not None else None,
        "mean_incident_count_cur": round(cur_mean, 4) if cur_mean is not None else None,
        "incident_count_change_pct": change_pct,
    }


def _drifted_feature_names(summary: dict[str, Any], threshold: float) -> list[str]:
    p_values = summary.get("p_values", {})
    if not isinstance(p_values, dict):
        return []
    return sorted(str(name) for name, p_val in p_values.items() if float(p_val) < threshold)


def run_gradual_drift_case(
    *,
    city: str,
    source_df: pd.DataFrame,
    country_code: str,
    monitoring_config: dict[str, Any],
    reports_dir: Path,
    weather_path: Path | None = None,
) -> dict[str, Any]:
    """Case 1: Gradual drift (Chicago 2024 vs. 2025)."""
    ref_start, ref_end = pd.Timestamp("2024-01-01"), pd.Timestamp("2024-12-31")
    cur_start, cur_end = pd.Timestamp("2025-01-01"), pd.Timestamp("2025-12-31")
    report_path = reports_dir / "case1_gradual_drift_2024_vs_2025.html"
    p_thresh = float(monitoring_config.get("p_value_threshold", 0.05))

    result = evaluate_city_drift(
        city=city,
        source_df=source_df,
        country_code=country_code,
        ref_start=ref_start,
        ref_end=ref_end,
        cur_start=cur_start,
        cur_end=cur_end,
        monitoring_config=monitoring_config,
        report_path=report_path,
        weather_path=weather_path,
    )
    return {
        "case": "gradual_drift_2024_vs_2025",
        "status": "completed",
        **_window_incident_means(source_df, ref_start, ref_end, cur_start, cur_end),
        "drifted_features": _drifted_feature_names(result, p_thresh),
        **result,
    }


def run_sudden_covid_case(
    *,
    city: str,
    source_df: pd.DataFrame,
    country_code: str,
    monitoring_config: dict[str, Any],
    reports_dir: Path,
    weather_path: Path | None = None,
) -> dict[str, Any]:
    """Case 2: Sudden drift (pre-COVID 2019-2020 vs. March-December 2020 lockdowns)."""
    ref_start, ref_end = pd.Timestamp("2019-01-01"), pd.Timestamp("2020-02-29")
    cur_start, cur_end = pd.Timestamp("2020-03-01"), pd.Timestamp("2020-12-31")
    report_path = reports_dir / "case2_sudden_drift_2020_covid.html"
    p_thresh = float(monitoring_config.get("p_value_threshold", 0.05))

    result = evaluate_city_drift(
        city=city,
        source_df=source_df,
        country_code=country_code,
        ref_start=ref_start,
        ref_end=ref_end,
        cur_start=cur_start,
        cur_end=cur_end,
        monitoring_config=monitoring_config,
        report_path=report_path,
        weather_path=weather_path,
    )
    return {
        "case": "sudden_drift_2020_covid",
        "status": "completed",
        **_window_incident_means(source_df, ref_start, ref_end, cur_start, cur_end),
        "drifted_features": _drifted_feature_names(result, p_thresh),
        **result,
    }


def run_la_schema_drift_case() -> dict[str, Any]:
    """Case 3: Schema drift guard (LAPD March 2024 UCR -> NIBRS column change)."""
    expected_ucr_columns = ["area", "date_occ", "crm_cd_desc"]
    nibrs_sample = pd.DataFrame(
        {
            "nibrs_area_code": ["1", "2"],
            "nibrs_incident_ts": ["2024-03-08T10:00:00", "2024-03-09T14:30:00"],
            "nibrs_offense": ["THEFT", "ASSAULT"],
        }
    )

    try:
        validate_raw_source_schema(
            nibrs_sample,
            expected_columns=expected_ucr_columns,
            city="los_angeles",
        )
    except SchemaDriftError as exc:
        return {
            "case": "schema_drift_la_ucr_to_nibrs",
            "status": "completed",
            "schema_drift_caught": True,
            "error_type": type(exc).__name__,
            "error_message": str(exc),
            "expected_columns": expected_ucr_columns,
            "observed_columns": sorted(nibrs_sample.columns.tolist()),
            "stage_blocked": "stage_1_ingestion",
        }

    return {
        "case": "schema_drift_la_ucr_to_nibrs",
        "status": "completed",
        "schema_drift_caught": False,
        "error_type": None,
        "error_message": None,
        "expected_columns": expected_ucr_columns,
        "observed_columns": sorted(nibrs_sample.columns.tolist()),
        "stage_blocked": None,
    }


def run_seasonality_case(
    *,
    city: str,
    source_df: pd.DataFrame,
    country_code: str,
    monitoring_config: dict[str, Any],
    reports_dir: Path,
    weather_path: Path | None = None,
) -> dict[str, Any]:
    """Case 4: Seasonality check (Summer 2024 vs. Winter 2024-2025 false-alarm analysis)."""
    ref_start, ref_end = pd.Timestamp("2024-06-01"), pd.Timestamp("2024-08-31")
    cur_start, cur_end = pd.Timestamp("2024-12-01"), pd.Timestamp("2025-02-28")
    report_path = reports_dir / "case4_seasonality_summer_vs_winter.html"
    p_thresh = float(monitoring_config.get("p_value_threshold", 0.05))

    result = evaluate_city_drift(
        city=city,
        source_df=source_df,
        country_code=country_code,
        ref_start=ref_start,
        ref_end=ref_end,
        cur_start=cur_start,
        cur_end=cur_end,
        monitoring_config=monitoring_config,
        report_path=report_path,
        weather_path=weather_path,
    )
    drifted = _drifted_feature_names(result, p_thresh)
    seasonal_drifted = [f for f in drifted if f in SEASONAL_FEATURES]
    count_and_lag_drifted = [f for f in drifted if f not in SEASONAL_FEATURES]

    return {
        "case": "seasonality_summer_vs_winter",
        "status": "completed",
        **_window_incident_means(source_df, ref_start, ref_end, cur_start, cur_end),
        "drifted_features": drifted,
        "seasonal_features_drifted": seasonal_drifted,
        "count_and_lag_features_drifted": count_and_lag_drifted,
        "false_alarm_analysis": (
            "Raw univariate Summer-vs-Winter KS tests flag expected seasonal shifts across "
            "calendar, weather, and incident-count features even when a model accounts for "
            "seasonality. Pair drift alerts with year-over-year reference windows and live "
            "MAE degradation confirmation before triggering retraining."
        ),
        **result,
    }


def _log_case_studies_to_mlflow(
    city: str,
    summary_path: Path,
    payload: dict[str, Any],
) -> None:
    """Log case study metrics, summary JSON, and HTML reports to MLflow when available."""
    try:
        import mlflow
    except ImportError:
        logger.debug("MLflow not installed; skipping drift case studies logging.")
        return

    cases = payload.get("cases", {})
    try:
        mlflow.set_experiment(f"crime-forecaster-{city}")
        with mlflow.start_run(run_name=f"drift-case-studies-{city}"):
            mlflow.set_tags({"city": city, "artifact_type": "drift_case_studies"})
            metric_map: dict[str, float] = {}
            for key, metric_name in (
                ("case_1_gradual_drift", "gradual_drift_share"),
                ("case_2_sudden_covid", "covid_drift_share"),
                ("case_4_seasonality", "seasonality_drift_share"),
            ):
                case_data = cases.get(key, {})
                if (
                    isinstance(case_data, dict)
                    and case_data.get("drifted_feature_share") is not None
                ):
                    metric_map[metric_name] = float(case_data["drifted_feature_share"])

            schema_case = cases.get("case_3_schema_drift", {})
            if isinstance(schema_case, dict) and "schema_drift_caught" in schema_case:
                metric_map["schema_drift_caught"] = float(bool(schema_case["schema_drift_caught"]))

            if metric_map:
                mlflow.log_metrics(metric_map)
            mlflow.log_artifact(str(summary_path), artifact_path="monitoring")
            for case_data in cases.values():
                if not isinstance(case_data, dict):
                    continue
                report_url = case_data.get("report_url")
                if isinstance(report_url, str):
                    report_file = Path(report_url)
                    if report_file.is_file():
                        mlflow.log_artifact(str(report_file), artifact_path="monitoring")
    except Exception as exc:  # pragma: no cover
        logger.warning("MLflow tracking unavailable (%s); continuing with local reports.", exc)


def run_all_case_studies(
    *,
    city: str,
    main_df: pd.DataFrame,
    country_code: str,
    monitoring_config: dict[str, Any],
    reports_dir: Path,
    output_path: Path,
    weather_path: Path | None = None,
    covid_df: pd.DataFrame | None = None,
    covid_weather_path: Path | None = None,
    log_mlflow: bool = True,
) -> dict[str, Any]:
    """Run all 4 drift case studies, save summary JSON, and optionally log to MLflow."""
    reports_dir.mkdir(parents=True, exist_ok=True)

    case_1 = run_gradual_drift_case(
        city=city,
        source_df=main_df,
        country_code=country_code,
        monitoring_config=monitoring_config,
        reports_dir=reports_dir,
        weather_path=weather_path,
    )

    if covid_df is not None and not covid_df.empty:
        case_2 = run_sudden_covid_case(
            city=city,
            source_df=covid_df,
            country_code=country_code,
            monitoring_config=monitoring_config,
            reports_dir=reports_dir,
            weather_path=covid_weather_path,
        )
    else:
        case_2 = {
            "case": "sudden_drift_2020_covid",
            "status": "skipped_missing_data",
            "ingest_command": (
                "uv run crime-ingest --city chicago --start 2019-01-01 --end 2020-12-31 "
                "--output data/processed/chicago_covid_2019_2020.parquet"
            ),
        }

    case_3 = run_la_schema_drift_case()

    case_4 = run_seasonality_case(
        city=city,
        source_df=main_df,
        country_code=country_code,
        monitoring_config=monitoring_config,
        reports_dir=reports_dir,
        weather_path=weather_path,
    )

    payload: dict[str, Any] = {
        "city": city,
        "generated_at": datetime.now(UTC).isoformat(),
        "cases": {
            "case_1_gradual_drift": case_1,
            "case_2_sudden_covid": case_2,
            "case_3_schema_drift": case_3,
            "case_4_seasonality": case_4,
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if log_mlflow:
        _log_case_studies_to_mlflow(city=city, summary_path=output_path, payload=payload)

    return payload


def main() -> None:
    """CLI entrypoint for replaying all 4 historical drift case studies."""
    parser = argparse.ArgumentParser(
        description="Replay all 4 Evidently AI drift case studies and log summary to MLflow."
    )
    parser.add_argument("--city", default="chicago", help="Configured city key (default: chicago)")
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Optional main Parquet path (defaults to data/processed/<city>.parquet)",
    )
    parser.add_argument(
        "--covid-data",
        type=Path,
        default=None,
        help="Optional 2019-2020 COVID slice Parquet path",
    )
    parser.add_argument(
        "--covid-weather",
        type=Path,
        default=None,
        help="Optional 2019-2020 COVID weather Parquet path",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Summary JSON path (defaults to artifacts/reports/drift_case_studies_summary.json)",
    )
    parser.add_argument("--no-mlflow", action="store_true", help="Skip MLflow logging")
    args = parser.parse_args()

    load_dotenv(override=False)
    settings = get_settings()
    configure_logging(settings.log_level)

    pipeline_config = load_pipeline_config(settings.configs_dir)
    monitoring_config = pipeline_config["monitoring"]
    city_config = get_city_config(args.city, settings.configs_dir)

    main_data_path = args.data or (settings.data_dir / "processed" / f"{args.city}.parquet")
    if not main_data_path.is_file():
        parser.error(f"Processed data file not found: {main_data_path}")

    weather_candidate = settings.data_dir / "processed" / f"{args.city}_weather.parquet"
    weather_path = weather_candidate if weather_candidate.is_file() else None

    covid_path = args.covid_data or (
        settings.data_dir / "processed" / "chicago_covid_2019_2020.parquet"
    )
    covid_df = pd.read_parquet(covid_path) if covid_path.is_file() else None

    covid_weather_path: Path | None = None
    if args.covid_weather is not None:
        if not args.covid_weather.is_file():
            parser.error(f"COVID weather file not found: {args.covid_weather}")
        covid_weather_path = args.covid_weather
    else:
        default_covid_weather = (
            settings.data_dir / "processed" / "chicago_covid_weather_2019_2020.parquet"
        )
        if default_covid_weather.is_file():
            covid_weather_path = default_covid_weather

    reports_dir = settings.artifacts_dir / "reports"
    output_path = args.output or (reports_dir / "drift_case_studies_summary.json")

    payload = run_all_case_studies(
        city=args.city,
        main_df=pd.read_parquet(main_data_path),
        country_code=city_config.country_code,
        monitoring_config=monitoring_config,
        reports_dir=reports_dir,
        output_path=output_path,
        weather_path=weather_path,
        covid_df=covid_df,
        covid_weather_path=covid_weather_path,
        log_mlflow=not args.no_mlflow,
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
