"""Offline CLI coverage for the city drift report command."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

from crime_forecaster.core.config import Settings, get_settings
from crime_forecaster.monitoring import case_studies, drift


def test_drift_cli_builds_report_and_prints_policy_json(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    data_dir = tmp_path / "data"
    input_path = data_dir / "processed" / "chicago.parquet"
    dates = pd.date_range("2023-01-02", "2025-12-29", freq="W-MON")
    records = [
        {
            "city": "chicago",
            "area_id": "1",
            "area_name": "Area 1",
            "period_start": period.date(),
            "time_step": "week",
            "crime_family": "all",
            "incident_count": 10 + (idx % 5) + (20 if period.year == 2025 else 0),
        }
        for idx, period in enumerate(dates)
    ]
    input_path.parent.mkdir(parents=True)
    pd.DataFrame(records).to_parquet(input_path, index=False)

    base_settings = get_settings()
    monkeypatch.setattr(
        "crime_forecaster.core.config.get_settings",
        lambda: Settings(
            data_dir=data_dir,
            artifacts_dir=tmp_path / "artifacts",
            configs_dir=base_settings.configs_dir,
        ),
    )

    def stub_compute_drift_share(
        _reference_df,
        _current_df,
        _feature_columns,
        p_value_threshold: float = 0.05,
        html_report_path: Path | None = None,
    ) -> tuple[float, dict[str, float]]:
        assert p_value_threshold == 0.05
        assert html_report_path is not None
        html_report_path.parent.mkdir(parents=True, exist_ok=True)
        html_report_path.write_text("<html>offline report</html>", encoding="utf-8")
        return 0.25, {"incident_count": 0.01}

    monkeypatch.setattr(drift, "compute_feature_drift_share", stub_compute_drift_share)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "drift",
            "--city",
            "chicago",
            "--ref-end",
            "2024-12-31",
            "--cur-start",
            "2025-01-01",
        ],
    )

    drift.main()

    policy = json.loads(capsys.readouterr().out)
    report_path = tmp_path / "artifacts" / "reports" / "chicago_drift_2024_vs_2025.html"
    json_path = tmp_path / "artifacts" / "reports" / "chicago_drift_2024_vs_2025.json"
    assert report_path.is_file()
    assert json_path.is_file()
    assert policy["city"] == "chicago"
    assert policy["report_url"] == report_path.as_posix()
    assert "drifted_feature_share" in policy


def _synthetic_weekly_city(start: str, end: str, *, spike_after: str | None = None) -> pd.DataFrame:
    dates = pd.date_range(start, end, freq="W-MON")
    cutoff = pd.Timestamp(spike_after) if spike_after else None
    records = [
        {
            "city": "chicago",
            "area_id": "1",
            "area_name": "Area 1",
            "period_start": period.date(),
            "time_step": "week",
            "crime_family": "property",
            "incident_count": 12 + (idx % 4) + (15 if cutoff and period >= cutoff else 0),
        }
        for idx, period in enumerate(dates)
    ]
    return pd.DataFrame(records)


def test_drift_cli_filters_custom_date_bounds_and_data_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    custom_data = tmp_path / "custom_chicago.parquet"
    _synthetic_weekly_city("2023-01-02", "2025-12-29").to_parquet(custom_data, index=False)
    output_json = tmp_path / "out" / "window_summary.json"

    base_settings = get_settings()
    monkeypatch.setattr(
        "crime_forecaster.core.config.get_settings",
        lambda: Settings(
            data_dir=tmp_path / "data",
            artifacts_dir=tmp_path / "artifacts",
            configs_dir=base_settings.configs_dir,
        ),
    )

    seen_bounds: dict[str, tuple[str, str]] = {}

    def capture_windows(
        reference_df: pd.DataFrame,
        current_df: pd.DataFrame,
        _feature_columns: object,
        p_value_threshold: float = 0.05,
        html_report_path: Path | None = None,
    ) -> tuple[float, dict[str, float]]:
        assert p_value_threshold == 0.05
        assert html_report_path == output_json.with_suffix(".html")
        seen_bounds["ref"] = (
            min(reference_df["period_start"]).isoformat(),
            max(reference_df["period_start"]).isoformat(),
        )
        seen_bounds["cur"] = (
            min(current_df["period_start"]).isoformat(),
            max(current_df["period_start"]).isoformat(),
        )
        return 0.1, {"incident_count": 0.42}

    monkeypatch.setattr(drift, "compute_feature_drift_share", capture_windows)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "drift",
            "--city",
            "chicago",
            "--data",
            str(custom_data),
            "--ref-start",
            "2024-06-01",
            "--ref-end",
            "2024-08-31",
            "--cur-start",
            "2024-12-01",
            "--cur-end",
            "2025-02-28",
            "--output",
            str(output_json),
        ],
    )

    drift.main()

    summary = json.loads(capsys.readouterr().out)
    assert seen_bounds["ref"][0] >= "2024-06-01"
    assert seen_bounds["ref"][1] <= "2024-08-31"
    assert seen_bounds["cur"][0] >= "2024-12-01"
    assert seen_bounds["cur"][1] <= "2025-02-28"
    assert summary["reference_period_start"] == "2024-06-01"
    assert summary["current_period_end"] == "2025-02-28"
    assert summary["should_retrain"] is False


@pytest.mark.parametrize(
    ("live_abs_errors", "expect_retrain", "expected_ratio"),
    [
        ([2.7, 2.9], False, 1.0182),
        ([3.4, 3.6], True, 1.2727),
    ],
)
def test_drift_cli_wires_scores_csv_and_metadata_mae_into_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    live_abs_errors: list[float],
    expect_retrain: bool,
    expected_ratio: float,
) -> None:
    data_dir = tmp_path / "data"
    input_path = data_dir / "processed" / "chicago.parquet"
    input_path.parent.mkdir(parents=True)
    _synthetic_weekly_city("2023-01-02", "2025-12-29").to_parquet(input_path, index=False)

    meta_path = tmp_path / "artifacts" / "models" / "chicago" / "metadata.json"
    meta_path.parent.mkdir(parents=True)
    meta_path.write_text(json.dumps({"val_metrics": {"mae": 2.75}}), encoding="utf-8")

    scores_csv = tmp_path / "posthoc_scores.csv"
    pd.DataFrame({"absolute_error": live_abs_errors}).to_csv(scores_csv, index=False)

    base_settings = get_settings()
    monkeypatch.setattr(
        "crime_forecaster.core.config.get_settings",
        lambda: Settings(
            data_dir=data_dir,
            artifacts_dir=tmp_path / "artifacts",
            configs_dir=base_settings.configs_dir,
        ),
    )
    monkeypatch.setattr(
        drift,
        "compute_feature_drift_share",
        lambda *_args, **_kwargs: (0.05, {"incident_count": 0.5}),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["drift", "--city", "chicago", "--scores-csv", str(scores_csv)],
    )

    drift.main()

    summary = json.loads(capsys.readouterr().out)
    assert summary["reference_mae"] == pytest.approx(2.75)
    assert summary["live_mae"] == pytest.approx(sum(live_abs_errors) / len(live_abs_errors))
    assert summary["mae_degradation_ratio"] == pytest.approx(expected_ratio, rel=1e-3)
    assert summary["should_retrain"] is expect_retrain
    if expect_retrain:
        assert any("Live MAE" in reason for reason in summary["retrain_reasons"])


def test_la_schema_drift_case_catches_error() -> None:
    result = case_studies.run_la_schema_drift_case()
    assert result["case"] == "schema_drift_la_ucr_to_nibrs"
    assert result["schema_drift_caught"] is True
    assert result["error_type"] == "SchemaDriftError"
    assert result["stage_blocked"] == "stage_1_ingestion"


def test_run_all_case_studies_offline_synthetic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    main_df = _synthetic_weekly_city("2023-01-02", "2025-12-29", spike_after="2025-01-01")
    covid_df = _synthetic_weekly_city("2018-10-01", "2020-12-28", spike_after="2020-03-01")
    reports_dir = tmp_path / "artifacts" / "reports"
    summary_path = reports_dir / "drift_case_studies_summary.json"

    def stub_drift(
        _reference_df: pd.DataFrame,
        _current_df: pd.DataFrame,
        _feature_columns: object,
        p_value_threshold: float = 0.05,
        html_report_path: Path | None = None,
    ) -> tuple[float, dict[str, float]]:
        assert p_value_threshold == 0.05
        if html_report_path is not None:
            html_report_path.parent.mkdir(parents=True, exist_ok=True)
            html_report_path.write_text("<html>stub</html>", encoding="utf-8")
        return 0.5, {"temp_mean_c": 0.001, "month": 0.002, "incident_count": 0.01}

    monkeypatch.setattr(drift, "compute_feature_drift_share", stub_drift)
    monitoring_cfg = {
        "p_value_threshold": 0.05,
        "mae_degradation_ratio_threshold": 1.15,
        "drift_share_threshold": 0.30,
    }

    payload = case_studies.run_all_case_studies(
        city="chicago",
        main_df=main_df,
        country_code="US",
        monitoring_config=monitoring_cfg,
        reports_dir=reports_dir,
        output_path=summary_path,
        covid_df=covid_df,
        log_mlflow=False,
    )

    assert summary_path.is_file()
    cases = payload["cases"]
    assert cases["case_1_gradual_drift"]["status"] == "completed"
    assert cases["case_2_sudden_covid"]["status"] == "completed"
    assert cases["case_3_schema_drift"]["schema_drift_caught"] is True
    seasonality = cases["case_4_seasonality"]
    assert seasonality["status"] == "completed"
    assert "temp_mean_c" in seasonality["seasonal_features_drifted"]
    assert "incident_count" in seasonality["count_and_lag_features_drifted"]
    assert "false_alarm_analysis" in seasonality
