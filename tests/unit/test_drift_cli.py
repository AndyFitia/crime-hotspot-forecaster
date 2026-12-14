"""Offline CLI coverage for the city drift report command."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from crime_forecaster.core.config import Settings, get_settings
from crime_forecaster.monitoring import drift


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
