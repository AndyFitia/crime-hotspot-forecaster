from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from crime_forecaster.monitoring.drift import create_chicago_phase1_drift_report


def test_phase1_report_builds_features_and_compares_2024_to_2025(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    processed_dir = data_dir / "processed"
    processed_dir.mkdir(parents=True)

    periods = pd.date_range("2023-01-02", "2025-12-29", freq="W-MON")
    rows = []
    for area_id in ("1", "2"):
        for index, period in enumerate(periods):
            rows.append(
                {
                    "city": "chicago",
                    "area_id": area_id,
                    "area_name": f"Area {area_id}",
                    "period_start": date.fromisoformat(period.date().isoformat()),
                    "time_step": "week",
                    "crime_family": "violent",
                    "incident_count": index % 8 + (3 if period.year == 2025 else 0),
                }
            )
    pd.DataFrame(rows).to_parquet(processed_dir / "chicago.parquet", index=False)

    repo_root = Path(__file__).resolve().parents[2]
    result = create_chicago_phase1_drift_report(
        data_dir=data_dir,
        configs_dir=repo_root / "configs",
    )

    assert result["type"] == "processed"
    assert "2024" in result["reference_file"]
    assert "2025" in result["current_file"]
    assert (data_dir / str(result["html_report"])).is_file()
    assert (data_dir / str(result["json_summary"])).is_file()
