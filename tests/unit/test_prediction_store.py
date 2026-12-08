from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from crime_forecaster.monitoring.store import PredictionStore


def test_prediction_store_partitions_by_period_year_and_reads_legacy_file(
    tmp_path: Path,
) -> None:
    store = PredictionStore(tmp_path)
    store.log_predictions(
        city="chicago",
        model_version="test-model",
        records=[
            {"period_start": "2024-12-30", "predicted_count": 3.0},
            {"period_start": "2025-01-06", "predicted_count": 4.0},
        ],
    )

    assert (tmp_path / "chicago" / "2024.jsonl").is_file()
    assert (tmp_path / "chicago" / "2025.jsonl").is_file()

    legacy_record = {"city": "chicago", "period_start": "2023-12-25"}
    legacy_path = tmp_path / "chicago_predictions.jsonl"
    legacy_path.write_text(
        json.dumps(legacy_record) + "\n",
        encoding="utf-8",
    )

    loaded = store.load_predictions("chicago")
    assert len(loaded) == 3
    assert set(loaded["period_start"]) == {"2023-12-25", "2024-12-30", "2025-01-06"}
    assert (tmp_path / "chicago" / "2023.jsonl").is_file()
    assert not legacy_path.exists()


def test_prediction_store_uses_logged_year_when_period_is_missing(tmp_path: Path) -> None:
    store = PredictionStore(tmp_path)
    current_year = datetime.now(UTC).year

    store.log_predictions(
        city="chicago",
        model_version="test-model",
        records=[{"predicted_count": 3.0}],
    )

    prediction_path = tmp_path / "chicago" / f"{current_year}.jsonl"
    assert prediction_path.is_file()
    record = json.loads(prediction_path.read_text(encoding="utf-8").splitlines()[0])
    assert record["city"] == "chicago"
    assert record["model_version"] == "test-model"
    assert record["predicted_count"] == 3.0
    assert record["latency_ms"] is None


def test_prediction_store_rejects_invalid_period_without_writing(tmp_path: Path) -> None:
    store = PredictionStore(tmp_path)

    with pytest.raises(ValueError):
        store.log_predictions(
            city="chicago",
            model_version="test-model",
            records=[{"period_start": "not-a-date", "predicted_count": 3.0}],
        )

    assert not (tmp_path / "chicago").exists()


def test_prediction_store_migration_does_not_duplicate_already_partitioned_rows(
    tmp_path: Path,
) -> None:
    record = {
        "city": "chicago",
        "logged_at": "2026-11-27T00:00:00+00:00",
        "period_start": "2025-01-06",
        "predicted_count": 4.0,
    }
    city_dir = tmp_path / "chicago"
    city_dir.mkdir()
    (city_dir / "2025.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")
    legacy_path = tmp_path / "chicago_predictions.jsonl"
    legacy_path.write_text(json.dumps(record) + "\n", encoding="utf-8")

    loaded = PredictionStore(tmp_path).load_predictions("chicago")

    assert len(loaded) == 1
    assert not legacy_path.exists()
