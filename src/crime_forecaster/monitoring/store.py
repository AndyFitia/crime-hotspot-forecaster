"""Append-only prediction logger for Stage 9 monitoring & post-hoc accuracy scoring."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from typing import Any

import pandas as pd


class PredictionStore:
    """Stores served forecasts in per-city, per-year JSONL files."""

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = base_dir
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self._legacy_migration_lock = Lock()

    def _city_file(self, city: str) -> Path:
        return self.base_dir / f"{city}_predictions.jsonl"

    def _city_year_file(self, city: str, year: int) -> Path:
        return self.base_dir / city / f"{year}.jsonl"

    @staticmethod
    def _record_year(record: dict[str, Any], logged_at: datetime) -> int:
        period_start = record.get("period_start")
        if period_start is None:
            return logged_at.year
        parsed_period = pd.to_datetime(period_start, errors="raise")
        if pd.isna(parsed_period):
            raise ValueError("Prediction period_start must be a valid date")
        return int(parsed_period.year)

    @staticmethod
    def _record_logged_at(record: dict[str, Any]) -> datetime:
        logged_at = record.get("logged_at")
        if logged_at is None:
            return datetime.now(UTC)
        try:
            return datetime.fromisoformat(str(logged_at))
        except ValueError as exc:
            raise ValueError("Prediction logged_at must be a valid timestamp") from exc

    @staticmethod
    def _record_signature(record: dict[str, Any]) -> str:
        return json.dumps(record, sort_keys=True, separators=(",", ":"), default=str)

    def _migrate_legacy_file(self, city: str) -> None:
        legacy_path = self._city_file(city)
        with self._legacy_migration_lock:
            if not legacy_path.is_file():
                return

            legacy_records = [
                json.loads(line)
                for line in legacy_path.read_text(encoding="utf-8").splitlines()
                if line
            ]
            records_by_year: dict[int, list[dict[str, Any]]] = {}
            for record in legacy_records:
                year = self._record_year(record, self._record_logged_at(record))
                records_by_year.setdefault(year, []).append(record)

            city_dir = self.base_dir / city
            existing_counts: dict[int, dict[str, int]] = {}
            if city_dir.is_dir():
                for path in city_dir.glob("*.jsonl"):
                    if len(path.stem) != 4 or not path.stem.isdigit():
                        raise ValueError(f"Unexpected prediction log file: {path}")
                    year = int(path.stem)
                    counts: dict[str, int] = {}
                    for line in path.read_text(encoding="utf-8").splitlines():
                        if not line:
                            continue
                        record = json.loads(line)
                        actual_year = self._record_year(record, self._record_logged_at(record))
                        if actual_year != year:
                            raise ValueError(
                                f"Prediction in {path} has period year {actual_year}"
                            )
                        signature = self._record_signature(record)
                        counts[signature] = counts.get(signature, 0) + 1
                    existing_counts[year] = counts

            missing_by_year: dict[int, list[dict[str, Any]]] = {}
            expected_counts = {
                year: counts.copy() for year, counts in existing_counts.items()
            }
            for year, records in records_by_year.items():
                counts = existing_counts.setdefault(year, {})
                expected_year_counts = expected_counts.setdefault(year, {})
                for record in records:
                    signature = self._record_signature(record)
                    if counts.get(signature, 0):
                        counts[signature] -= 1
                    else:
                        missing_by_year.setdefault(year, []).append(record)
                        expected_year_counts[signature] = (
                            expected_year_counts.get(signature, 0) + 1
                        )

            city_dir.mkdir(parents=True, exist_ok=True)
            for year, records in missing_by_year.items():
                path = self._city_year_file(city, year)
                with path.open("a", encoding="utf-8") as fh:
                    for record in records:
                        fh.write(json.dumps(record, default=str) + "\n")
                    fh.flush()
                    os.fsync(fh.fileno())

            for year, expected in expected_counts.items():
                path = self._city_year_file(city, year)
                actual: dict[str, int] = {}
                if path.is_file():
                    for line in path.read_text(encoding="utf-8").splitlines():
                        if not line:
                            continue
                        signature = self._record_signature(json.loads(line))
                        actual[signature] = actual.get(signature, 0) + 1
                if any(actual.get(signature, 0) < count for signature, count in expected.items()):
                    raise OSError(f"Could not verify migrated predictions in {path}")

            legacy_path.unlink()

    def log_predictions(
        self,
        city: str,
        model_version: str,
        records: list[dict[str, Any]],
        latency_ms: float | None = None,
    ) -> None:
        """Append served forecast records with UTC timestamp and latency."""
        self._migrate_legacy_file(city)
        logged_at = datetime.now(UTC)
        timestamp = logged_at.isoformat()
        records_by_year: dict[int, list[dict[str, Any]]] = {}
        for record in records:
            year = self._record_year(record, logged_at)
            records_by_year.setdefault(year, []).append(record)

        if not records_by_year:
            records_by_year[logged_at.year] = []

        for year, year_records in records_by_year.items():
            path = self._city_year_file(city, year)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as fh:
                for rec in year_records:
                    payload = {
                        "logged_at": timestamp,
                        "city": city,
                        "model_version": model_version,
                        "latency_ms": latency_ms,
                        **rec,
                    }
                    fh.write(json.dumps(payload, default=str) + "\n")

    def load_predictions(self, city: str) -> pd.DataFrame:
        """Load all new and legacy prediction logs for a city."""
        self._migrate_legacy_file(city)
        city_dir = self.base_dir / city
        paths = sorted(city_dir.glob("*.jsonl")) if city_dir.is_dir() else []

        rows: list[dict[str, Any]] = []
        for path in paths:
            if path.is_file():
                rows.extend(
                    json.loads(line)
                    for line in path.read_text(encoding="utf-8").splitlines()
                    if line
                )
        return pd.DataFrame(rows)
