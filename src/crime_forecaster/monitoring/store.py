"""Append-only prediction logger for Stage 9 monitoring & post-hoc accuracy scoring."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd


class PredictionStore:
    """Stores served forecasts per city in JSONL format for Evidently monitoring."""

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = base_dir
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _city_file(self, city: str) -> Path:
        return self.base_dir / f"{city}_predictions.jsonl"

    def log_predictions(
        self,
        city: str,
        model_version: str,
        records: list[dict[str, Any]],
        latency_ms: float | None = None,
    ) -> None:
        """Append served forecast records with UTC timestamp and latency."""
        timestamp = datetime.now(UTC).isoformat()
        path = self._city_file(city)
        with path.open("a", encoding="utf-8") as fh:
            for rec in records:
                payload = {
                    "logged_at": timestamp,
                    "city": city,
                    "model_version": model_version,
                    "latency_ms": latency_ms,
                    **rec,
                }
                fh.write(json.dumps(payload, default=str) + "\n")

    def load_predictions(self, city: str) -> pd.DataFrame:
        """Load all logged predictions for a city as a DataFrame."""
        path = self._city_file(city)
        if not path.exists():
            return pd.DataFrame()
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
        return pd.DataFrame(rows)
