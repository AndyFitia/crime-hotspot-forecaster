from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from crime_forecaster.api.registry import CityRuntimeBundle, ForecastService
from crime_forecaster.core.config import get_city_config
from crime_forecaster.features.builder import ALL_FEATURE_COLUMNS


class _ConstantModel:
    def predict(self, features: pd.DataFrame) -> np.ndarray:
        return np.ones(len(features))


class _RecordingStore:
    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []

    def log_predictions(
        self,
        city: str,
        model_version: str,
        records: list[dict[str, Any]],
        latency_ms: float | None = None,
    ) -> None:
        self.records.extend(records)


def test_forecast_service_logs_every_served_area() -> None:
    service = ForecastService.__new__(ForecastService)
    store = _RecordingStore()
    service.store = store

    area_count = 30
    history = pd.DataFrame(
        [
            {
                **{column: 0.0 for column in ALL_FEATURE_COLUMNS},
                "area_id": str(index),
                "area_name": f"Area {index}",
                "period_start": date(2025, 1, 6),
                "incident_count": 1,
                "crime_family": "violent",
            }
            for index in range(area_count)
        ]
    )
    bundle = CityRuntimeBundle(
        config=get_city_config("chicago"),
        model=_ConstantModel(),
        model_name="test-model",
        featured_history=history,
        feature_means={},
        feature_stds={},
        reference_mae=0.0,
        is_demo_fallback=False,
    )
    service.get_bundle = lambda city: bundle

    _, _, forecasts = service.forecast_city("chicago")

    assert len(forecasts) == area_count
    assert len(store.records) == len(forecasts)
