"""Strict OpenAPI v1 Pydantic response schemas (Contract 5)."""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel

from crime_forecaster.core.contracts import (
    AreaForecast,
    FeatureContribution,
    MonitoringStatus,
    TargetScope,
    TimeStep,
    XaiAuditScore,
)


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    loaded_cities: list[str]
    active_bundles: list[str]
    memory_rss_mb: float


class ReadinessResponse(BaseModel):
    ready: bool
    configured_cities: int


class CitySummary(BaseModel):
    city: str
    display_name: str
    country_code: str
    area_unit: str
    time_step: TimeStep
    reporting_lag_days: int
    center_lat: float
    center_lon: float
    default_zoom: int
    target_scope: TargetScope
    ethical_caveat: str
    model_ready: bool
    is_demo_fallback: bool


class CitiesResponse(BaseModel):
    cities: list[CitySummary]


WeatherSource = Literal["observed", "open_meteo_forecast", "seasonal_climatology", "none"]


class ForecastResponse(BaseModel):
    city: str
    display_name: str
    time_step: TimeStep
    target_period: date
    data_through_period: date | None = None
    forecast_horizon_steps: int = 1
    weather_source: WeatherSource = "none"
    model_name: str
    is_demo_fallback: bool
    ethical_caveat: str
    forecasts: list[AreaForecast]


class HotspotsResponse(BaseModel):
    city: str
    display_name: str
    target_period: date
    data_through_period: date | None = None
    forecast_horizon_steps: int = 1
    crime_family: str
    top_k: int
    ethical_caveat: str
    hotspots: list[AreaForecast]


class ExplainResponse(BaseModel):
    city: str
    area_id: str
    area_name: str
    target_period: date
    data_through_period: date | None = None
    forecast_horizon_steps: int = 1
    crime_family: str
    predicted_count: float
    contributions: list[FeatureContribution]
    audit: XaiAuditScore
    ethical_caveat: str


class MonitoringResponse(BaseModel):
    status: MonitoringStatus
    p_values: dict[str, float]
