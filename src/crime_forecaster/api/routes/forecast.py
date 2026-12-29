"""Forecast and Top-K Hotspots endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Query

from crime_forecaster.api.registry import get_forecast_service
from crime_forecaster.api.schemas import ForecastResponse, HotspotsResponse

router = APIRouter(prefix="/api/v1", tags=["forecast"])


@router.get("/forecast", response_model=ForecastResponse)
def get_forecast(
    city: str = Query(default="chicago", description="City key from /api/v1/cities"),
    crime_family: str = Query(default="all", description="Crime family filter or 'all'"),
) -> ForecastResponse:
    service = get_forecast_service()
    bundle, frame_result, forecasts = service.forecast_city(city=city, crime_family=crime_family)
    return ForecastResponse(
        city=bundle.config.city,
        display_name=bundle.config.display_name,
        time_step=bundle.config.time_step,
        target_period=frame_result.target_period,
        data_through_period=frame_result.data_through_period,
        forecast_horizon_steps=frame_result.horizon_steps,
        weather_source=frame_result.weather_source,
        model_name=bundle.model_name,
        is_demo_fallback=bundle.is_demo_fallback,
        ethical_caveat=bundle.config.ethical_caveat,
        forecasts=forecasts,
    )


@router.get("/hotspots", response_model=HotspotsResponse)
def get_hotspots(
    city: str = Query(default="chicago"),
    top: int = Query(default=10, ge=1, le=100),
    crime_family: str = Query(default="all"),
) -> HotspotsResponse:
    service = get_forecast_service()
    bundle, frame_result, forecasts = service.forecast_city(city=city, crime_family=crime_family)
    ranked = sorted(forecasts, key=lambda f: f.predicted_count, reverse=True)[:top]
    return HotspotsResponse(
        city=bundle.config.city,
        display_name=bundle.config.display_name,
        target_period=frame_result.target_period,
        data_through_period=frame_result.data_through_period,
        forecast_horizon_steps=frame_result.horizon_steps,
        crime_family=crime_family,
        top_k=len(ranked),
        ethical_caveat=bundle.config.ethical_caveat,
        hotspots=ranked,
    )
