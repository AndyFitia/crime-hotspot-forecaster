"""Cities discovery endpoint."""

from __future__ import annotations

from fastapi import APIRouter

from crime_forecaster.api.registry import get_forecast_service
from crime_forecaster.api.schemas import CitiesResponse, CitySummary

router = APIRouter(prefix="/api/v1", tags=["cities"])


@router.get("/cities", response_model=CitiesResponse)
def list_cities() -> CitiesResponse:
    service = get_forecast_service()
    summaries = [
        CitySummary(
            city=cfg.city,
            display_name=cfg.display_name,
            country_code=cfg.country_code,
            area_unit=cfg.area_unit,
            time_step=cfg.time_step,
            reporting_lag_days=cfg.reporting_lag_days,
            center_lat=cfg.center_lat,
            center_lon=cfg.center_lon,
            default_zoom=cfg.default_zoom,
            target_scope=cfg.target_scope,
            ethical_caveat=cfg.ethical_caveat,
            model_ready=service.has_trained_artifact(cfg.city),
            is_demo_fallback=not service.has_trained_artifact(cfg.city),
        )
        for cfg in service.list_cities()
    ]
    return CitiesResponse(cities=summaries)
