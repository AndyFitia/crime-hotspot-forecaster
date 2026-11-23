"""Stage 9 Evidently AI drift & retrain-trigger status endpoint."""

from __future__ import annotations

from fastapi import APIRouter

from crime_forecaster.api.registry import get_forecast_service
from crime_forecaster.api.schemas import MonitoringResponse

router = APIRouter(prefix="/api/v1", tags=["monitoring"])


@router.get("/monitoring/{city}", response_model=MonitoringResponse)
def get_monitoring_status(city: str) -> MonitoringResponse:
    service = get_forecast_service()
    summary = service.monitoring_summary(city=city)
    return MonitoringResponse(**summary)
