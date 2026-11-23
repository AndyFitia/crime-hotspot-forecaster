"""Health and readiness endpoints for Render & infrastructure monitoring."""

from __future__ import annotations

from fastapi import APIRouter

from crime_forecaster import __version__
from crime_forecaster.api.registry import get_forecast_service
from crime_forecaster.api.schemas import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    service = get_forecast_service()
    return HealthResponse(
        status="ok",
        version=__version__,
        loaded_cities=[c.city for c in service.list_cities()],
    )
