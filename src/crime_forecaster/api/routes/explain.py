"""Explainability (SHAP) + ICAI 2026 Trust Certification endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Query

from crime_forecaster.api.registry import get_forecast_service
from crime_forecaster.api.schemas import ExplainResponse

router = APIRouter(prefix="/api/v1", tags=["explainability"])


@router.get("/explain", response_model=ExplainResponse)
def explain_area(
    city: str = Query(default="chicago"),
    area_id: str = Query(default="1"),
    crime_family: str = Query(default="property"),
) -> ExplainResponse:
    service = get_forecast_service()
    result = service.explain_area(city=city, area_id=area_id, crime_family=crime_family)
    return ExplainResponse(**result)
