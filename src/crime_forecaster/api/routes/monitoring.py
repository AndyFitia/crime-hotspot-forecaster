"""Stage 9 Evidently AI drift & retrain-trigger status endpoint."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from pydantic import ValidationError
from starlette.datastructures import UploadFile

from crime_forecaster.api.registry import get_forecast_service
from crime_forecaster.api.schemas import (
    DriftReportRequest,
    DriftReportResponse,
    MonitoringResponse,
)
from crime_forecaster.core.config import get_settings
from crime_forecaster.monitoring.drift import create_drift_report

router = APIRouter(prefix="/api/v1", tags=["monitoring"])


@router.get("/monitoring/{city}", response_model=MonitoringResponse)
def get_monitoring_status(city: str) -> MonitoringResponse:
    service = get_forecast_service()
    summary = service.monitoring_summary(city=city)
    return MonitoringResponse(**summary)


@router.post(
    "/monitoring/drift-report",
    response_model=DriftReportResponse,
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "required": ["type", "reference_file", "current_file"],
                        "properties": {
                            "type": {
                                "type": "string",
                                "enum": ["predictions", "processed"],
                            },
                            "reference_file": {
                                "anyOf": [
                                    {"type": "string", "format": "binary"},
                                    {"type": "string"},
                                ],
                                "description": "Uploaded file or path under data/<type>/",
                            },
                            "current_file": {
                                "anyOf": [
                                    {"type": "string", "format": "binary"},
                                    {"type": "string"},
                                ],
                                "description": "Uploaded file or path under data/<type>/",
                            },
                        },
                    }
                },
                "application/json": {
                    "schema": DriftReportRequest.model_json_schema(),
                },
            },
        }
    },
)
async def generate_drift_report(request: Request) -> DriftReportResponse:
    """Generate an Evidently drift report from either uploaded files or data/ paths."""
    content_type = request.headers.get("content-type", "").lower()

    if "application/json" in content_type:
        try:
            payload = await request.json()
            parsed = DriftReportRequest.model_validate(payload)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=exc.errors()) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Invalid JSON request body") from exc

        report_type: str = parsed.type
        reference_file: str | UploadFile = parsed.reference_file
        current_file: str | UploadFile = parsed.current_file
    else:
        form = await request.form()
        raw_type = form.get("type")
        raw_ref = form.get("reference_file") or form.get("reference_path")
        raw_cur = form.get("current_file") or form.get("current_path")

        if not isinstance(raw_type, str) or raw_type not in {"predictions", "processed"}:
            raise HTTPException(
                status_code=422,
                detail="Form field 'type' must be either 'predictions' or 'processed'",
            )
        if not isinstance(raw_ref, (str, UploadFile)) or not isinstance(raw_cur, (str, UploadFile)):
            raise HTTPException(
                status_code=422,
                detail="Both 'reference_file' and 'current_file' are required",
            )
        if isinstance(raw_ref, str) and not raw_ref.strip():
            raise HTTPException(status_code=422, detail="'reference_file' must not be empty")
        if isinstance(raw_cur, str) and not raw_cur.strip():
            raise HTTPException(status_code=422, detail="'current_file' must not be empty")

        report_type = raw_type
        reference_file = raw_ref.strip() if isinstance(raw_ref, str) else raw_ref
        current_file = raw_cur.strip() if isinstance(raw_cur, str) else raw_cur

    settings = get_settings()
    try:
        result = await create_drift_report(
            data_dir=settings.data_dir,
            report_type=report_type,
            reference_file=reference_file,
            current_file=current_file,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ImportError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return DriftReportResponse(**result)
