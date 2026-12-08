"""Stage 9 Evidently AI drift and retrain-trigger monitoring endpoints."""

from __future__ import annotations

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from crime_forecaster.api.registry import get_forecast_service
from crime_forecaster.api.schemas import (
    DriftReportRequest,
    DriftReportResponse,
    MonitoringResponse,
)
from crime_forecaster.core.config import get_settings
from crime_forecaster.monitoring.drift import (
    create_chicago_phase1_drift_report,
    create_drift_report,
)

router = APIRouter(prefix="/api/v1", tags=["monitoring"])


@router.get("/monitoring/{city}", response_model=MonitoringResponse)
def get_monitoring_status(city: str) -> MonitoringResponse:
    service = get_forecast_service()
    summary = service.monitoring_summary(city=city)
    return MonitoringResponse(**summary)


@router.post("/monitoring/drift-report/phase-1", response_model=DriftReportResponse)
def create_phase1_drift_report() -> DriftReportResponse:
    settings = get_settings()
    try:
        result = create_chicago_phase1_drift_report(
            data_dir=settings.data_dir,
            configs_dir=settings.configs_dir,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ImportError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return DriftReportResponse(**result)


@router.post("/monitoring/drift-report", response_model=DriftReportResponse)
async def create_drift_report_from_paths(request: DriftReportRequest) -> DriftReportResponse:
    try:
        result = await create_drift_report(
            data_dir=get_settings().data_dir,
            report_type=request.type,
            reference_file=request.reference_file,
            current_file=request.current_file,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ImportError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return DriftReportResponse(**result)


@router.post("/monitoring/drift-report/upload", response_model=DriftReportResponse)
async def create_drift_report_from_uploads(
    type: str = Form(...),
    reference_file: UploadFile = File(...),
    current_file: UploadFile = File(...),
) -> DriftReportResponse:
    if type not in {"predictions", "processed"}:
        raise HTTPException(
            status_code=400,
            detail="type must be either 'predictions' or 'processed'",
        )

    try:
        result = await create_drift_report(
            data_dir=get_settings().data_dir,
            report_type=type,
            reference_file=reference_file,
            current_file=current_file,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ImportError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return DriftReportResponse(**result)


@router.get("/monitoring/drift-report/file")
def download_drift_report(path: str) -> FileResponse:
    report_path = get_settings().data_dir.joinpath(path).resolve()
    data_dir = get_settings().data_dir.resolve()
    if not report_path.is_relative_to(data_dir):
        raise HTTPException(status_code=400, detail="Report path must be under data/")
    if not report_path.is_file():
        raise HTTPException(status_code=404, detail="Report file not found")
    media_type = "text/html" if report_path.suffix == ".html" else "application/json"
    return FileResponse(report_path, media_type=media_type, filename=report_path.name)
