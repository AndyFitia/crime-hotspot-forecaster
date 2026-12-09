"""Stage 9 Evidently AI drift & retrain-trigger status endpoint."""

from __future__ import annotations

import tempfile
from pathlib import Path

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
    temp_paths: list[Path] = []

    async def resolve_input(source: str | UploadFile) -> tuple[Path, str]:
        if isinstance(source, UploadFile):
            suffix = Path(source.filename or "").suffix.lower()
            allowed = (
                {".jsonl", ".json"}
                if report_type == "predictions"
                else {".parquet", ".csv", ".json"}
            )
            if suffix not in allowed:
                raise ValueError(f"Unsupported uploaded {report_type} file format '{suffix}'")
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp_file:
                temp_path = Path(temp_file.name)
                temp_paths.append(temp_path)
                while chunk := await source.read(1024 * 1024):
                    temp_file.write(chunk)
            return temp_path, source.filename or temp_path.name

        base_dir = (settings.data_dir / report_type).resolve()
        candidate = Path(source)
        if not candidate.is_absolute():
            candidate = base_dir / candidate
        candidate = candidate.resolve()
        if not candidate.is_relative_to(base_dir):
            raise ValueError(f"File must be under data/{report_type}/")
        if not candidate.is_file():
            raise FileNotFoundError(f"Comparison file not found: {source}")
        return candidate, candidate.name

    try:
        reference_path, reference_label = await resolve_input(reference_file)
        current_path, current_label = await resolve_input(current_file)
        result = create_drift_report(
            report_type=report_type,
            reference_file=reference_path,
            current_file=current_path,
            reference_label=reference_label,
            current_label=current_label,
            output_dir=settings.artifacts_dir / "reports",
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ImportError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    finally:
        for temp_path in temp_paths:
            temp_path.unlink(missing_ok=True)

    return DriftReportResponse(**result)
