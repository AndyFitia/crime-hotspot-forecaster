from __future__ import annotations

from fastapi.testclient import TestClient

from crime_forecaster.api.main import app

client = TestClient(app)


def test_drift_report_rejects_missing_server_file() -> None:
    response = client.post(
        "/api/v1/monitoring/drift-report",
        json={
            "type": "predictions",
            "reference_file": "missing.jsonl",
            "current_file": "missing-current.jsonl",
        },
    )
    assert response.status_code == 400
    assert "not found" in response.json()["detail"].lower()


def test_drift_report_rejects_invalid_type() -> None:
    response = client.post(
        "/api/v1/monitoring/drift-report",
        json={
            "type": "unknown",
            "reference_file": "missing.jsonl",
            "current_file": "missing-current.jsonl",
        },
    )
    assert response.status_code == 422
