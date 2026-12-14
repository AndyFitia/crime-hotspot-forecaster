"""Integration tests for FastAPI v1 endpoints (Stage 5 contract verification)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from crime_forecaster.api.main import app
from crime_forecaster.api.registry import get_forecast_service
from crime_forecaster.monitoring.store import PredictionStore

client = TestClient(app)


def test_health_endpoint_returns_ok_and_latency_header() -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    assert "x-process-time-ms" in resp.headers
    body = resp.json()
    assert body["status"] == "ok"
    assert "chicago" in body["loaded_cities"]
    assert isinstance(body["active_bundles"], list)
    assert body["memory_rss_mb"] > 0.0


def test_readiness_endpoint_returns_ready() -> None:
    resp = client.get("/ready")
    assert resp.status_code == 200
    body = resp.json()
    assert body["ready"] is True
    assert body["configured_cities"] >= 5


def test_cities_endpoint_returns_all_five_locations() -> None:
    resp = client.get("/api/v1/cities")
    assert resp.status_code == 200
    keys = {c["city"] for c in resp.json()["cities"]}
    assert {"chicago", "san_francisco", "uk_met", "toronto", "madagascar"}.issubset(keys)


def test_forecast_and_hotspots_for_chicago() -> None:
    fc_resp = client.get("/api/v1/forecast", params={"city": "chicago"})
    assert fc_resp.status_code == 200
    fc = fc_resp.json()
    assert fc["city"] == "chicago"
    assert len(fc["forecasts"]) > 0
    first = fc["forecasts"][0]
    assert first["lower_bound"] <= first["predicted_count"] <= first["upper_bound"]

    hs_resp = client.get("/api/v1/hotspots", params={"city": "chicago", "top": 5})
    assert hs_resp.status_code == 200
    assert len(hs_resp.json()["hotspots"]) == 5


def test_explain_endpoint_includes_icai_2026_trust_score() -> None:
    resp = client.get(
        "/api/v1/explain",
        params={"city": "chicago", "area_id": "1", "crime_family": "property"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["contributions"]) > 0
    audit = body["audit"]
    assert 0.0 <= audit["robustness"] <= 1.0
    assert 0.0 <= audit["fidelity"] <= 1.0
    assert 0.0 <= audit["trust_score"] <= 1.0


def test_monitoring_endpoint_returns_drift_status() -> None:
    resp = client.get("/api/v1/monitoring/chicago")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"]["city"] == "chicago"
    assert 0.0 <= body["status"]["drifted_feature_share"] <= 1.0


def test_unknown_city_returns_404() -> None:
    resp = client.get("/api/v1/forecast", params={"city": "nonexistent_city"})
    assert resp.status_code == 404


def test_forecast_writes_records_to_prediction_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = get_forecast_service()
    temp_store = PredictionStore(tmp_path)
    monkeypatch.setattr(service, "store", temp_store)

    resp = client.get("/api/v1/forecast", params={"city": "chicago"})
    assert resp.status_code == 200
    body = resp.json()

    expected_count = min(len(body["forecasts"]), 25)
    assert expected_count > 0

    jsonl_path = tmp_path / "chicago_predictions.jsonl"
    assert jsonl_path.exists()

    df = temp_store.load_predictions("chicago")
    assert len(df) == expected_count
    assert {"logged_at", "city", "model_version", "area_id", "predicted_count"}.issubset(df.columns)
    assert (df["city"] == "chicago").all()
    assert (df["model_version"] == body["model_name"]).all()


def _write_sample_predictions_jsonl(path: Path, counts: list[float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(
            {
                "area_id": str(idx),
                "predicted_count": val,
                "lower_bound": max(0.0, val - 2.0),
                "upper_bound": val + 2.0,
                "previous_period_count": val,
                "delta_pct": 0.0,
            }
        )
        for idx, val in enumerate(counts, start=1)
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_drift_report_endpoint_is_not_exposed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    response = client.post(
        "/api/v1/monitoring/drift-report",
        json={"type": "predictions", "reference_file": "ref.jsonl", "current_file": "cur.jsonl"},
    )
    assert response.status_code == 405
