"""Integration tests for FastAPI v1 endpoints (Stage 5 contract verification)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from crime_forecaster.api.main import app
from crime_forecaster.api.registry import get_forecast_service
from crime_forecaster.core.config import Settings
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


def test_drift_report_endpoint_accepts_paths_and_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pred_dir = tmp_path / "predictions"
    ref_path = pred_dir / "ref.jsonl"
    cur_path = pred_dir / "cur.jsonl"
    _write_sample_predictions_jsonl(ref_path, [10.0, 12.0, 14.0, 11.0])
    _write_sample_predictions_jsonl(cur_path, [25.0, 28.0, 30.0, 27.0])

    monkeypatch.setattr(
        "crime_forecaster.api.routes.monitoring.get_settings",
        lambda: Settings(data_dir=tmp_path, artifacts_dir=tmp_path),
    )

    if importlib.util.find_spec("evidently") is None:

        class _StubEvidentlyReport:
            def save_html(self, path: str) -> None:
                Path(path).write_text(
                    "<html><body>stub drift report</body></html>", encoding="utf-8"
                )

            def as_dict(self) -> dict[str, object]:
                return {"metrics": [], "stub": True}

        monkeypatch.setattr(
            "crime_forecaster.monitoring.drift._create_evidently_report",
            lambda _ref, _cur, _cols: _StubEvidentlyReport(),
        )

    # 1. JSON body with file paths
    json_resp = client.post(
        "/api/v1/monitoring/drift-report",
        json={"type": "predictions", "reference_file": "ref.jsonl", "current_file": "cur.jsonl"},
    )
    assert json_resp.status_code == 200
    json_body = json_resp.json()
    assert json_body["type"] == "predictions"
    assert json_body["reference_file"] == "ref.jsonl"
    assert json_body["current_file"] == "cur.jsonl"
    reports_dir = tmp_path / "reports"
    assert (reports_dir / Path(json_body["html_report"]).name).is_file()
    assert (reports_dir / Path(json_body["json_summary"]).name).is_file()
    assert isinstance(json_body["summary"], dict)

    # 2. Multipart form with uploaded files
    upload_resp = client.post(
        "/api/v1/monitoring/drift-report",
        data={"type": "predictions"},
        files={
            "reference_file": ("ref_up.jsonl", ref_path.read_bytes(), "application/jsonl"),
            "current_file": ("cur_up.jsonl", cur_path.read_bytes(), "application/jsonl"),
        },
    )
    assert upload_resp.status_code == 200
    upload_body = upload_resp.json()
    assert upload_body["reference_file"] == "ref_up.jsonl"
    assert upload_body["current_file"] == "cur_up.jsonl"
    assert (reports_dir / Path(upload_body["html_report"]).name).is_file()

    # 3. Mixed input: one uploaded file + one path string
    mixed_resp = client.post(
        "/api/v1/monitoring/drift-report",
        data={"type": "predictions", "current_file": "cur.jsonl"},
        files={"reference_file": ("ref_up.jsonl", ref_path.read_bytes(), "application/jsonl")},
    )
    assert mixed_resp.status_code == 200
    mixed_body = mixed_resp.json()
    assert mixed_body["reference_file"] == "ref_up.jsonl"
    assert mixed_body["current_file"] == "cur.jsonl"

    # 4. Error cases: missing file (404), path traversal (400)
    missing_resp = client.post(
        "/api/v1/monitoring/drift-report",
        json={
            "type": "predictions",
            "reference_file": "missing.jsonl",
            "current_file": "cur.jsonl",
        },
    )
    assert missing_resp.status_code == 404

    traversal_resp = client.post(
        "/api/v1/monitoring/drift-report",
        json={
            "type": "predictions",
            "reference_file": "../secret.jsonl",
            "current_file": "cur.jsonl",
        },
    )
    assert traversal_resp.status_code == 400
