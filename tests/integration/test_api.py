"""Integration tests for FastAPI v1 endpoints (Stage 5 contract verification)."""

from __future__ import annotations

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
    assert fc["data_through_period"] is not None
    assert fc["forecast_horizon_steps"] >= 1
    assert fc["weather_source"] in {
        "observed",
        "open_meteo_forecast",
        "seasonal_climatology",
        "none",
    }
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
    assert body["data_through_period"] is not None
    assert body["forecast_horizon_steps"] >= 1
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


def test_drift_report_endpoint_is_not_exposed() -> None:
    response = client.post(
        "/api/v1/monitoring/drift-report",
        json={"type": "predictions", "reference_file": "ref.jsonl", "current_file": "cur.jsonl"},
    )
    assert response.status_code == 405


def test_explain_uses_response_cache_and_forecast_cache_still_logs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from crime_forecaster.api import registry as registry_mod
    from crime_forecaster.core.config import Settings, get_settings

    service = get_forecast_service()
    service.clear_caches()
    temp_store = PredictionStore(tmp_path)
    monkeypatch.setattr(service, "store", temp_store)

    audit_calls = 0
    orig_audit = registry_mod.audit_explanation

    def counted_audit(*args: object, **kwargs: object) -> object:
        nonlocal audit_calls
        audit_calls += 1
        return orig_audit(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(registry_mod, "audit_explanation", counted_audit)

    r1 = client.get(
        "/api/v1/explain",
        params={"city": "chicago", "area_id": "1", "crime_family": "property"},
    )
    r2 = client.get(
        "/api/v1/explain",
        params={"city": "chicago", "area_id": "1", "crime_family": "property"},
    )
    assert r1.status_code == 200 and r2.status_code == 200
    assert audit_calls == 1
    assert r1.json()["predicted_count"] == r2.json()["predicted_count"]

    f1 = client.get("/api/v1/forecast", params={"city": "chicago"})
    f2 = client.get("/api/v1/forecast", params={"city": "chicago"})
    assert f1.status_code == 200 and f2.status_code == 200
    logged_df = temp_store.load_predictions("chicago")
    expected_per_call = min(len(f1.json()["forecasts"]), 25)
    assert len(logged_df) == expected_per_call * 2

    # Reset settings singleton cleanly after checking regex CORS below
    get_settings.cache_clear()
    base = get_settings()
    assert isinstance(base, Settings)


def test_cors_origin_regex_allows_vercel_preview_origins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from crime_forecaster.api.main import create_app
    from crime_forecaster.core.config import get_settings

    monkeypatch.setenv("CORS_ORIGIN_REGEX", r"^https://.*\.vercel\.app$")
    get_settings.cache_clear()
    try:
        cors_app = create_app()
        with TestClient(cors_app) as cors_client:
            resp = cors_client.get(
                "/health",
                headers={"Origin": "https://crime-hotspot-preview-123.vercel.app"},
            )
            assert resp.status_code == 200
            assert (
                resp.headers.get("access-control-allow-origin")
                == "https://crime-hotspot-preview-123.vercel.app"
            )
    finally:
        monkeypatch.delenv("CORS_ORIGIN_REGEX", raising=False)
        get_settings.cache_clear()


def test_forecast_service_loads_weather_features_when_present(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pandas as pd

    from crime_forecaster.api import registry as registry_mod
    from crime_forecaster.core.config import Settings, get_settings
    from crime_forecaster.data.cli import generate_synthetic_city_dataset
    from crime_forecaster.modeling.train import train_city_model

    data_dir = tmp_path / "data"
    artifacts_dir = tmp_path / "artifacts"
    processed_dir = data_dir / "processed"
    processed_dir.mkdir(parents=True)

    canonical_df = generate_synthetic_city_dataset(city="chicago", n_areas=4, n_weeks=65, seed=7)
    canonical_df.to_parquet(processed_dir / "chicago.parquet", index=False)

    periods = sorted(canonical_df["period_start"].unique())
    weather_df = pd.DataFrame(
        {
            "city": ["chicago"] * len(periods),
            "period_start": periods,
            "time_step": ["week"] * len(periods),
            "temp_mean_c": [18.5] * len(periods),
            "precip_sum_mm": [6.25] * len(periods),
        }
    )
    weather_path = processed_dir / "chicago_weather.parquet"
    weather_df.to_parquet(weather_path, index=False)

    train_city_model(
        city="chicago",
        canonical_df=canonical_df,
        model_name="poisson_regression",
        output_dir=artifacts_dir / "models" / "chicago",
        weather_path=weather_path,
    )

    base_settings = get_settings()
    custom_settings = Settings(
        data_dir=data_dir,
        artifacts_dir=artifacts_dir,
        configs_dir=base_settings.configs_dir,
    )
    monkeypatch.setattr(registry_mod, "get_settings", lambda: custom_settings)

    service = registry_mod.ForecastService()
    bundle = service.get_bundle("chicago")
    assert bundle.is_demo_fallback is False
    assert (bundle.featured_history["temp_mean_c"] == 18.5).all()
    assert (bundle.featured_history["precip_sum_mm"] == 6.25).all()


def test_forecast_service_falls_back_when_model_load_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from crime_forecaster.api import registry as registry_mod
    from crime_forecaster.core.config import Settings, get_settings
    from crime_forecaster.data.cli import generate_synthetic_city_dataset

    data_dir = tmp_path / "data"
    artifacts_dir = tmp_path / "artifacts"
    processed_dir = data_dir / "processed"
    model_dir = artifacts_dir / "models" / "chicago"
    processed_dir.mkdir(parents=True)
    model_dir.mkdir(parents=True)

    canonical_df = generate_synthetic_city_dataset(city="chicago", n_areas=4, n_weeks=65, seed=9)
    canonical_df.to_parquet(processed_dir / "chicago.parquet", index=False)
    (model_dir / "model.pkl").write_bytes(b"not-a-valid-pickle")

    base_settings = get_settings()
    custom_settings = Settings(
        data_dir=data_dir,
        artifacts_dir=artifacts_dir,
        configs_dir=base_settings.configs_dir,
    )
    monkeypatch.setattr(registry_mod, "get_settings", lambda: custom_settings)

    # Case 1: corrupt/unreadable pickle falls back cleanly
    corrupt_service = registry_mod.ForecastService()
    corrupt_bundle = corrupt_service.get_bundle("chicago")
    assert corrupt_bundle.is_demo_fallback is True
    assert corrupt_bundle.model_name == "poisson_regression_demo_skeleton"

    # Case 2: missing optional dependency during joblib.load falls back cleanly
    def _missing_dep(_path: Path) -> object:
        raise ModuleNotFoundError("No module named 'xgboost'")

    monkeypatch.setattr(registry_mod.joblib, "load", _missing_dep)
    missing_dep_service = registry_mod.ForecastService()
    missing_dep_bundle = missing_dep_service.get_bundle("chicago")
    assert missing_dep_bundle.is_demo_fallback is True
    assert missing_dep_bundle.model_name == "poisson_regression_demo_skeleton"
