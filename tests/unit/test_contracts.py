"""Unit tests for city configs, Common Schema validation, LA schema drift, and ethics PII gate."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import httpx
import pandas as pd
import pytest

from crime_forecaster.core.config import get_city_config, load_city_configs
from crime_forecaster.core.contracts import CityConfig, TimeStep
from crime_forecaster.core.exceptions import CityNotFoundError, SchemaDriftError
from crime_forecaster.data.adapters.socrata import SocrataAdapter
from crime_forecaster.data.base import get_adapter
from crime_forecaster.data.validation import (
    validate_canonical_dataframe,
    validate_raw_source_schema,
)


def test_all_five_city_configs_load_and_have_category_maps() -> None:
    configs = load_city_configs()
    expected = {"chicago", "san_francisco", "uk_met", "toronto", "madagascar"}
    assert expected.issubset(set(configs.keys()))

    repo_root = Path(__file__).resolve().parents[2]
    for city_key, cfg in configs.items():
        map_path = repo_root / cfg.category_map
        assert map_path.exists(), f"Missing category map for {city_key}: {map_path}"
        assert cfg.ethical_caveat.strip() != ""
        if cfg.area_map:
            area_map_path = repo_root / cfg.area_map
            assert area_map_path.exists(), f"Missing area map for {city_key}: {area_map_path}"


def test_unknown_city_raises_city_not_found() -> None:
    with pytest.raises(CityNotFoundError):
        get_city_config("atlantis")


def test_la_ucr_to_nibrs_schema_drift_fails_loudly() -> None:
    """Simulates LAPD switching UCR -> NIBRS column names; must fail loudly before training."""
    broken_df = pd.DataFrame(
        {
            "nibrs_area_code": ["1"],
            "nibrs_incident_ts": ["2024-03-08T10:00:00"],
            "nibrs_offense": ["THEFT"],
        }
    )
    with pytest.raises(SchemaDriftError, match="Source schema drift detected"):
        validate_raw_source_schema(
            broken_df,
            expected_columns=["community_area", "date", "primary_type"],
            city="los_angeles",
        )


def test_la_socrata_ucr_to_nibrs_api_payload_fails_loudly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    la_cfg = CityConfig(
        city="los_angeles",
        display_name="Los Angeles, USA",
        country_code="US",
        adapter="socrata",
        source_url="https://data.lacity.org/resource/2nrs-mtv8.json",
        area_unit="LAPD Area",
        area_field="area",
        date_field="date_occ",
        category_field="crm_cd_desc",
        time_step=TimeStep.WEEK,
        reporting_lag_days=7,
        category_map="configs/maps/chicago_iucr.csv",
        center_lat=34.0522,
        center_lon=-118.2437,
        ethical_caveat="Test LA schema drift fixture.",
    )
    nibrs_payload = [
        {
            "nibrs_area_code": "1",
            "nibrs_incident_ts": "2024-03-08T10:00:00",
            "nibrs_offense": "THEFT",
        }
    ]
    transport = httpx.MockTransport(lambda _req: httpx.Response(200, json=nibrs_payload))
    orig_client = httpx.Client
    monkeypatch.setattr(
        httpx,
        "Client",
        lambda **kwargs: orig_client(transport=transport, **kwargs),
    )

    adapter = SocrataAdapter(la_cfg)
    with pytest.raises(SchemaDriftError, match="Source schema drift detected"):
        adapter.fetch_raw(date(2024, 3, 1), date(2024, 3, 10), use_cache=False)


def test_ethics_pii_column_is_blocked() -> None:
    pii_df = pd.DataFrame(
        {
            "community_area": ["8"],
            "date": ["2025-01-06T12:00:00"],
            "primary_type": ["THEFT"],
            "person_id": ["P-9999"],
        }
    )
    with pytest.raises(SchemaDriftError, match="ETHICS VIOLATION"):
        validate_raw_source_schema(
            pii_df,
            expected_columns=["community_area", "date", "primary_type"],
            city="chicago",
        )


def test_socrata_adapter_normalizes_chicago_raw_to_common_schema() -> None:
    cfg = get_city_config("chicago")
    adapter = get_adapter(cfg)
    raw = pd.DataFrame(
        [
            {"community_area": "8", "date": "2025-01-07T14:00:00", "primary_type": "THEFT"},
            {"community_area": "8", "date": "2025-01-08T09:30:00", "primary_type": "BURGLARY"},
            {"community_area": "25", "date": "2025-01-07T22:00:00", "primary_type": "BATTERY"},
        ]
    )
    canonical = adapter.normalize(raw)
    validate_canonical_dataframe(canonical, expected_city="chicago")
    assert len(canonical) == 2
    area8_prop = canonical[
        (canonical["area_id"] == "8") & (canonical["crime_family"] == "property")
    ]
    assert int(area8_prop["incident_count"].iloc[0]) == 2
    assert area8_prop["area_name"].iloc[0] == "Near North Side"
    area25 = canonical[canonical["area_id"] == "25"]
    assert area25["area_name"].iloc[0] == "Austin"


def test_socrata_adapter_normalizes_san_francisco_raw_to_common_schema() -> None:
    cfg = get_city_config("san_francisco")
    adapter = get_adapter(cfg)
    raw = pd.DataFrame(
        [
            {
                "analysis_neighborhood": "Mission",
                "incident_datetime": "2025-01-07T14:00:00",
                "incident_category": "Recovered Vehicle",
            },
            {
                "analysis_neighborhood": "Mission",
                "incident_datetime": "2025-01-08T09:30:00",
                "incident_category": "Vandalism",
            },
            {
                "analysis_neighborhood": "Tenderloin",
                "incident_datetime": "2025-01-07T22:00:00",
                "incident_category": "Human Trafficking (A), Commercial Sex Acts",
            },
        ]
    )
    canonical = adapter.normalize(raw)
    validate_canonical_dataframe(canonical, expected_city="san_francisco")
    assert len(canonical) == 3
    families = dict(zip(canonical["area_id"], canonical["crime_family"], strict=False))
    assert families["Tenderloin"] == "violent"
