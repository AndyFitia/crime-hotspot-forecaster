"""Typed contracts shared across pipeline stages.

Changes to schemas in this module affect multiple components and should be
reviewed by the API/platform and downstream module owners before merging.
"""

from __future__ import annotations

from datetime import date, datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class TimeStep(StrEnum):
    """Supported temporal aggregation granularities."""

    WEEK = "week"
    MONTH = "month"


class TargetScope(StrEnum):
    """Distinguishes standard reported crime from related unrest targets (e.g. ACLED)."""

    REPORTED_CRIME = "reported_crime"
    UNREST_AND_POLITICAL_VIOLENCE = "unrest_and_political_violence"


CANONICAL_CRIME_FAMILIES: frozenset[str] = frozenset(
    {
        # Standard urban crime families (Chicago, SF, UK, Toronto)
        "violent",
        "property",
        "vehicle",
        "drugs",
        "public_order",
        # Related political violence / unrest families (Madagascar ACLED)
        "violence_against_civilians",
        "battles",
        "riots",
        "protests",
    }
)

CANONICAL_COLUMNS: tuple[str, ...] = (
    "city",
    "area_id",
    "area_name",
    "period_start",
    "time_step",
    "crime_family",
    "incident_count",
)


class CanonicalCrimeRecord(BaseModel):
    """Contract 1: Single row of the country-agnostic Common Schema.

    Every city adapter MUST transform raw source data into rows matching this
    exact contract. All downstream stages (features, training, XAI, serving,
    monitoring) depend ONLY on this schema.
    """

    city: str = Field(..., min_length=2, max_length=64)
    area_id: str = Field(..., min_length=1, max_length=64)
    area_name: str = Field(..., min_length=1, max_length=128)
    period_start: date
    time_step: TimeStep
    crime_family: str
    incident_count: int = Field(..., ge=0)

    @field_validator("crime_family")
    @classmethod
    def validate_crime_family(cls, value: str) -> str:
        if value not in CANONICAL_CRIME_FAMILIES:
            raise ValueError(
                f"Unknown crime_family '{value}'. Allowed: {sorted(CANONICAL_CRIME_FAMILIES)}"
            )
        return value


class CityConfig(BaseModel):
    """Contract 2: Declarative configuration for plugging in a new city/country."""

    city: str
    display_name: str
    country_code: str = Field(..., min_length=2, max_length=2)
    adapter: str
    source_url: str
    area_unit: str
    area_field: str
    date_field: str
    category_field: str
    time_step: TimeStep
    reporting_lag_days: int = Field(..., ge=0)
    chunk_strategy: Literal["quarterly", "monthly", "yearly"] = "quarterly"
    category_map: str
    area_map: str | None = None
    center_lat: float
    center_lon: float
    default_zoom: int = 11
    target_scope: TargetScope = TargetScope.REPORTED_CRIME
    ethical_caveat: str
    benchmark_baseline_mae: float | None = None
    benchmark_top10_hit_rate: float | None = None
    enabled: bool = True


class AreaForecast(BaseModel):
    """Single area-level forecast with uncertainty interval (never individual-level)."""

    area_id: str
    area_name: str
    period_start: date
    crime_family: str
    predicted_count: float = Field(..., ge=0.0)
    lower_bound: float = Field(..., ge=0.0)
    upper_bound: float = Field(..., ge=0.0)
    previous_period_count: float | None = None
    delta_pct: float | None = None
    latitude: float | None = None
    longitude: float | None = None


class FeatureContribution(BaseModel):
    """Single local SHAP attribution for an area forecast."""

    feature: str
    feature_value: float
    shap_value: float


class XaiAuditScore(BaseModel):
    """Contract 4: ICAI 2026 XAI Trust Certification payload (Ralinirina et al.)."""

    explainer: str = "SHAP"
    robustness: float = Field(..., ge=0.0, le=1.0, description="R(x) via Gaussian noise + JS div")
    fidelity: float = Field(..., ge=0.0, le=1.0, description="F(x) via top-k feature ablation")
    trust_score: float = Field(..., ge=0.0, le=1.0, description="T(x) = alpha*R(x) + beta*F(x)")
    alpha: float = 0.5
    beta: float = 0.5
    certified: bool
    n_perturbations: int
    perturbation_sigma: float


class MonitoringStatus(BaseModel):
    """Contract 5: Evidently AI monitoring & automated retrain-trigger status."""

    city: str
    evaluated_at: datetime
    drift_detected: bool
    drifted_feature_share: float = Field(..., ge=0.0, le=1.0)
    live_mae: float | None = None
    reference_mae: float | None = None
    mae_degradation_ratio: float | None = None
    should_retrain: bool
    retrain_reasons: list[str] = Field(default_factory=list)
    report_url: str | None = None
