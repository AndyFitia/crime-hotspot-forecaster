"""Abstract adapter contract and plugin registry for country-agnostic ingestion."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from datetime import date
from pathlib import Path

import pandas as pd

from crime_forecaster.core.contracts import CANONICAL_COLUMNS, CityConfig, TimeStep
from crime_forecaster.core.exceptions import AdapterNotFoundError, SchemaDriftError

_ADAPTER_REGISTRY: dict[str, type[BaseCrimeAdapter]] = {}


def register_adapter(name: str) -> Callable[[type[BaseCrimeAdapter]], type[BaseCrimeAdapter]]:
    """Class decorator to register a city/country data adapter by name."""

    def decorator(cls: type[BaseCrimeAdapter]) -> type[BaseCrimeAdapter]:
        _ADAPTER_REGISTRY[name] = cls
        return cls

    return decorator


def get_adapter(config: CityConfig) -> BaseCrimeAdapter:
    """Instantiate the registered adapter for a given CityConfig."""
    # Ensure built-in adapters are imported and registered.
    from crime_forecaster.data import adapters as _adapters  # noqa: F401

    adapter_cls = _ADAPTER_REGISTRY.get(config.adapter)
    if adapter_cls is None:
        raise AdapterNotFoundError(
            f"Adapter '{config.adapter}' for city '{config.city}' is not registered. "
            f"Registered adapters: {sorted(_ADAPTER_REGISTRY.keys())}"
        )
    return adapter_cls(config)


def list_adapters() -> list[str]:
    from crime_forecaster.data import adapters as _adapters  # noqa: F401

    return sorted(_ADAPTER_REGISTRY.keys())


class BaseCrimeAdapter(ABC):
    """Base contract for every city/country data source adapter.

    Subclasses implement `fetch_raw` (source-specific HTTP/CSV pull) and
    `normalize` (mapping raw fields to the Common Schema). Downstream stages
    never interact with source-specific formats.
    """

    def __init__(self, config: CityConfig) -> None:
        self.config = config

    @abstractmethod
    def fetch_raw(self, start_date: date, end_date: date) -> pd.DataFrame:
        """Pull raw incident records for [start_date, end_date]."""

    def load_category_map(self, project_root: Path | None = None) -> dict[str, str]:
        """Load version-controlled CSV mapping raw categories -> canonical crime families."""
        root = project_root or Path(__file__).resolve().parents[3]
        map_path = root / self.config.category_map
        df = pd.read_csv(map_path)
        if not {"raw_category", "crime_family"}.issubset(df.columns):
            raise SchemaDriftError(
                f"Category map {map_path} must contain 'raw_category' and 'crime_family' columns."
            )
        return dict(
            zip(
                df["raw_category"].astype(str).str.strip().str.upper(),
                df["crime_family"].astype(str).str.strip(),
                strict=False,
            )
        )

    def load_area_map(self, project_root: Path | None = None) -> dict[str, str]:
        if not self.config.area_map:
            return {}
        root = project_root or Path(__file__).resolve().parents[3]
        map_path = root / self.config.area_map
        df = pd.read_csv(map_path)
        if not {"area_id", "area_name"}.issubset(df.columns):
            raise SchemaDriftError(
                f"Area map {map_path} must contain 'area_id' and 'area_name' columns."
            )
        return dict(
            zip(
                df["area_id"].astype(str).str.strip(),
                df["area_name"].astype(str).str.strip(),
                strict=False,
            )
        )

    def normalize(self, raw_df: pd.DataFrame, project_root: Path | None = None) -> pd.DataFrame:
        """Transform raw source rows into the aggregated Common Schema table."""
        required = {self.config.area_field, self.config.date_field, self.config.category_field}
        missing = required - set(raw_df.columns)
        if missing:
            raise SchemaDriftError(
                f"[{self.config.city}] Missing expected source columns {sorted(missing)}. "
                f"Available columns: {sorted(raw_df.columns.tolist())}"
            )

        if raw_df.empty:
            return pd.DataFrame(columns=list(CANONICAL_COLUMNS))

        cat_map = self.load_category_map(project_root)
        area_map = self.load_area_map(project_root)

        work = pd.DataFrame()
        work["area_id"] = (
            raw_df[self.config.area_field]
            .astype(str)
            .str.strip()
            .str.replace(r"\.0$", "", regex=True)
        )
        work["area_name"] = work["area_id"].map(area_map).fillna(work["area_id"])

        parsed_dates = pd.to_datetime(raw_df[self.config.date_field], errors="coerce", utc=True)
        work = work.loc[parsed_dates.notna()].copy()
        parsed_dates = parsed_dates.loc[parsed_dates.notna()]

        if self.config.time_step == TimeStep.WEEK:
            # Align every weekly bucket to Monday (ISO week start)
            period_start = (
                parsed_dates.dt.tz_convert(None)
                .dt.to_period("W-SUN")
                .apply(lambda p: p.start_time.date())
            )
        else:
            period_start = parsed_dates.dt.tz_convert(None).dt.to_period("M").dt.start_time.dt.date

        work["period_start"] = period_start
        raw_cats = (
            raw_df.loc[work.index, self.config.category_field].astype(str).str.strip().str.upper()
        )
        default_family = "protests" if self.config.city == "madagascar" else "public_order"
        work["crime_family"] = raw_cats.map(cat_map).fillna(default_family)

        invalid_areas = {"", "nan", "none", "null", "0"}
        work = work.loc[~work["area_id"].str.lower().isin(invalid_areas)]

        grouped = (
            work.groupby(["area_id", "area_name", "period_start", "crime_family"], as_index=False)
            .size()
            .rename(columns={"size": "incident_count"})
        )
        grouped["city"] = self.config.city
        grouped["time_step"] = self.config.time_step.value
        return grouped[list(CANONICAL_COLUMNS)].sort_values(
            ["period_start", "area_id", "crime_family"], ignore_index=True
        )
