"""Abstract adapter contract and plugin registry for country-agnostic ingestion."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Iterator
from datetime import date, timedelta
from pathlib import Path

import httpx
import pandas as pd

from crime_forecaster.core.config import get_settings
from crime_forecaster.core.contracts import CANONICAL_COLUMNS, CityConfig, TimeStep
from crime_forecaster.core.exceptions import AdapterNotFoundError, SchemaDriftError
from crime_forecaster.data.validation import validate_raw_source_schema

logger = logging.getLogger(__name__)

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

    @property
    def expected_source_columns(self) -> list[str]:
        return [
            self.config.area_field,
            self.config.date_field,
            self.config.category_field,
        ]

    @staticmethod
    def iter_quarters(start_date: date, end_date: date) -> Iterator[tuple[str, date, date]]:
        if start_date > end_date:
            return
        year = start_date.year
        quarter = (start_date.month - 1) // 3 + 1
        while True:
            q_start = date(year, 3 * (quarter - 1) + 1, 1)
            next_q_start = date(year + 1, 1, 1) if quarter == 4 else date(year, 3 * quarter + 1, 1)
            q_end = next_q_start - timedelta(days=1)
            if q_start > end_date:
                break
            yield f"{year}_Q{quarter}", q_start, q_end
            if quarter == 4:
                year += 1
                quarter = 1
            else:
                quarter += 1

    @staticmethod
    def write_parquet_atomic(df: pd.DataFrame, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(".parquet.tmp")
        df.to_parquet(tmp_path, index=False)
        tmp_path.replace(path)

    def filter_date_range(
        self,
        df: pd.DataFrame,
        start_date: date,
        end_date: date,
    ) -> pd.DataFrame:
        if df.empty:
            return df
        parsed_dates = (
            pd.to_datetime(df[self.config.date_field], errors="coerce", utc=True)
            .dt.tz_convert(None)
            .dt.normalize()
        )
        mask = (
            parsed_dates.notna()
            & (parsed_dates >= pd.Timestamp(start_date))
            & (parsed_dates <= pd.Timestamp(end_date))
        )
        filtered: pd.DataFrame = df.loc[mask].reset_index(drop=True)
        return filtered

    def fetch_cached_chunks(
        self,
        start_date: date,
        end_date: date,
        chunks: Iterable[tuple[str, date, date]],
        fetch_chunk_fn: Callable[[httpx.Client, date, date], pd.DataFrame],
        *,
        use_cache: bool = True,
        today: date | None = None,
        headers: dict[str, str] | None = None,
    ) -> pd.DataFrame:
        settings = get_settings()
        raw_dir = settings.data_dir / "raw" / self.config.city
        ref_today = today or date.today()

        frames: list[pd.DataFrame] = []
        with httpx.Client(
            timeout=60.0,
            headers=headers or {},
            follow_redirects=True,
        ) as client:
            for label, chunk_start, chunk_end in chunks:
                cache_path = raw_dir / f"{label}.parquet"
                is_completed = chunk_end < ref_today

                if use_cache and is_completed and cache_path.exists():
                    logger.info("[%s] Reading cached chunk %s", self.config.city, cache_path)
                    chunk_df = pd.read_parquet(cache_path)
                else:
                    fetch_end = chunk_end if is_completed else min(chunk_end, end_date)
                    chunk_df = fetch_chunk_fn(client, chunk_start, fetch_end)
                    if use_cache:
                        self.write_parquet_atomic(chunk_df, cache_path)

                if not chunk_df.empty:
                    frames.append(chunk_df)

        if not frames:
            return pd.DataFrame(columns=self.expected_source_columns)

        raw_df = pd.concat(frames, ignore_index=True)
        validate_raw_source_schema(
            raw_df,
            expected_columns=self.expected_source_columns,
            city=self.config.city,
        )
        return self.filter_date_range(raw_df, start_date, end_date)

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
        df = pd.read_csv(map_path, dtype=str, keep_default_na=False)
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

        invalid_areas = {"", "nan", "none", "null", "0", "nsa"}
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
