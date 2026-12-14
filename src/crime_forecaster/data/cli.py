"""CLI entrypoint for Stage 1 data ingestion & synthetic CI fixture generation."""

from __future__ import annotations

import argparse
import logging
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from crime_forecaster.core.config import get_city_config, get_settings
from crime_forecaster.core.contracts import CANONICAL_COLUMNS
from crime_forecaster.core.logging import configure_logging
from crime_forecaster.data.base import get_adapter
from crime_forecaster.data.validation import (
    WEATHER_COLUMNS,
    validate_canonical_dataframe,
    validate_weather_dataframe,
)
from crime_forecaster.data.weather import OpenMeteoWeatherClient

logger = logging.getLogger(__name__)


def generate_synthetic_city_dataset(
    city: str = "chicago",
    n_areas: int = 15,
    n_weeks: int = 120,
    start_date: date = date(2024, 1, 1),
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a deterministic Common-Schema dataset for local development and CI tests.

    Includes seasonal variation, area-level heterogeneity, and Poisson noise.
    """
    rng = np.random.default_rng(seed)
    families = ["violent", "property", "vehicle", "drugs", "public_order"]
    family_scale = {
        "violent": 12.0,
        "property": 28.0,
        "vehicle": 9.0,
        "drugs": 6.0,
        "public_order": 7.0,
    }
    area_names = [
        "Rogers Park",
        "West Ridge",
        "Uptown",
        "Lincoln Square",
        "North Center",
        "Lake View",
        "Lincoln Park",
        "Near North Side",
        "Edison Park",
        "Norwood Park",
        "Austin",
        "Near West Side",
        "Loop",
        "South Shore",
        "Englewood",
    ]

    # Align start_date to Monday
    monday = start_date - timedelta(days=start_date.weekday())
    area_factors = rng.uniform(0.5, 2.2, size=n_areas)

    rows: list[dict[str, object]] = []
    for week_idx in range(n_weeks):
        period = monday + timedelta(days=7 * week_idx)
        # Summer peak seasonal wave
        seasonal = 1.0 + 0.18 * np.sin(2.0 * np.pi * (period.timetuple().tm_yday - 80) / 365.25)
        # Mild downward trend in 2025+ echoing Chicago's real 2024->2025 gradual drift
        trend = 0.92 if period.year >= 2025 else 1.0
        for area_idx in range(n_areas):
            area_id = str(area_idx + 1)
            area_name = area_names[area_idx % len(area_names)]
            for fam in families:
                lam = max(0.5, family_scale[fam] * area_factors[area_idx] * seasonal * trend)
                count = int(rng.poisson(lam))
                rows.append(
                    {
                        "city": city,
                        "area_id": area_id,
                        "area_name": area_name,
                        "period_start": period,
                        "time_step": "week",
                        "crime_family": fam,
                        "incident_count": count,
                    }
                )

    df = pd.DataFrame(rows)[list(CANONICAL_COLUMNS)]
    validate_canonical_dataframe(df, expected_city=city)
    return df


def generate_synthetic_weather(
    city: str = "chicago",
    time_step: str = "week",
    n_periods: int = 120,
    start_date: date = date(2024, 1, 1),
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base_start = (
        start_date - timedelta(days=start_date.weekday())
        if time_step == "week"
        else start_date.replace(day=1)
    )
    rows: list[dict[str, object]] = []
    for idx in range(n_periods):
        if time_step == "week":
            period = base_start + timedelta(days=7 * idx)
        else:
            period = (pd.Timestamp(base_start) + pd.DateOffset(months=idx)).date()
        seasonal = np.sin(2.0 * np.pi * (period.timetuple().tm_yday - 110) / 365.25)
        temp = round(float(10.0 + 14.0 * seasonal + rng.normal(0.0, 2.0)), 2)
        precip = round(float(max(0.0, rng.gamma(shape=1.5, scale=8.0))), 2)
        rows.append(
            {
                "city": city,
                "period_start": period,
                "time_step": time_step,
                "temp_mean_c": temp,
                "precip_sum_mm": precip,
            }
        )
    df = pd.DataFrame(rows)[list(WEATHER_COLUMNS)]
    validate_weather_dataframe(df, expected_city=city)
    return df


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description="Ingest city data into Common Schema Parquet.")
    parser.add_argument("--city", required=True, help="City key from configs/cities/<city>.yaml")
    parser.add_argument("--start", default="2024-01-01", help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", default="2026-09-20", help="End date (YYYY-MM-DD)")
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Generate deterministic synthetic fixture instead of calling live external API",
    )
    parser.add_argument("--output", default=None, help="Optional custom output Parquet path")
    args = parser.parse_args()

    settings = get_settings()
    cfg = get_city_config(args.city)

    if args.synthetic:
        canonical = generate_synthetic_city_dataset(city=cfg.city)
    else:
        adapter = get_adapter(cfg)
        raw = adapter.fetch_raw(date.fromisoformat(args.start), date.fromisoformat(args.end))
        canonical = adapter.normalize(raw)

    validate_canonical_dataframe(canonical, expected_city=cfg.city)

    out_path = (
        Path(args.output)
        if args.output
        else (settings.data_dir / "processed" / f"{cfg.city}.parquet")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canonical.to_parquet(out_path, index=False)
    logger.info("Saved %d canonical rows to %s", len(canonical), out_path)


def main_weather() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description="Ingest city historical weather Parquet.")
    parser.add_argument("--city", required=True, help="City key from configs/cities/<city>.yaml")
    parser.add_argument("--start", default="2024-01-01", help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", default="2026-09-20", help="End date (YYYY-MM-DD)")
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Generate deterministic synthetic weather instead of calling Open-Meteo",
    )
    parser.add_argument("--output", default=None, help="Optional custom output Parquet path")
    args = parser.parse_args()

    settings = get_settings()
    cfg = get_city_config(args.city)

    if args.synthetic:
        weather_df = generate_synthetic_weather(city=cfg.city, time_step=cfg.time_step.value)
    else:
        weather_df = OpenMeteoWeatherClient(cfg).fetch_and_aggregate(
            date.fromisoformat(args.start),
            date.fromisoformat(args.end),
        )
    validate_weather_dataframe(weather_df, expected_city=cfg.city)

    out_path = (
        Path(args.output)
        if args.output
        else (settings.data_dir / "processed" / f"{cfg.city}_weather.parquet")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    weather_df.to_parquet(out_path, index=False)
    logger.info("Saved %d weather rows to %s", len(weather_df), out_path)


if __name__ == "__main__":
    main()
