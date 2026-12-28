"""Leak-free spatiotemporal feature builder.

CRITICAL ANTI-LEAKAGE RULE:
Every lag and rolling statistic MUST use `.shift(1)` or greater within each
(area_id, crime_family) time series sorted ascending by `period_start`.
Future incident counts must NEVER enter features for period t.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import holidays as holidays_lib
import numpy as np
import pandas as pd

from crime_forecaster.core.contracts import TimeStep

NUMERIC_FEATURE_COLUMNS: tuple[str, ...] = (
    "lag_1",
    "lag_2",
    "lag_4",
    "lag_52",
    "rolling_mean_4",
    "rolling_mean_12",
    "rolling_std_4",
    "period_sin",
    "period_cos",
    "month",
    "has_public_holiday",
    "temp_mean_c",
    "precip_sum_mm",
)

CATEGORICAL_FEATURE_COLUMNS: tuple[str, ...] = (
    "area_id",
    "crime_family",
)

ALL_FEATURE_COLUMNS: tuple[str, ...] = NUMERIC_FEATURE_COLUMNS + CATEGORICAL_FEATURE_COLUMNS


def _merge_weather_features(
    panel: pd.DataFrame,
    weather_path: str | Path | None = None,
    weather_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Left-merge optional city weather by city and period_start."""
    work = panel.copy()

    if weather_df is None and weather_path is not None:
        path = Path(weather_path)
        weather_df = None if not path.exists() else pd.read_parquet(path)

    if weather_df is not None:
        required = {"city", "period_start", "temp_mean_c", "precip_sum_mm"}
        if required.issubset(weather_df.columns):
            weather = weather_df[["city", "period_start", "temp_mean_c", "precip_sum_mm"]].copy()
            weather["city"] = weather["city"].astype(str)
            weather["period_start"] = pd.to_datetime(
                weather["period_start"], errors="coerce"
            ).dt.normalize()
            work["city"] = work["city"].astype(str)
            work["period_start"] = pd.to_datetime(work["period_start"])
            weather = weather.drop_duplicates(["city", "period_start"])
            work = work.merge(
                weather,
                on=["city", "period_start"],
                how="left",
                validate="many_to_one",
            )

    for column in ("temp_mean_c", "precip_sum_mm"):
        if column not in work.columns:
            work[column] = 0.0
        else:
            work[column] = work[column].fillna(0.0).astype(float)

    return work


def _complete_panel_grid(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing (area_id, crime_family, period_start) cells with 0 counts.

    Without a complete grid, `.shift(1)` could jump across missing weeks.
    """
    work = df.copy()
    work["period_start"] = pd.to_datetime(work["period_start"])
    city = str(work["city"].iloc[0])
    time_step = str(work["time_step"].iloc[0])
    freq = "W-MON" if time_step == TimeStep.WEEK.value else "MS"

    all_periods = pd.date_range(
        start=work["period_start"].min(),
        end=work["period_start"].max(),
        freq=freq,
    )
    areas = work[["area_id", "area_name"]].drop_duplicates(subset=["area_id"])
    families = sorted(work["crime_family"].unique())

    grid_index = pd.MultiIndex.from_product(
        [areas["area_id"].tolist(), families, all_periods],
        names=["area_id", "crime_family", "period_start"],
    )
    grid = grid_index.to_frame(index=False)
    grid = grid.merge(areas, on="area_id", how="left")
    merged = grid.merge(
        work[["area_id", "crime_family", "period_start", "incident_count"]],
        on=["area_id", "crime_family", "period_start"],
        how="left",
    )
    merged["incident_count"] = merged["incident_count"].fillna(0).astype(int)
    merged["city"] = city
    merged["time_step"] = time_step
    return merged.sort_values(["area_id", "crime_family", "period_start"], ignore_index=True)


def build_features(
    canonical_df: pd.DataFrame,
    country_code: str = "US",
    lags: Sequence[int] = (1, 2, 4, 52),
    rolling_windows: Sequence[int] = (4, 12),
    dropna_lags: bool = True,
    weather_path: str | Path | None = None,
    weather_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build strictly causal tabular features from a Common Schema DataFrame."""
    if canonical_df.empty:
        return canonical_df.copy()

    panel = _complete_panel_grid(canonical_df)
    grp = panel.groupby(["area_id", "crime_family"], sort=False)["incident_count"]

    # `lag_52` means "same period last year": 52 weekly periods, but 12 monthly ones
    is_weekly = panel["time_step"].iloc[0] == TimeStep.WEEK.value
    seasonal_shift = 52 if is_weekly else 12

    # Strictly causal lags: shift(k) uses ONLY observations k periods in the past
    for lag in lags:
        panel[f"lag_{lag}"] = grp.shift(seasonal_shift if lag == 52 else lag)

    # Ensure standard columns exist even when monthly config uses smaller seasonal lags
    for col in ("lag_1", "lag_2", "lag_4", "lag_52"):
        if col not in panel.columns:
            fallback_lag = seasonal_shift if col == "lag_52" else int(col.split("_")[1])
            panel[col] = grp.shift(fallback_lag)

    shifted = grp.shift(1)
    for win in rolling_windows:
        panel[f"rolling_mean_{win}"] = shifted.groupby(
            [panel["area_id"], panel["crime_family"]], sort=False
        ).transform(lambda s, w=win: s.rolling(window=w, min_periods=1).mean())

    for col, fallback_win in (("rolling_mean_4", 4), ("rolling_mean_12", 12)):
        if col not in panel.columns:
            panel[col] = shifted.groupby(
                [panel["area_id"], panel["crime_family"]], sort=False
            ).transform(lambda s, w=fallback_win: s.rolling(window=w, min_periods=1).mean())

    panel["rolling_std_4"] = (
        shifted.groupby([panel["area_id"], panel["crime_family"]], sort=False)
        .transform(lambda s: s.rolling(window=4, min_periods=1).std())
        .fillna(0.0)
    )

    # Calendar seasonality
    iso_week = panel["period_start"].dt.isocalendar().week.astype(float)
    panel["month"] = panel["period_start"].dt.month.astype(float)
    panel["period_sin"] = np.sin(2.0 * np.pi * iso_week / 52.0)
    panel["period_cos"] = np.cos(2.0 * np.pi * iso_week / 52.0)

    # Country-aware holiday indicator
    years = sorted(panel["period_start"].dt.year.unique().tolist())
    try:
        country_holidays = holidays_lib.country_holidays(country_code, years=years)
        holiday_dates = set(country_holidays.keys())
    except NotImplementedError:
        holiday_dates = set()

    span_days = 7 if is_weekly else 30

    def _period_has_holiday(ts: pd.Timestamp) -> float:
        d = ts.date()
        return float(
            any((d + pd.Timedelta(days=offset)) in holiday_dates for offset in range(span_days))
        )

    unique_periods = panel["period_start"].drop_duplicates()
    holiday_map = {ts: _period_has_holiday(ts) for ts in unique_periods}
    panel["has_public_holiday"] = panel["period_start"].map(holiday_map).astype(float)

    panel = _merge_weather_features(panel, weather_path=weather_path, weather_df=weather_df)

    if dropna_lags:
        # Fill long seasonal lag_52 with rolling_mean_12 so shorter histories remain usable
        panel["lag_52"] = panel["lag_52"].fillna(panel["rolling_mean_12"])
        panel = panel.dropna(subset=["lag_1", "lag_2", "lag_4", "rolling_mean_4"]).reset_index(
            drop=True
        )

    panel["period_start"] = panel["period_start"].dt.date
    return panel
