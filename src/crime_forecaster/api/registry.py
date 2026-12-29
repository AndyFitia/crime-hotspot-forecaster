"""Multi-city lazy model registry, inference service, and response cache."""

from __future__ import annotations

import json
import logging
import math
import pickle
from collections import OrderedDict
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from functools import lru_cache
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from crime_forecaster.core.config import (
    get_city_config,
    get_settings,
    load_city_configs,
    load_pipeline_config,
)
from crime_forecaster.core.contracts import AreaForecast, CityConfig, TimeStep
from crime_forecaster.data.cli import generate_synthetic_city_dataset
from crime_forecaster.data.weather import OpenMeteoWeatherClient
from crime_forecaster.features.builder import (
    ALL_FEATURE_COLUMNS,
    NUMERIC_FEATURE_COLUMNS,
    build_features,
    build_next_period_features,
    complete_panel_grid,
)
from crime_forecaster.modeling.train import build_model_pipeline
from crime_forecaster.monitoring.drift import (
    CALENDAR_CLOCK_FEATURES,
    CITY_LEVEL_WEATHER_FEATURES,
    compute_feature_drift_share,
    select_yoy_monitoring_windows,
)
from crime_forecaster.monitoring.store import PredictionStore
from crime_forecaster.monitoring.trigger import evaluate_retrain_policy
from crime_forecaster.xai.audit import audit_explanation
from crime_forecaster.xai.explainer import explain_numeric_features

logger = logging.getLogger(__name__)


WeatherSource = Literal["observed", "open_meteo_forecast", "seasonal_climatology", "none"]


@dataclass
class CityRuntimeBundle:
    """In-memory runtime bundle for a single city."""

    config: CityConfig
    model: Pipeline
    model_name: str
    featured_history: pd.DataFrame
    panel_history: pd.DataFrame
    weather_history: pd.DataFrame | None
    latest_data_period: date
    feature_means: dict[str, float]
    feature_stds: dict[str, float]
    reference_mae: float
    is_demo_fallback: bool


@dataclass
class ForecastFrameResult:
    """Feature frame and horizon metadata for the target forecast period."""

    target_period: date
    data_through_period: date
    horizon_steps: int
    weather_source: WeatherSource
    feature_frame: pd.DataFrame


def current_period_start(as_of: date, time_step: TimeStep) -> date:
    """Return the canonical period start (ISO Monday or 1st of month) containing `as_of`."""
    if time_step == TimeStep.WEEK:
        return as_of - timedelta(days=as_of.weekday())
    if time_step == TimeStep.MONTH:
        return as_of.replace(day=1)
    raise ValueError(f"Unsupported time_step: {time_step}")


def advance_period(period_start: date, time_step: TimeStep, steps: int = 1) -> date:
    """Advance a canonical period start forward by `steps` periods."""
    if time_step == TimeStep.WEEK:
        return period_start + timedelta(days=7 * steps)
    if time_step == TimeStep.MONTH:
        month_index = (period_start.year * 12 + (period_start.month - 1)) + steps
        year, month_zero = divmod(month_index, 12)
        return date(year, month_zero + 1, 1)
    raise ValueError(f"Unsupported time_step: {time_step}")


def effective_max_roll_forward_steps(
    time_step: TimeStep,
    reporting_lag_days: int,
    base_max_steps: int,
) -> int:
    """Allow rolling across a city's configured reporting lag plus a short grace buffer."""
    if time_step == TimeStep.WEEK:
        lag_steps = math.ceil(max(0, reporting_lag_days) / 7) + 4
    elif time_step == TimeStep.MONTH:
        lag_steps = math.ceil(max(0, reporting_lag_days) / 30) + 2
    else:
        raise ValueError(f"Unsupported time_step: {time_step}")
    return max(base_max_steps, lag_steps)


def resolve_forecast_horizon(
    latest_data_period: date,
    as_of: date,
    time_step: TimeStep,
    max_steps: int,
) -> int:
    """Resolve recursive roll-forward steps needed to reach the current period.

    Caps large upstream reporting gaps (such as quarterly publishes) at 1 step ahead
    of the latest published snapshot to avoid uncalibrated long-horizon extrapolation.
    """
    target_now = current_period_start(as_of, time_step)
    if time_step == TimeStep.WEEK:
        steps_needed = (target_now - latest_data_period).days // 7
    elif time_step == TimeStep.MONTH:
        steps_needed = (target_now.year - latest_data_period.year) * 12 + (
            target_now.month - latest_data_period.month
        )
    else:
        raise ValueError(f"Unsupported time_step: {time_step}")

    if steps_needed <= 1:
        return 1
    if steps_needed <= max_steps:
        return steps_needed
    return 1


def _extract_panel_tail(canonical_df: pd.DataFrame, keep_periods: int = 60) -> pd.DataFrame:
    panel = complete_panel_grid(canonical_df)
    panel["period_start"] = pd.to_datetime(panel["period_start"]).dt.date
    unique_periods = sorted(panel["period_start"].unique())
    if len(unique_periods) > keep_periods:
        cutoff = unique_periods[-keep_periods]
        panel = panel[panel["period_start"] >= cutoff].copy()
    panel["incident_count"] = panel["incident_count"].astype(float)
    return panel.sort_values(["area_id", "crime_family", "period_start"], ignore_index=True)


def _area_coordinates(config: CityConfig, area_id: str) -> tuple[float, float]:
    """Deterministic area coordinates around city center until GeoJSON polygons are wired."""
    rng = np.random.default_rng(abs(hash(f"{config.city}:{area_id}")) % (2**32))
    lat_offset = float(rng.uniform(-0.08, 0.08))
    lon_offset = float(rng.uniform(-0.09, 0.09))
    return round(config.center_lat + lat_offset, 5), round(config.center_lon + lon_offset, 5)


class ForecastService:
    """Serves forecasts, hotspots, ICAI 2026 XAI audits, and monitoring per city."""

    def __init__(self) -> None:
        self._bundles: dict[str, CityRuntimeBundle] = {}
        self._forecast_cache: OrderedDict[
            tuple[str, str, date], tuple[ForecastFrameResult, list[AreaForecast]]
        ] = OrderedDict()
        self._max_forecast_cache_entries: int = 128
        self._frame_cache: OrderedDict[tuple[str, date], ForecastFrameResult] = OrderedDict()
        self._explain_cache: OrderedDict[tuple[str, str, str, date], dict[str, Any]] = OrderedDict()
        self._max_explain_cache_entries: int = 256
        self._live_weather_cache: dict[tuple[str, date], pd.DataFrame] = {}
        self.settings = get_settings()
        self.pipe_cfg = load_pipeline_config(self.settings.configs_dir)
        self.store = PredictionStore(self.settings.data_dir / "predictions")

    def clear_caches(self) -> None:
        self._forecast_cache.clear()
        self._frame_cache.clear()
        self._explain_cache.clear()
        self._live_weather_cache.clear()

    def list_cities(self) -> list[CityConfig]:
        return list(load_city_configs(self.settings.configs_dir).values())

    def loaded_bundle_names(self) -> list[str]:
        return sorted(self._bundles.keys())

    def has_trained_artifact(self, city: str) -> bool:
        return (self.settings.artifacts_dir / "models" / city / "model.pkl").exists()

    def get_bundle(self, city: str) -> CityRuntimeBundle:
        """Lazy-load a city's model and feature history to keep memory overhead low."""
        if city in self._bundles:
            return self._bundles[city]

        cfg = get_city_config(city, self.settings.configs_dir)
        model_path = self.settings.artifacts_dir / "models" / city / "model.pkl"
        meta_path = self.settings.artifacts_dir / "models" / city / "metadata.json"
        data_path = self.settings.data_dir / "processed" / f"{city}.parquet"
        weather_candidate = self.settings.data_dir / "processed" / f"{city}_weather.parquet"
        weather_path = weather_candidate if weather_candidate.exists() else None

        bundle_loaded = False
        weather_history: pd.DataFrame | None = None
        if model_path.exists() and data_path.exists():
            try:
                model = joblib.load(model_path)
                canonical_df = pd.read_parquet(data_path)
                if weather_path is not None:
                    raw_weather = pd.read_parquet(weather_path)
                    raw_weather = raw_weather.copy()
                    raw_weather["period_start"] = pd.to_datetime(
                        raw_weather["period_start"]
                    ).dt.date
                    weather_history = raw_weather
                featured = build_features(
                    canonical_df,
                    country_code=cfg.country_code,
                    weather_df=weather_history,
                )
                meta: dict[str, Any] = (
                    json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
                )
                model_name = str(meta.get("model_name", "saved_model"))
                reference_mae = float(
                    meta.get("val_metrics", {}).get("mae", cfg.benchmark_baseline_mae or 7.89)
                )
                is_demo = False
                bundle_loaded = True
            except (
                ImportError,
                OSError,
                EOFError,
                ValueError,
                AttributeError,
                KeyError,
                pickle.UnpicklingError,
            ) as exc:
                logger.warning(
                    "[%s] Failed to load trained artifact at %s (%s); "
                    "falling back to synthetic model.",
                    city,
                    model_path,
                    exc,
                )
        else:
            logger.warning(
                "[%s] No trained model.pkl found at %s; using synthetic fallback model.",
                city,
                model_path,
            )

        if not bundle_loaded:
            # Fall back to a lightweight synthetic baseline model if no trained artifact is usable
            weather_history = None
            canonical_df = generate_synthetic_city_dataset(city=city, n_areas=15, n_weeks=70)
            featured = build_features(canonical_df, country_code=cfg.country_code)
            model = build_model_pipeline("poisson_regression", random_seed=42)
            model.fit(featured[list(ALL_FEATURE_COLUMNS)], featured["incident_count"])
            model_name = "poisson_regression_demo_skeleton"
            reference_mae = float(cfg.benchmark_baseline_mae or 7.89)
            is_demo = True

        panel_history = _extract_panel_tail(canonical_df, keep_periods=60)
        latest_data_period: date = max(panel_history["period_start"])

        means = {
            col: float(featured[col].mean())
            for col in NUMERIC_FEATURE_COLUMNS
            if col in featured.columns
        }
        stds = {
            col: float(featured[col].std(ddof=0) or 1.0)
            for col in NUMERIC_FEATURE_COLUMNS
            if col in featured.columns
        }

        bundle = CityRuntimeBundle(
            config=cfg,
            model=model,
            model_name=model_name,
            featured_history=featured,
            panel_history=panel_history,
            weather_history=weather_history,
            latest_data_period=latest_data_period,
            feature_means=means,
            feature_stds=stds,
            reference_mae=reference_mae,
            is_demo_fallback=is_demo,
        )
        self._bundles[city] = bundle
        return bundle

    def _resolve_weather_for_period(
        self,
        bundle: CityRuntimeBundle,
        target_period: date,
        as_of: date,
    ) -> tuple[float, float, WeatherSource]:
        """Resolve future weather via observed -> Open-Meteo Forecast -> seasonal climatology."""
        weather_hist = bundle.weather_history
        if weather_hist is not None and not weather_hist.empty:
            obs = weather_hist[weather_hist["period_start"] == target_period]
            if not obs.empty:
                return (
                    round(float(obs["temp_mean_c"].iloc[0]), 2),
                    round(float(obs["precip_sum_mm"].iloc[0]), 2),
                    "observed",
                )

        forecast_cfg = self.pipe_cfg.get("forecasting", {})
        live_enabled = self.settings.enable_live_weather_forecast and bool(
            forecast_cfg.get("enable_live_weather_forecast", True)
        )
        if (
            not bundle.is_demo_fallback
            and live_enabled
            and (as_of - timedelta(days=45)) <= target_period <= (as_of + timedelta(days=14))
        ):
            cache_key = (bundle.config.city, as_of)
            live_df = self._live_weather_cache.get(cache_key)
            if live_df is None:
                timeout = float(forecast_cfg.get("weather_forecast_timeout_seconds", 3.5))
                try:
                    live_df = OpenMeteoWeatherClient(bundle.config).fetch_and_aggregate_forecast(
                        past_days=14,
                        forecast_days=14,
                        timeout=timeout,
                        max_retries=0,
                    )
                except Exception as exc:
                    logger.warning(
                        "[%s] Open-Meteo forecast lookup failed (%s); using seasonal climatology.",
                        bundle.config.city,
                        exc,
                    )
                    live_df = pd.DataFrame()
                self._live_weather_cache[cache_key] = live_df

            if not live_df.empty and "period_start" in live_df.columns:
                match = live_df[live_df["period_start"] == target_period]
                if not match.empty:
                    return (
                        round(float(match["temp_mean_c"].iloc[0]), 2),
                        round(float(match["precip_sum_mm"].iloc[0]), 2),
                        "open_meteo_forecast",
                    )

        if weather_hist is not None and not weather_hist.empty:
            hist_dates = pd.to_datetime(weather_hist["period_start"])
            if bundle.config.time_step == TimeStep.WEEK:
                target_week = target_period.isocalendar().week
                subset = weather_hist[hist_dates.dt.isocalendar().week == target_week]
                if subset.empty:
                    subset = weather_hist[hist_dates.dt.month == target_period.month]
            else:
                subset = weather_hist[hist_dates.dt.month == target_period.month]
            if subset.empty:
                subset = weather_hist
            return (
                round(float(subset["temp_mean_c"].mean()), 2),
                round(float(subset["precip_sum_mm"].mean()), 2),
                "seasonal_climatology",
            )

        return 0.0, 0.0, "none"

    def _build_recursive_forecast_frame(
        self,
        bundle: CityRuntimeBundle,
        as_of: date | None = None,
    ) -> ForecastFrameResult:
        eval_date = as_of or datetime.now(UTC).date()
        forecast_cfg = self.pipe_cfg.get("forecasting", {})
        base_max_steps = int(
            forecast_cfg.get("max_weekly_roll_forward_steps", 4)
            if bundle.config.time_step == TimeStep.WEEK
            else forecast_cfg.get("max_monthly_roll_forward_steps", 2)
        )
        max_steps = effective_max_roll_forward_steps(
            bundle.config.time_step,
            bundle.config.reporting_lag_days,
            base_max_steps,
        )
        horizon_steps = resolve_forecast_horizon(
            bundle.latest_data_period,
            eval_date,
            bundle.config.time_step,
            max_steps,
        )

        work_panel = bundle.panel_history.copy()
        step_period = bundle.latest_data_period
        weather_src: WeatherSource = "none"
        step_features = pd.DataFrame()

        for step in range(1, horizon_steps + 1):
            step_period = advance_period(bundle.latest_data_period, bundle.config.time_step, step)
            temp_c, precip_mm, weather_src = self._resolve_weather_for_period(
                bundle, step_period, eval_date
            )
            step_features = build_next_period_features(
                work_panel,
                step_period,
                country_code=bundle.config.country_code,
                temp_mean_c=temp_c,
                precip_sum_mm=precip_mm,
            )
            step_preds = np.clip(
                bundle.model.predict(step_features[list(ALL_FEATURE_COLUMNS)]), 0.0, None
            )
            step_features["predicted_count"] = step_preds

            if step < horizon_steps:
                appended = step_features[
                    ["city", "area_id", "area_name", "period_start", "time_step", "crime_family"]
                ].copy()
                appended["incident_count"] = step_preds.astype(float)
                work_panel = pd.concat([work_panel, appended], ignore_index=True).sort_values(
                    ["area_id", "crime_family", "period_start"], ignore_index=True
                )

        return ForecastFrameResult(
            target_period=step_period,
            data_through_period=bundle.latest_data_period,
            horizon_steps=horizon_steps,
            weather_source=weather_src,
            feature_frame=step_features,
        )

    def _get_or_build_forecast_frame(
        self,
        bundle: CityRuntimeBundle,
        as_of: date,
    ) -> ForecastFrameResult:
        cache_key = (bundle.config.city, as_of)
        cached = self._frame_cache.get(cache_key)
        if cached is not None:
            self._frame_cache.move_to_end(cache_key)
            return cached
        result = self._build_recursive_forecast_frame(bundle, as_of=as_of)
        self._frame_cache[cache_key] = result
        if len(self._frame_cache) > self._max_forecast_cache_entries:
            self._frame_cache.popitem(last=False)
        return result

    def forecast_city(
        self,
        city: str,
        crime_family: str | None = None,
        as_of: date | None = None,
    ) -> tuple[CityRuntimeBundle, ForecastFrameResult, list[AreaForecast]]:
        """Predict incident counts per area with recursive roll-forward and Poisson bounds."""
        bundle = self.get_bundle(city)
        eval_date = as_of or datetime.now(UTC).date()
        family_key = crime_family or "all"
        cache_key = (city, family_key, eval_date)
        cached = self._forecast_cache.get(cache_key)

        if cached is not None:
            self._forecast_cache.move_to_end(cache_key)
            frame_result, forecasts = cached
        else:
            frame_result = self._get_or_build_forecast_frame(bundle, eval_date)
            rows = frame_result.feature_frame.copy()
            if crime_family and crime_family != "all":
                rows = rows[rows["crime_family"] == crime_family].copy().reset_index(drop=True)

            if rows.empty:
                return bundle, frame_result, []

            if not crime_family or crime_family == "all":
                agg = (
                    rows.groupby(["area_id", "area_name"], as_index=False)
                    .agg(
                        predicted_count=("predicted_count", "sum"),
                        previous_period_count=("previous_period_count", "sum"),
                    )
                    .sort_values("predicted_count", ascending=False)
                )
                display_family = "all"
            else:
                agg = rows[["area_id", "area_name", "predicted_count", "previous_period_count"]]
                display_family = crime_family

            horizon_scale = float(np.sqrt(max(1, frame_result.horizon_steps)))
            forecasts = []
            for row in agg.itertuples(index=False):
                pred_val = float(row.predicted_count)
                prev_val = float(row.previous_period_count)
                # Poisson 95% approximate uncertainty interval widened by sqrt(horizon_steps)
                margin = 1.96 * horizon_scale * float(np.sqrt(max(pred_val, 1.0)))
                delta_pct = (
                    round(((pred_val - prev_val) / prev_val) * 100.0, 2) if prev_val > 0 else 0.0
                )
                lat, lon = _area_coordinates(bundle.config, str(row.area_id))
                forecasts.append(
                    AreaForecast(
                        area_id=str(row.area_id),
                        area_name=str(row.area_name),
                        period_start=frame_result.target_period,
                        crime_family=display_family,
                        predicted_count=round(pred_val, 2),
                        lower_bound=round(max(0.0, pred_val - margin), 2),
                        upper_bound=round(pred_val + margin, 2),
                        previous_period_count=round(prev_val, 2),
                        delta_pct=delta_pct,
                        latitude=lat,
                        longitude=lon,
                    )
                )

            self._forecast_cache[cache_key] = (frame_result, forecasts)
            if len(self._forecast_cache) > self._max_forecast_cache_entries:
                self._forecast_cache.popitem(last=False)

        # Log predictions for Stage 9 Evidently monitoring
        self.store.log_predictions(
            city=city,
            model_version=bundle.model_name,
            records=[f.model_dump(mode="json") for f in forecasts[:25]],
        )
        return bundle, frame_result, forecasts

    def explain_area(
        self,
        city: str,
        area_id: str,
        crime_family: str = "property",
        as_of: date | None = None,
    ) -> dict[str, Any]:
        """Return local feature attributions + ICAI 2026 Robustness/Fidelity/Trust Score."""
        eval_date = as_of or datetime.now(UTC).date()
        cache_key = (city, area_id, crime_family, eval_date)
        cached = self._explain_cache.get(cache_key)
        if cached is not None:
            self._explain_cache.move_to_end(cache_key)
            return cached

        bundle = self.get_bundle(city)
        frame_result = self._get_or_build_forecast_frame(bundle, eval_date)
        rows = frame_result.feature_frame
        subset = rows[(rows["area_id"] == area_id) & (rows["crime_family"] == crime_family)]
        if subset.empty:
            subset = rows[rows["area_id"] == area_id].head(1)
        if subset.empty:
            subset = rows.head(1)

        row_df = subset.iloc[[0]].copy().reset_index(drop=True)
        area_name = str(row_df["area_name"].iloc[0])
        resolved_family = str(row_df["crime_family"].iloc[0])
        pred_val = float(
            np.clip(bundle.model.predict(row_df[list(ALL_FEATURE_COLUMNS)])[0], 0.0, None)
        )

        contributions = explain_numeric_features(
            model=bundle.model,
            row_df=row_df[list(ALL_FEATURE_COLUMNS)],
            background_means=bundle.feature_means,
            numeric_features=NUMERIC_FEATURE_COLUMNS,
        )

        # Run ICAI 2026 Trust Certification Audit (Ralinirina et al.)
        x_vec = row_df[list(NUMERIC_FEATURE_COLUMNS)].iloc[0].to_numpy(dtype=float)
        means_vec = np.array(
            [bundle.feature_means[c] for c in NUMERIC_FEATURE_COLUMNS], dtype=float
        )
        stds_vec = np.array([bundle.feature_stds[c] for c in NUMERIC_FEATURE_COLUMNS], dtype=float)

        def _predict_vec(vec: np.ndarray) -> float:
            probe = row_df[list(ALL_FEATURE_COLUMNS)].copy()
            for idx, col in enumerate(NUMERIC_FEATURE_COLUMNS):
                probe[col] = float(vec[idx])
            return float(np.clip(bundle.model.predict(probe)[0], 0.0, None))

        def _explain_vec(vec: np.ndarray) -> np.ndarray:
            probe = row_df[list(ALL_FEATURE_COLUMNS)].copy()
            for idx, col in enumerate(NUMERIC_FEATURE_COLUMNS):
                probe[col] = float(vec[idx])
            contribs = explain_numeric_features(
                model=bundle.model,
                row_df=probe,
                background_means=bundle.feature_means,
                numeric_features=NUMERIC_FEATURE_COLUMNS,
            )
            contrib_map = {c.feature: c.shap_value for c in contribs}
            return np.array([contrib_map.get(c, 0.0) for c in NUMERIC_FEATURE_COLUMNS], dtype=float)

        xai_cfg = self.pipe_cfg["xai_audit"]
        audit = audit_explanation(
            predict_fn=_predict_vec,
            explain_fn=_explain_vec,
            x=x_vec,
            feature_means=means_vec,
            feature_stds=stds_vec,
            explainer_name="Occlusion/SHAP",
            sigma=float(xai_cfg["perturbation_sigma"]),
            n_perturbations=min(10, int(xai_cfg["n_perturbations"])),
            alpha=float(xai_cfg["alpha_robustness"]),
            beta=float(xai_cfg["beta_fidelity"]),
            min_certified_score=float(xai_cfg["min_certified_trust_score"]),
        )

        result: dict[str, Any] = {
            "city": city,
            "area_id": str(row_df["area_id"].iloc[0]),
            "area_name": area_name,
            "target_period": frame_result.target_period,
            "data_through_period": frame_result.data_through_period,
            "forecast_horizon_steps": frame_result.horizon_steps,
            "crime_family": resolved_family,
            "predicted_count": round(pred_val, 2),
            "contributions": contributions,
            "audit": audit,
            "ethical_caveat": bundle.config.ethical_caveat,
        }
        self._explain_cache[cache_key] = result
        if len(self._explain_cache) > self._max_explain_cache_entries:
            self._explain_cache.popitem(last=False)
        return result

    def monitoring_summary(self, city: str) -> dict[str, Any]:
        """Evaluate season-matched YoY feature drift and retrain trigger state."""
        bundle = self.get_bundle(city)
        mon_cfg = self.pipe_cfg["monitoring"]
        hist = bundle.featured_history
        win = int(
            mon_cfg.get("yoy_window_weeks", 12)
            if bundle.config.time_step == TimeStep.WEEK
            else mon_cfg.get("yoy_window_months", 6)
        )
        ref_df, cur_df = select_yoy_monitoring_windows(
            hist,
            time_step=bundle.config.time_step,
            window_periods=win,
        )
        monitored_cols = [c for c in NUMERIC_FEATURE_COLUMNS if c not in CALENDAR_CLOCK_FEATURES]

        drift_share, p_values = compute_feature_drift_share(
            reference_df=ref_df,
            current_df=cur_df,
            feature_columns=monitored_cols,
            p_value_threshold=float(mon_cfg.get("p_value_threshold", 0.05)),
            min_ks_stat=float(mon_cfg.get("min_ks_stat_threshold", 0.08)),
            deduplicate_by_period_columns=tuple(CITY_LEVEL_WEATHER_FEATURES),
        )
        cur_preds = np.clip(bundle.model.predict(cur_df[list(ALL_FEATURE_COLUMNS)]), 0.0, None)
        live_mae = float(
            np.mean(np.abs(cur_df["incident_count"].to_numpy(dtype=float) - cur_preds))
        )

        status = evaluate_retrain_policy(
            city=city,
            drifted_feature_share=drift_share,
            live_mae=live_mae,
            reference_mae=bundle.reference_mae,
            mae_degradation_ratio_threshold=float(mon_cfg["mae_degradation_ratio_threshold"]),
            drift_share_threshold=float(mon_cfg["drift_share_threshold"]),
        )
        return {"status": status, "p_values": p_values}


@lru_cache(maxsize=1)
def get_forecast_service() -> ForecastService:
    return ForecastService()
