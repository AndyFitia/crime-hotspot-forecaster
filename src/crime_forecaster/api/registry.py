"""Multi-city lazy model registry, inference service, and response cache."""

from __future__ import annotations

import json
import logging
import pickle
from collections import OrderedDict
from dataclasses import dataclass
from datetime import date, timedelta
from functools import lru_cache
from typing import Any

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
from crime_forecaster.features.builder import (
    ALL_FEATURE_COLUMNS,
    NUMERIC_FEATURE_COLUMNS,
    build_features,
)
from crime_forecaster.modeling.train import build_model_pipeline
from crime_forecaster.monitoring.drift import compute_feature_drift_share
from crime_forecaster.monitoring.store import PredictionStore
from crime_forecaster.monitoring.trigger import evaluate_retrain_policy
from crime_forecaster.xai.audit import audit_explanation
from crime_forecaster.xai.explainer import explain_numeric_features

logger = logging.getLogger(__name__)


@dataclass
class CityRuntimeBundle:
    """In-memory runtime bundle for a single city."""

    config: CityConfig
    model: Pipeline
    model_name: str
    featured_history: pd.DataFrame
    feature_means: dict[str, float]
    feature_stds: dict[str, float]
    reference_mae: float
    is_demo_fallback: bool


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
        self._forecast_cache: dict[tuple[str, str], tuple[date, list[AreaForecast]]] = {}
        self._explain_cache: OrderedDict[tuple[str, str, str], dict[str, Any]] = OrderedDict()
        self._max_explain_cache_entries: int = 256
        self.settings = get_settings()
        self.pipe_cfg = load_pipeline_config(self.settings.configs_dir)
        self.store = PredictionStore(self.settings.data_dir / "predictions")

    def clear_caches(self) -> None:
        self._forecast_cache.clear()
        self._explain_cache.clear()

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
        if model_path.exists() and data_path.exists():
            try:
                model = joblib.load(model_path)
                canonical_df = pd.read_parquet(data_path)
                featured = build_features(
                    canonical_df,
                    country_code=cfg.country_code,
                    weather_path=weather_path,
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
            canonical_df = generate_synthetic_city_dataset(city=city, n_areas=15, n_weeks=70)
            featured = build_features(canonical_df, country_code=cfg.country_code)
            model = build_model_pipeline("poisson_regression", random_seed=42)
            model.fit(featured[list(ALL_FEATURE_COLUMNS)], featured["incident_count"])
            model_name = "poisson_regression_demo_skeleton"
            reference_mae = float(cfg.benchmark_baseline_mae or 7.89)
            is_demo = True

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
            feature_means=means,
            feature_stds=stds,
            reference_mae=reference_mae,
            is_demo_fallback=is_demo,
        )
        self._bundles[city] = bundle
        return bundle

    def _latest_feature_frame(self, bundle: CityRuntimeBundle) -> tuple[date, pd.DataFrame]:
        hist = bundle.featured_history
        latest_period: date = max(hist["period_start"])
        delta_days = 7 if bundle.config.time_step == TimeStep.WEEK else 30
        target_period = latest_period + timedelta(days=delta_days)
        latest_rows = hist[hist["period_start"] == latest_period].copy().reset_index(drop=True)
        return target_period, latest_rows

    def forecast_city(
        self,
        city: str,
        crime_family: str | None = None,
    ) -> tuple[CityRuntimeBundle, date, list[AreaForecast]]:
        """Predict next period incident counts per area (with Poisson uncertainty bounds)."""
        bundle = self.get_bundle(city)
        family_key = crime_family or "all"
        cache_key = (city, family_key)
        cached = self._forecast_cache.get(cache_key)

        if cached is not None:
            target_period, forecasts = cached
        else:
            target_period, rows = self._latest_feature_frame(bundle)
            if crime_family and crime_family != "all":
                rows = rows[rows["crime_family"] == crime_family].copy().reset_index(drop=True)

            if rows.empty:
                return bundle, target_period, []

            preds = np.clip(bundle.model.predict(rows[list(ALL_FEATURE_COLUMNS)]), 0.0, None)
            rows["predicted_count"] = preds

            if not crime_family or crime_family == "all":
                agg = (
                    rows.groupby(["area_id", "area_name"], as_index=False)
                    .agg(
                        predicted_count=("predicted_count", "sum"),
                        previous_period_count=("incident_count", "sum"),
                    )
                    .sort_values("predicted_count", ascending=False)
                )
                display_family = "all"
            else:
                agg = rows[["area_id", "area_name", "predicted_count", "incident_count"]].rename(
                    columns={"incident_count": "previous_period_count"}
                )
                display_family = crime_family

            forecasts = []
            for row in agg.itertuples(index=False):
                pred_val = float(row.predicted_count)
                prev_val = float(row.previous_period_count)
                # Poisson 95% approximate uncertainty interval: lambda +/- 1.96 * sqrt(lambda)
                margin = 1.96 * float(np.sqrt(max(pred_val, 1.0)))
                delta_pct = (
                    round(((pred_val - prev_val) / prev_val) * 100.0, 2) if prev_val > 0 else 0.0
                )
                lat, lon = _area_coordinates(bundle.config, str(row.area_id))
                forecasts.append(
                    AreaForecast(
                        area_id=str(row.area_id),
                        area_name=str(row.area_name),
                        period_start=target_period,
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

            self._forecast_cache[cache_key] = (target_period, forecasts)

        # Log predictions for Stage 9 Evidently monitoring
        self.store.log_predictions(
            city=city,
            model_version=bundle.model_name,
            records=[f.model_dump(mode="json") for f in forecasts[:25]],
        )
        return bundle, target_period, forecasts

    def explain_area(
        self,
        city: str,
        area_id: str,
        crime_family: str = "property",
    ) -> dict[str, Any]:
        """Return local feature attributions + ICAI 2026 Robustness/Fidelity/Trust Score."""
        cache_key = (city, area_id, crime_family)
        cached = self._explain_cache.get(cache_key)
        if cached is not None:
            self._explain_cache.move_to_end(cache_key)
            return cached

        bundle = self.get_bundle(city)
        target_period, rows = self._latest_feature_frame(bundle)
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
            "target_period": target_period,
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
        """Evaluate feature drift (recent tail vs reference window) and retrain trigger."""
        bundle = self.get_bundle(city)
        hist = bundle.featured_history
        periods = sorted(hist["period_start"].unique())
        cutoff = periods[int(len(periods) * 0.75)]
        ref_df = hist[hist["period_start"] <= cutoff]
        cur_df = hist[hist["period_start"] > cutoff]

        drift_share, p_values = compute_feature_drift_share(
            reference_df=ref_df,
            current_df=cur_df,
            feature_columns=NUMERIC_FEATURE_COLUMNS,
        )
        cur_preds = np.clip(bundle.model.predict(cur_df[list(ALL_FEATURE_COLUMNS)]), 0.0, None)
        live_mae = float(
            np.mean(np.abs(cur_df["incident_count"].to_numpy(dtype=float) - cur_preds))
        )

        mon_cfg = self.pipe_cfg["monitoring"]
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
