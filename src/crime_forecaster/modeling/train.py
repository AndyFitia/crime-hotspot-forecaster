"""Training pipeline, scikit-learn Pipeline bundling, and MLflow logging (Stages 2-4)."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from crime_forecaster.core.config import get_city_config, get_settings, load_pipeline_config
from crime_forecaster.core.contracts import TimeStep
from crime_forecaster.core.logging import configure_logging
from crime_forecaster.features.builder import (
    ALL_FEATURE_COLUMNS,
    CATEGORICAL_FEATURE_COLUMNS,
    NUMERIC_FEATURE_COLUMNS,
    build_features,
)
from crime_forecaster.modeling.baselines import get_standard_baselines
from crime_forecaster.modeling.metrics import evaluate_predictions
from crime_forecaster.modeling.split import temporal_train_val_test_split

logger = logging.getLogger(__name__)

SUPPORTED_MODELS: tuple[str, ...] = (
    "poisson_regression",
    "random_forest",
    "hist_gradient_boosting_poisson",
    "xgboost_poisson",
    "poisson_log_ridge",
    "hist_gradient_boosting_regularized",
)

# Count-valued features, log-transformed to match the log link of `poisson_log_ridge`
COUNT_FEATURE_COLUMNS: tuple[str, ...] = tuple(
    c for c in NUMERIC_FEATURE_COLUMNS if c.startswith(("lag_", "rolling_"))
)


def build_model_pipeline(model_name: str, random_seed: int = 42) -> Pipeline:
    """Create a self-contained preprocessing + estimator Pipeline (saved as model.pkl).

    Keeping preprocessing inside the saved Pipeline prevents training/serving skew.
    """
    if model_name == "poisson_regression":
        preprocessor = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), list(NUMERIC_FEATURE_COLUMNS)),
                (
                    "cat",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                    list(CATEGORICAL_FEATURE_COLUMNS),
                ),
            ]
        )
        estimator: Any = PoissonRegressor(alpha=0.1, max_iter=500)
    elif model_name == "random_forest":
        preprocessor = ColumnTransformer(
            transformers=[
                ("num", "passthrough", list(NUMERIC_FEATURE_COLUMNS)),
                (
                    "cat",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                    list(CATEGORICAL_FEATURE_COLUMNS),
                ),
            ]
        )
        estimator = RandomForestRegressor(
            n_estimators=100, max_depth=12, random_state=random_seed, n_jobs=-1
        )
    elif model_name == "hist_gradient_boosting_poisson":
        preprocessor = ColumnTransformer(
            transformers=[
                ("num", "passthrough", list(NUMERIC_FEATURE_COLUMNS)),
                (
                    "cat",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                    list(CATEGORICAL_FEATURE_COLUMNS),
                ),
            ]
        )
        estimator = HistGradientBoostingRegressor(
            loss="poisson",
            learning_rate=0.06,
            max_depth=6,
            max_iter=200,
            random_state=random_seed,
        )
    elif model_name == "poisson_log_ridge":
        # Few-parameter GLM for short monthly series: log counts + strong L2 penalty
        other_numeric = [c for c in NUMERIC_FEATURE_COLUMNS if c not in COUNT_FEATURE_COLUMNS]
        log_scale = Pipeline(
            steps=[
                ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                ("scale", StandardScaler()),
            ]
        )
        preprocessor = ColumnTransformer(
            transformers=[
                ("log_num", log_scale, list(COUNT_FEATURE_COLUMNS)),
                ("num", StandardScaler(), other_numeric),
                (
                    "cat",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                    list(CATEGORICAL_FEATURE_COLUMNS),
                ),
            ]
        )
        estimator = PoissonRegressor(alpha=1.0, max_iter=1000)
    elif model_name == "hist_gradient_boosting_regularized":
        # Shallow, slow-learning trees for short monthly series
        preprocessor = ColumnTransformer(
            transformers=[
                ("num", "passthrough", list(NUMERIC_FEATURE_COLUMNS)),
                (
                    "cat",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                    list(CATEGORICAL_FEATURE_COLUMNS),
                ),
            ]
        )
        estimator = HistGradientBoostingRegressor(
            loss="poisson",
            learning_rate=0.05,
            max_depth=3,
            max_iter=100,
            min_samples_leaf=40,
            l2_regularization=5.0,
            random_state=random_seed,
        )
    elif model_name == "xgboost_poisson":
        try:
            from xgboost import XGBRegressor
        except ImportError as exc:
            raise ImportError(
                "xgboost_poisson requires the 'ml' extra: install with 'uv sync --extra ml'"
            ) from exc
        preprocessor = ColumnTransformer(
            transformers=[
                ("num", "passthrough", list(NUMERIC_FEATURE_COLUMNS)),
                (
                    "cat",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                    list(CATEGORICAL_FEATURE_COLUMNS),
                ),
            ]
        )
        estimator = XGBRegressor(
            objective="count:poisson",
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=random_seed,
            n_jobs=-1,
            tree_method="hist",
        )
    else:
        raise ValueError(f"Unsupported model_name='{model_name}'")

    return Pipeline(steps=[("preprocessor", preprocessor), ("model", estimator)])


SplitMode = Literal["fixed", "rolling"]


def resolve_temporal_cutoffs(
    featured: pd.DataFrame,
    pipe_cfg: dict[str, Any] | None = None,
    *,
    split_mode: SplitMode = "fixed",
) -> tuple[date, date]:
    """Return (train_end, val_end) using fixed config dates or a rolling percentage split."""
    unique_dates = sorted(featured["period_start"].unique())
    if split_mode == "rolling":
        n_dates = len(unique_dates)
        train_idx = max(0, min(n_dates - 3, int(n_dates * 0.75)))
        val_idx = max(train_idx + 1, min(n_dates - 2, int(n_dates * 0.90)))
        return unique_dates[train_idx], unique_dates[val_idx]

    cfg = pipe_cfg or load_pipeline_config()
    train_end = date.fromisoformat(cfg["temporal_split"]["train_end"])
    val_end = date.fromisoformat(cfg["temporal_split"]["val_end"])
    if unique_dates[-1] <= val_end or unique_dates[0] >= train_end:
        n_dates = len(unique_dates)
        train_end = unique_dates[int(n_dates * 0.65)]
        val_end = unique_dates[int(n_dates * 0.85)]
    return train_end, val_end


def beats_all_baselines(
    model_metrics: dict[str, float], baseline_metrics: dict[str, dict[str, float]]
) -> bool:
    """True when cell-level AND area-level MAE are below those of every naive baseline."""
    return all(
        model_metrics[metric] < scores[metric]
        for scores in baseline_metrics.values()
        for metric in ("mae", "area_period_mae")
    )


def default_candidates(time_step: TimeStep) -> list[str]:
    """Candidate models for a granularity (monthly series get simpler regularized models)."""
    modeling_cfg = load_pipeline_config()["modeling"]
    key = "monthly_candidates" if time_step == TimeStep.MONTH else "candidates"
    return list(modeling_cfg[key])


def compute_data_hash(path: Path) -> str:
    """MD5 of a data file: identical to the `md5` DVC records for it in dvc.lock."""
    digest = hashlib.md5()  # content fingerprint (DVC-compatible), not security
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _log_to_mlflow_if_available(
    city: str,
    run_name: str,
    params: dict[str, Any],
    metrics: dict[str, float],
    model_path: Path | None = None,
    tags: dict[str, str] | None = None,
) -> None:
    """Log run metadata to MLflow when installed & reachable; never crashes offline CI.

    The tracking server comes from the MLFLOW_TRACKING_URI / _USERNAME / _PASSWORD
    environment variables (loaded from `.env` by the CLI); without them MLflow
    writes to a local `mlruns/` folder.
    """
    try:
        import mlflow
    except ImportError:
        logger.debug("MLflow not installed in current env; skipping remote tracking.")
        return

    try:
        mlflow.set_experiment(f"crime-forecaster-{city}")
        with mlflow.start_run(run_name=run_name):
            mlflow.set_tags({"city": city, "run_name": run_name, **(tags or {})})
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
            if model_path and model_path.exists():
                mlflow.log_artifact(str(model_path))
    except Exception as exc:  # pragma: no cover
        logger.warning("MLflow tracking unavailable (%s); continuing with local artifact.", exc)


def train_city_model(
    city: str,
    canonical_df: pd.DataFrame,
    model_name: str = "hist_gradient_boosting_poisson",
    output_dir: Path | None = None,
    data_hash: str | None = None,
    weather_path: str | Path | None = None,
    split_mode: SplitMode = "fixed",
) -> dict[str, Any]:
    """End-to-end training & evaluation for a single city; exports model.pkl + metadata.json.

    `data_hash` (the DVC md5 of the input Parquet) is tagged on every MLflow run as
    `dvc_data_hash` so each model links back to the exact data snapshot.
    """
    settings = get_settings()
    run_tags = {"dvc_data_hash": data_hash} if data_hash else {}
    city_cfg = get_city_config(city)
    pipe_cfg = load_pipeline_config()

    featured = build_features(
        canonical_df,
        country_code=city_cfg.country_code,
        weather_path=weather_path,
    )

    train_end, val_end = resolve_temporal_cutoffs(featured, pipe_cfg, split_mode=split_mode)
    splits = temporal_train_val_test_split(featured, train_end=train_end, val_end=val_end)

    # 1. Evaluate all baselines on validation AND test (test = the 7.89 benchmark period)
    baseline_metrics: dict[str, dict[str, float]] = {}
    baseline_test_metrics: dict[str, dict[str, float]] = {}
    for b_name, baseline in get_standard_baselines().items():
        baseline.fit(splits.train[list(ALL_FEATURE_COLUMNS)], splits.train["incident_count"])
        b_val = evaluate_predictions(
            splits.val, baseline.predict(splits.val[list(ALL_FEATURE_COLUMNS)])
        )
        b_test = evaluate_predictions(
            splits.test, baseline.predict(splits.test[list(ALL_FEATURE_COLUMNS)])
        )
        baseline_metrics[b_name] = b_val
        baseline_test_metrics[b_name] = b_test
        _log_to_mlflow_if_available(
            city=city,
            run_name=b_name,
            params={
                "model_name": b_name,
                "is_baseline": True,
                "split_mode": split_mode,
                "train_end": train_end.isoformat(),
                "val_end": val_end.isoformat(),
            },
            metrics={
                **{f"val_{k}": v for k, v in b_val.items()},
                **{f"test_{k}": v for k, v in b_test.items()},
            },
            tags=run_tags,
        )

    # 2. Train candidate model
    pipeline = build_model_pipeline(
        model_name=model_name, random_seed=int(pipe_cfg["pipeline"]["random_seed"])
    )
    pipeline.fit(splits.train[list(ALL_FEATURE_COLUMNS)], splits.train["incident_count"])

    val_preds = np.clip(pipeline.predict(splits.val[list(ALL_FEATURE_COLUMNS)]), 0.0, None)
    test_preds = np.clip(pipeline.predict(splits.test[list(ALL_FEATURE_COLUMNS)]), 0.0, None)
    val_metrics = evaluate_predictions(splits.val, val_preds)
    test_metrics = evaluate_predictions(splits.test, test_preds)

    beats_val = beats_all_baselines(val_metrics, baseline_metrics)
    beats_test = beats_all_baselines(test_metrics, baseline_test_metrics)

    # 3. Export self-contained artifact (Stage 4: model.pkl)
    artifact_dir = output_dir or (settings.artifacts_dir / "models" / city)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    model_path = artifact_dir / "model.pkl"
    joblib.dump(pipeline, model_path)

    metadata: dict[str, Any] = {
        "city": city,
        "model_name": model_name,
        "trained_at": datetime.now(UTC).isoformat(),
        "split_mode": split_mode,
        "train_end": train_end.isoformat(),
        "val_end": val_end.isoformat(),
        "feature_columns": list(ALL_FEATURE_COLUMNS),
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "baseline_val_metrics": baseline_metrics,
        "baseline_test_metrics": baseline_test_metrics,
        "beats_all_baselines": {"val": beats_val, "test": beats_test},
        "dvc_data_hash": data_hash,
    }
    (artifact_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    _log_to_mlflow_if_available(
        city=city,
        run_name=model_name,
        params={
            "model_name": model_name,
            "is_baseline": False,
            "split_mode": split_mode,
            "train_end": train_end.isoformat(),
            "val_end": val_end.isoformat(),
        },
        metrics={
            **{f"val_{k}": v for k, v in val_metrics.items()},
            **{f"test_{k}": v for k, v in test_metrics.items()},
        },
        model_path=model_path,
        tags={
            **run_tags,
            "beats_all_baselines_val": str(beats_val).lower(),
            "beats_all_baselines_test": str(beats_test).lower(),
        },
    )
    logger.info(
        "[%s] Trained %s | val_mae=%.3f | test_mae=%.3f | saved=%s",
        city,
        model_name,
        val_metrics["mae"],
        test_metrics["mae"],
        model_path,
    )
    return metadata


def train_city_model_suite(
    city: str,
    canonical_df: pd.DataFrame,
    candidates: list[str] | None = None,
    output_dir: Path | None = None,
    data_hash: str | None = None,
    weather_path: str | Path | None = None,
    split_mode: SplitMode = "fixed",
) -> dict[str, Any]:
    """Train and log every candidate, retain/export the best validation model."""
    candidate_names = candidates or default_candidates(get_city_config(city).time_step)
    settings = get_settings()
    artifact_dir = output_dir or (settings.artifacts_dir / "models" / city)
    results: dict[str, dict[str, Any]] = {}

    for candidate in candidate_names:
        try:
            results[candidate] = train_city_model(
                city=city,
                canonical_df=canonical_df,
                model_name=candidate,
                output_dir=artifact_dir,
                data_hash=data_hash,
                weather_path=weather_path,
                split_mode=split_mode,
            )
        except ImportError:
            logger.warning(
                "Skipping %s because its optional ML dependency is unavailable", candidate
            )

    if not results:
        raise RuntimeError("No model candidates could be trained")

    winner = min(results, key=lambda name: results[name]["val_metrics"]["area_period_mae"])
    logger.info(
        "[%s] Winner on validation area_period_mae: %s (%.3f)",
        city,
        winner,
        results[winner]["val_metrics"]["area_period_mae"],
    )
    return train_city_model(
        city=city,
        canonical_df=canonical_df,
        model_name=winner,
        output_dir=artifact_dir,
        data_hash=data_hash,
        weather_path=weather_path,
        split_mode=split_mode,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train city crime hotspot forecaster.")
    parser.add_argument("--city", required=True, help="City key (e.g., chicago)")
    parser.add_argument(
        "--model",
        default="all",
        choices=["all", *SUPPORTED_MODELS],
    )
    parser.add_argument(
        "--split-mode",
        default="fixed",
        choices=["fixed", "rolling"],
        help="Temporal split strategy: fixed config cutoffs or rolling percentages",
    )
    parser.add_argument("--data", default=None, help="Optional input canonical Parquet path")
    args = parser.parse_args()

    load_dotenv(override=False)
    settings = get_settings()
    configure_logging(settings.log_level)
    data_path = (
        Path(args.data) if args.data else (settings.data_dir / "processed" / f"{args.city}.parquet")
    )
    weather_candidate = settings.data_dir / "processed" / f"{args.city}_weather.parquet"
    weather_path: str | Path | None = weather_candidate if weather_candidate.exists() else None

    df = pd.read_parquet(data_path)
    data_hash = compute_data_hash(data_path)
    if args.model == "all":
        train_city_model_suite(
            city=args.city,
            canonical_df=df,
            data_hash=data_hash,
            weather_path=weather_path,
            split_mode=args.split_mode,
        )
    else:
        train_city_model(
            city=args.city,
            canonical_df=df,
            model_name=args.model,
            data_hash=data_hash,
            weather_path=weather_path,
            split_mode=args.split_mode,
        )


if __name__ == "__main__":
    main()
