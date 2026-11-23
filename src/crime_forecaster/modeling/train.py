"""Training pipeline, scikit-learn Pipeline bundling, and MLflow logging (Stages 2-4)."""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from crime_forecaster.core.config import get_city_config, get_settings, load_pipeline_config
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
    else:
        raise ValueError(f"Unsupported model_name='{model_name}'")

    return Pipeline(steps=[("preprocessor", preprocessor), ("model", estimator)])


def _log_to_mlflow_if_available(
    city: str,
    run_name: str,
    params: dict[str, Any],
    metrics: dict[str, float],
    model_path: Path | None = None,
) -> None:
    """Log run metadata to MLflow when installed & reachable; never crashes offline CI."""
    try:
        import mlflow
    except ImportError:
        logger.debug("MLflow not installed in current env; skipping remote tracking.")
        return

    try:
        mlflow.set_experiment(f"crime-forecaster-{city}")
        with mlflow.start_run(run_name=run_name):
            mlflow.set_tags({"city": city, "run_name": run_name})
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
) -> dict[str, Any]:
    """End-to-end training & evaluation for a single city; exports model.pkl + metadata.json."""
    settings = get_settings()
    city_cfg = get_city_config(city)
    pipe_cfg = load_pipeline_config()

    featured = build_features(canonical_df, country_code=city_cfg.country_code)

    # Choose temporal cutoffs (adapt automatically if dataset spans a shorter fixture range)
    min_date = min(featured["period_start"])
    max_date = max(featured["period_start"])
    train_end = date.fromisoformat(pipe_cfg["temporal_split"]["train_end"])
    val_end = date.fromisoformat(pipe_cfg["temporal_split"]["val_end"])
    if max_date <= val_end or min_date >= train_end:
        unique_dates = sorted(featured["period_start"].unique())
        n_dates = len(unique_dates)
        train_end = unique_dates[int(n_dates * 0.65)]
        val_end = unique_dates[int(n_dates * 0.85)]

    splits = temporal_train_val_test_split(featured, train_end=train_end, val_end=val_end)

    # 1. Evaluate all baselines on validation set first
    baseline_metrics: dict[str, dict[str, float]] = {}
    for b_name, baseline in get_standard_baselines().items():
        baseline.fit(splits.train[list(ALL_FEATURE_COLUMNS)], splits.train["incident_count"])
        b_preds = baseline.predict(splits.val[list(ALL_FEATURE_COLUMNS)])
        b_scores = evaluate_predictions(splits.val, b_preds)
        baseline_metrics[b_name] = b_scores
        _log_to_mlflow_if_available(
            city=city,
            run_name=b_name,
            params={"model_name": b_name, "is_baseline": True, "train_end": str(train_end)},
            metrics={f"val_{k}": v for k, v in b_scores.items()},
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

    # 3. Export self-contained artifact (Stage 4: model.pkl)
    artifact_dir = output_dir or (settings.artifacts_dir / "models" / city)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    model_path = artifact_dir / "model.pkl"
    joblib.dump(pipeline, model_path)

    metadata: dict[str, Any] = {
        "city": city,
        "model_name": model_name,
        "trained_at": datetime.now(UTC).isoformat(),
        "train_end": train_end.isoformat(),
        "val_end": val_end.isoformat(),
        "feature_columns": list(ALL_FEATURE_COLUMNS),
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "baseline_val_metrics": baseline_metrics,
    }
    (artifact_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    _log_to_mlflow_if_available(
        city=city,
        run_name=model_name,
        params={
            "model_name": model_name,
            "is_baseline": False,
            "train_end": train_end.isoformat(),
            "val_end": val_end.isoformat(),
        },
        metrics={
            **{f"val_{k}": v for k, v in val_metrics.items()},
            **{f"test_{k}": v for k, v in test_metrics.items()},
        },
        model_path=model_path,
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Train city crime hotspot forecaster.")
    parser.add_argument("--city", required=True, help="City key (e.g., chicago)")
    parser.add_argument(
        "--model",
        default="hist_gradient_boosting_poisson",
        choices=["poisson_regression", "random_forest", "hist_gradient_boosting_poisson"],
    )
    parser.add_argument("--data", default=None, help="Optional input canonical Parquet path")
    args = parser.parse_args()

    settings = get_settings()
    data_path = (
        Path(args.data) if args.data else (settings.data_dir / "processed" / f"{args.city}.parquet")
    )
    df = pd.read_parquet(data_path)
    train_city_model(city=args.city, canonical_df=df, model_name=args.model)


if __name__ == "__main__":
    main()
