"""Offline benchmark for per-row XAI trust audits."""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv

from crime_forecaster.core.config import get_city_config, get_settings, load_pipeline_config
from crime_forecaster.features.builder import (
    ALL_FEATURE_COLUMNS,
    NUMERIC_FEATURE_COLUMNS,
    build_features,
)
from crime_forecaster.modeling.split import temporal_train_val_test_split
from crime_forecaster.xai.audit import audit_explanation
from crime_forecaster.xai.explainer import (
    build_lime_explainer,
    explain_numeric_features,
    explain_with_lime,
    explain_with_treeshap,
)

logger = logging.getLogger(__name__)


def benchmark_xai_audit(
    model: Any,
    test_rows: pd.DataFrame,
    feature_means: np.ndarray,
    feature_stds: np.ndarray,
    n_samples: int = 30,
    audit_config: dict[str, Any] | None = None,
    seed: int = 42,
    explainer: str = "occlusion",
    train_rows: pd.DataFrame | None = None,
) -> dict[str, float | int | str]:
    """Audit a deterministic sample of test rows and summarize scores and latency."""
    if n_samples < 1:
        raise ValueError("n_samples must be at least 1")
    if test_rows.empty:
        raise ValueError("test_rows must not be empty")
    if explainer not in {"occlusion", "treeshap", "lime"}:
        raise ValueError(f"Unsupported explainer '{explainer}'")

    cfg = audit_config or {}
    sample = test_rows.sample(n=min(n_samples, len(test_rows)), random_state=seed)
    means = np.asarray(feature_means, dtype=float)
    stds = np.asarray(feature_stds, dtype=float)
    background_means = dict(zip(NUMERIC_FEATURE_COLUMNS, means, strict=True))

    cached_treeshap: Any | None = None
    if explainer == "treeshap" and hasattr(model, "named_steps") and "model" in model.named_steps:
        import shap

        try:
            cached_treeshap = shap.TreeExplainer(model.named_steps["model"])
        except (TypeError, ValueError):
            cached_treeshap = None

    cached_lime: Any | None = None
    if explainer == "lime":
        source_df = train_rows if train_rows is not None and not train_rows.empty else test_rows
        cached_lime = build_lime_explainer(
            source_df,
            NUMERIC_FEATURE_COLUMNS,
            classification=hasattr(model, "predict_proba"),
            random_state=seed,
        )

    score_rows: list[dict[str, float]] = []
    latencies_ms: list[float] = []

    for _, source_row in sample.iterrows():
        row = source_row.to_frame().T
        x = row[list(NUMERIC_FEATURE_COLUMNS)].iloc[0].to_numpy(dtype=float)

        def predict_fn(values: np.ndarray, row_frame: pd.DataFrame = row) -> float:
            probe = row_frame[list(ALL_FEATURE_COLUMNS)].copy()
            for index, column in enumerate(NUMERIC_FEATURE_COLUMNS):
                probe[column] = float(values[index])
            return float(np.clip(model.predict(probe)[0], 0.0, None))

        def explain_fn(values: np.ndarray, row_frame: pd.DataFrame = row) -> np.ndarray:
            probe = row_frame[list(ALL_FEATURE_COLUMNS)].copy()
            for index, column in enumerate(NUMERIC_FEATURE_COLUMNS):
                probe[column] = float(values[index])
            if explainer == "treeshap":
                contributions = explain_with_treeshap(
                    model=model,
                    row_df=probe,
                    numeric_features=NUMERIC_FEATURE_COLUMNS,
                    explainer=cached_treeshap,
                    background_means=background_means,
                )
            elif explainer == "lime":
                contributions = explain_with_lime(
                    model=model,
                    row_df=probe,
                    numeric_features=NUMERIC_FEATURE_COLUMNS,
                    explainer=cached_lime,
                    num_samples=200,
                )
            else:
                contributions = explain_numeric_features(
                    model=model,
                    row_df=probe,
                    background_means=background_means,
                    numeric_features=NUMERIC_FEATURE_COLUMNS,
                )
            contribution_map = {item.feature: item.shap_value for item in contributions}
            return np.asarray(
                [contribution_map.get(column, 0.0) for column in NUMERIC_FEATURE_COLUMNS],
                dtype=float,
            )

        started = time.perf_counter()
        score = audit_explanation(
            predict_fn=predict_fn,
            explain_fn=explain_fn,
            x=x,
            feature_means=means,
            feature_stds=stds,
            explainer_name=explainer,
            sigma=float(cfg.get("perturbation_sigma", 0.1)),
            n_perturbations=int(cfg.get("n_perturbations", 30)),
            alpha=float(cfg.get("alpha_robustness", 0.5)),
            beta=float(cfg.get("beta_fidelity", 0.5)),
            min_certified_score=float(cfg.get("min_certified_trust_score", 0.75)),
            seed=seed,
        )
        latencies_ms.append((time.perf_counter() - started) * 1000.0)
        score_rows.append(
            {
                "robustness": score.robustness,
                "fidelity": score.fidelity,
                "trust_score": score.trust_score,
                "certified": float(score.certified),
            }
        )

    scores = pd.DataFrame(score_rows)
    result: dict[str, float | int | str] = {"explainer": explainer, "n_samples": len(scores)}
    for metric in ("robustness", "fidelity", "trust_score"):
        result[f"{metric}_mean"] = float(scores[metric].mean())
        result[f"{metric}_std"] = float(scores[metric].std(ddof=0))
    result["certified_pct"] = float(scores["certified"].mean() * 100.0)
    result["mean_latency_ms"] = float(np.mean(latencies_ms))
    return result


def _log_trust_table_to_mlflow(
    city: str,
    model_name: str,
    table_path: Path,
    rows: list[dict[str, float | int | str]],
) -> None:
    """Log the XAI trust comparison table to MLflow when available."""
    try:
        import mlflow
    except ImportError:
        logger.debug("MLflow not installed; skipping XAI trust table artifact logging.")
        return

    try:
        mlflow.set_experiment(f"crime-forecaster-{city}")
        with mlflow.start_run(run_name=f"xai-trust-table-{city}-{model_name}"):
            mlflow.set_tags({"city": city, "model_name": model_name, "artifact_type": "xai_table"})
            for row in rows:
                name = str(row["explainer"])
                mlflow.log_metrics(
                    {
                        f"{name}_robustness_mean": float(row["robustness_mean"]),
                        f"{name}_fidelity_mean": float(row["fidelity_mean"]),
                        f"{name}_trust_score_mean": float(row["trust_score_mean"]),
                        f"{name}_certified_pct": float(row["certified_pct"]),
                    }
                )
            mlflow.log_artifact(str(table_path), artifact_path="xai")
    except Exception as exc:  # pragma: no cover
        logger.warning("MLflow tracking unavailable (%s); continuing with local table.", exc)


def main() -> None:
    """Run the offline test-set XAI benchmark and save a compact JSON artifact."""
    parser = argparse.ArgumentParser(
        description="Benchmark XAI trust audits on test rows (offline CLI)."
    )
    parser.add_argument("--city", required=True, help="Configured city name")
    parser.add_argument(
        "--n-samples", type=int, default=None, help="Rows to audit (defaults to pipeline YAML)"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="JSON output path (defaults to artifacts/reports/<city>_xai_benchmark.json)",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="Optional trained model path (defaults to artifacts/models/<city>/model.pkl)",
    )
    parser.add_argument(
        "--model-name",
        default=None,
        help="Optional model label for the benchmark JSON (e.g. random_forest)",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Export multi-explainer trust comparison table and log it to MLflow",
    )
    args = parser.parse_args()

    load_dotenv(override=False)
    settings = get_settings()
    pipeline_config = load_pipeline_config(settings.configs_dir)
    xai_config = pipeline_config["xai_audit"]
    n_samples = (
        args.n_samples
        if args.n_samples is not None
        else int(xai_config.get("benchmark_n_samples", 30))
    )
    if n_samples < 1:
        parser.error("--n-samples must be at least 1")

    city_config = get_city_config(args.city, settings.configs_dir)
    data_path = settings.data_dir / "processed" / f"{args.city}.parquet"
    model_path = args.model_path or (settings.artifacts_dir / "models" / args.city / "model.pkl")
    if not data_path.is_file():
        parser.error(f"Processed data not found: {data_path}")
    if not model_path.is_file():
        parser.error(f"Trained model not found: {model_path}; train the city model first")

    weather_candidate = settings.data_dir / "processed" / f"{args.city}_weather.parquet"
    weather_path = weather_candidate if weather_candidate.is_file() else None
    featured = build_features(
        pd.read_parquet(data_path),
        country_code=city_config.country_code,
        weather_path=weather_path,
    )
    split_config = pipeline_config["temporal_split"]
    splits = temporal_train_val_test_split(
        featured,
        train_end=pd.Timestamp(split_config["train_end"]).date(),
        val_end=pd.Timestamp(split_config["val_end"]).date(),
    )
    if splits.train.empty or splits.test.empty:
        parser.error("Configured temporal split must contain training and test rows")

    model = joblib.load(model_path)
    model_name = args.model_name
    if model_name is None:
        metadata_path = model_path.with_name("metadata.json")
        if metadata_path.is_file():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            model_name = str(metadata.get("model_name", model_path.parent.name))
        else:
            model_name = model_path.parent.name

    means = splits.train[list(NUMERIC_FEATURE_COLUMNS)].mean().to_numpy(dtype=float)
    stds = splits.train[list(NUMERIC_FEATURE_COLUMNS)].std(ddof=0).to_numpy(dtype=float)
    seed = int(pipeline_config["pipeline"]["random_seed"])

    if args.compare:
        explainers = ["occlusion"]
        if importlib.util.find_spec("shap") is not None:
            explainers.append("treeshap")
        if importlib.util.find_spec("lime") is not None:
            explainers.append("lime")
        rows = [
            benchmark_xai_audit(
                model=model,
                test_rows=splits.test,
                feature_means=means,
                feature_stds=stds,
                n_samples=n_samples,
                audit_config=xai_config,
                seed=seed,
                explainer=name,
                train_rows=splits.train,
            )
            for name in explainers
        ]
        payload: dict[str, Any] = {
            "city": args.city,
            "model_name": model_name,
            "seed": seed,
            "n_samples": n_samples,
            "n_perturbations": int(xai_config.get("n_perturbations", 30)),
            "perturbation_sigma": float(xai_config.get("perturbation_sigma", 0.1)),
            "explainers": rows,
        }
        output_path = args.output or (
            settings.artifacts_dir / "reports" / f"xai_trust_table_{args.city}.json"
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        _log_trust_table_to_mlflow(args.city, model_name, output_path, rows)
        print(json.dumps(payload, indent=2))
        return

    result = benchmark_xai_audit(
        model=model,
        test_rows=splits.test,
        feature_means=means,
        feature_stds=stds,
        n_samples=n_samples,
        audit_config=xai_config,
        seed=seed,
    )
    payload = {"city": args.city, "model_name": model_name, **result}
    output_path = args.output or (
        settings.artifacts_dir / "reports" / f"{args.city}_xai_benchmark_{model_name}.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
