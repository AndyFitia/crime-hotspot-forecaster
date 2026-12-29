"""Portability experiment runners (benchmark summary, direct transfer, learning curve).

- Benchmark summary: one table comparing every trained city with its own baselines.
- Direct Transfer: evaluate a Chicago-trained model on San Francisco without
  retraining versus a locally trained SF model.
- Learning Curve: retrain on 4, 8, 12, 26, and 52 weeks of local history to
  measure how much local data is needed to beat the baseline.

CLI: `crime-portability {transfer,learning-curve,summary,all}`
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.pipeline import Pipeline

from crime_forecaster.core.config import (
    get_city_config,
    get_settings,
    load_city_configs,
    load_pipeline_config,
)
from crime_forecaster.core.logging import configure_logging
from crime_forecaster.features.builder import ALL_FEATURE_COLUMNS, build_features
from crime_forecaster.modeling.baselines import get_standard_baselines
from crime_forecaster.modeling.metrics import evaluate_predictions
from crime_forecaster.modeling.split import temporal_train_val_test_split
from crime_forecaster.modeling.train import (
    _log_to_mlflow_if_available,
    build_model_pipeline,
    compute_data_hash,
    resolve_temporal_cutoffs,
)

logger = logging.getLogger(__name__)

# Periods needed before the first labelled row so that `lag_4` exists
WARMUP_PERIODS = 4


@dataclass(frozen=True)
class LearningCurvePoint:
    """Scores for one history length, averaged over all evaluation origins."""

    train_weeks: int
    val_mae: float
    val_area_period_mae: float
    val_poisson_deviance: float
    val_top10_hit_rate: float
    baseline_mae: float
    baseline_area_period_mae: float
    beats_baseline: bool
    origins_won: int
    n_origins: int


def _predict(model: Pipeline, df: pd.DataFrame) -> np.ndarray:
    preds: np.ndarray = np.clip(model.predict(df[list(ALL_FEATURE_COLUMNS)]), 0.0, None)
    return preds


def _baseline_scores(eval_df: pd.DataFrame) -> dict[str, dict[str, float]]:
    scores = {}
    for name, baseline in get_standard_baselines().items():
        baseline.fit(eval_df[list(ALL_FEATURE_COLUMNS)])
        preds = baseline.predict(eval_df[list(ALL_FEATURE_COLUMNS)])
        scores[name] = evaluate_predictions(eval_df, preds)
    return scores


def run_learning_curve(
    canonical_df: pd.DataFrame,
    country_code: str,
    window_weeks: Sequence[int] = (4, 8, 12, 26, 52),
    model_name: str = "hist_gradient_boosting_poisson",
    eval_weeks: int = 8,
    n_origins: int = 1,
    weather_path: str | Path | None = None,
) -> list[LearningCurvePoint]:
    """Train on progressively longer local history windows and evaluate on held-out weeks.

    A window of N means N labelled weeks plus a 4-week warm-up for the short lags. The
    canonical data is truncated BEFORE features are built, so `lag_52` and long rolling
    means cannot reveal history that a newly onboarded city would not have.

    Each of the `n_origins` consecutive evaluation blocks (`eval_weeks` long, ending at the
    last available week) is scored with a model trained only on the weeks preceding it.
    Baselines keep the full history, so they are never handicapped.
    """
    dates = pd.to_datetime(canonical_df["period_start"])
    periods = sorted(dates.unique())
    if len(periods) < min(window_weeks) + WARMUP_PERIODS + eval_weeks * n_origins:
        raise ValueError("Not enough historical periods to compute learning curve.")

    seed = int(load_pipeline_config()["pipeline"]["random_seed"])
    full = build_features(canonical_df, country_code=country_code, weather_path=weather_path)
    full_dates = pd.to_datetime(full["period_start"])

    eval_starts = [len(periods) - eval_weeks * (i + 1) for i in range(n_origins)]
    baselines: dict[int, dict[str, dict[str, float]]] = {}
    for start in eval_starts:
        block = full[full_dates.isin(periods[start : start + eval_weeks])]
        baselines[start] = _baseline_scores(block)

    results: list[LearningCurvePoint] = []
    for n_weeks in window_weeks:
        if min(eval_starts) < n_weeks + WARMUP_PERIODS:
            logger.warning("Skipping %d-week window: not enough history.", n_weeks)
            continue

        fold_scores: list[dict[str, float]] = []
        for start in eval_starts:
            visible = periods[start - n_weeks - WARMUP_PERIODS : start + eval_weeks]
            featured = build_features(
                canonical_df[dates.isin(visible)],
                country_code=country_code,
                weather_path=weather_path,
            )
            is_eval = pd.to_datetime(featured["period_start"]) >= periods[start]
            train_df, eval_df = featured[~is_eval], featured[is_eval]
            pipe = build_model_pipeline(model_name=model_name, random_seed=seed)
            pipe.fit(train_df[list(ALL_FEATURE_COLUMNS)], train_df["incident_count"])
            fold_scores.append(evaluate_predictions(eval_df, _predict(pipe, eval_df)))

        def mean_score(metric: str, folds: list[dict[str, float]] = fold_scores) -> float:
            return float(np.mean([fold[metric] for fold in folds]))

        def best_baseline(metric: str) -> float:
            """Strongest single baseline, on the mean over origins."""
            names = get_standard_baselines()
            return min(
                float(np.mean([baselines[s][name][metric] for s in eval_starts])) for name in names
            )

        base_mae, base_area = best_baseline("mae"), best_baseline("area_period_mae")
        mae, area_mae = mean_score("mae"), mean_score("area_period_mae")
        results.append(
            LearningCurvePoint(
                train_weeks=n_weeks,
                val_mae=mae,
                val_area_period_mae=area_mae,
                val_poisson_deviance=mean_score("poisson_deviance"),
                val_top10_hit_rate=mean_score("top10_hit_rate"),
                baseline_mae=base_mae,
                baseline_area_period_mae=base_area,
                beats_baseline=mae < base_mae and area_mae < base_area,
                origins_won=sum(
                    fold["mae"] < min(b["mae"] for b in baselines[start].values())
                    for start, fold in zip(eval_starts, fold_scores, strict=True)
                ),
                n_origins=n_origins,
            )
        )
    return results


def minimum_weeks_to_beat_baseline(points: Sequence[LearningCurvePoint]) -> int | None:
    """Shortest window from which this and every longer tested window beat the baseline."""
    minimum: int | None = None
    for point in sorted(points, key=lambda p: p.train_weeks, reverse=True):
        if not point.beats_baseline:
            break
        minimum = point.train_weeks
    return minimum


def _bootstrap_gap_ci(
    eval_df: pd.DataFrame,
    transfer_preds: np.ndarray,
    local_preds: np.ndarray,
    seed: int,
    n_resamples: int = 5000,
) -> tuple[float, float]:
    """95% CI of (transfer MAE - local MAE), resampling whole weeks (rows are correlated)."""
    actual = eval_df["incident_count"].to_numpy(dtype=float)
    gap = np.abs(actual - transfer_preds) - np.abs(actual - local_preds)
    weekly = pd.Series(gap).groupby(eval_df["period_start"].to_numpy()).mean().to_numpy()
    rng = np.random.default_rng(seed)
    means = rng.choice(weekly, size=(n_resamples, len(weekly)), replace=True).mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def evaluate_direct_transfer(
    source_model: Pipeline, local_model: Pipeline, test_df: pd.DataFrame, seed: int = 42
) -> dict[str, Any]:
    """Score a foreign and a local model on the same held-out rows (no retraining)."""
    transfer_preds = _predict(source_model, test_df)
    local_preds = _predict(local_model, test_df)
    transfer = evaluate_predictions(test_df, transfer_preds)
    local = evaluate_predictions(test_df, local_preds)
    low, high = _bootstrap_gap_ci(test_df, transfer_preds, local_preds, seed)
    actual = test_df["incident_count"].astype(float)
    families = test_df["crime_family"].to_numpy()

    def bias_by_family(preds: np.ndarray) -> dict[str, float]:
        totals = pd.DataFrame({"pred": preds, "actual": actual.to_numpy()}).groupby(families).sum()
        return {
            str(k): float(v) for k, v in (100 * (totals["pred"] / totals["actual"] - 1)).items()
        }

    return {
        "n_periods": int(test_df["period_start"].nunique()),
        "transfer": transfer,
        "local": local,
        "baselines": _baseline_scores(test_df),
        "mae_gap": transfer["mae"] - local["mae"],
        "mae_gap_ci95": [low, high],
        "mae_gap_pct": 100 * (transfer["mae"] / local["mae"] - 1),
        "transfer_bias_pct_by_family": bias_by_family(transfer_preds),
        "local_bias_pct_by_family": bias_by_family(local_preds),
    }


def _load_city(city: str) -> tuple[pd.DataFrame, str, Path | None]:
    processed = get_settings().data_dir / "processed"
    data_path = processed / f"{city}.parquet"
    weather = processed / f"{city}_weather.parquet"
    df = pd.read_parquet(data_path)
    return df, compute_data_hash(data_path), weather if weather.exists() else None


def _load_model(city: str) -> tuple[Pipeline, dict[str, Any]]:
    model_dir = get_settings().artifacts_dir / "models" / city
    metadata = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
    return joblib.load(model_dir / "model.pkl"), metadata


def _reports_dir() -> Path:
    path = get_settings().artifacts_dir / "reports"
    path.mkdir(parents=True, exist_ok=True)
    return path


def run_direct_transfer(
    source: str = "chicago", target: str = "san_francisco", log_mlflow: bool = True
) -> dict[str, Any]:
    """Experiment 2: saved source and target models compared on the target's test split."""
    canonical, data_hash, weather = _load_city(target)
    source_model, source_meta = _load_model(source)
    local_model, local_meta = _load_model(target)
    if local_meta["dvc_data_hash"] != data_hash:
        raise ValueError(f"The {target} model was trained on other data; run crime-train first.")

    featured = build_features(
        canonical, country_code=get_city_config(target).country_code, weather_path=weather
    )
    train_end, val_end = resolve_temporal_cutoffs(featured)
    splits = temporal_train_val_test_split(featured, train_end=train_end, val_end=val_end)
    seed = int(load_pipeline_config()["pipeline"]["random_seed"])
    evaluation = evaluate_direct_transfer(source_model, local_model, splits.test, seed)
    result: dict[str, Any] = {
        "source": source,
        "target": target,
        "test_start": min(splits.test["period_start"]).isoformat(),
        "test_end": max(splits.test["period_start"]).isoformat(),
        "dvc_data_hash": data_hash,
        "source_dvc_data_hash": source_meta["dvc_data_hash"],
        **evaluation,
    }
    (_reports_dir() / "portability_transfer.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )

    if log_mlflow:
        runs = (
            (f"transfer_{source}_to_{target}", source, source_model, source_meta, "transfer"),
            (f"local_{target}", target, local_model, local_meta, "local"),
        )
        for run_name, trained_on, model, meta, key in runs:
            val_scores = evaluate_predictions(splits.val, _predict(model, splits.val))
            _log_to_mlflow_if_available(
                city=target,
                run_name=run_name,
                params={
                    "model_name": meta["model_name"],
                    "trained_on": trained_on,
                    "evaluated_on": target,
                    "train_end": train_end.isoformat(),
                    "val_end": val_end.isoformat(),
                },
                metrics={
                    **{f"val_{k}": v for k, v in val_scores.items()},
                    **{f"test_{k}": v for k, v in evaluation[key].items()},
                },
                tags={
                    "experiment": "direct_transfer",
                    "dvc_data_hash": data_hash,
                    "model_dvc_data_hash": meta["dvc_data_hash"],
                },
            )
    logger.info(
        "Transfer %s -> %s: test MAE %.3f vs local %.3f (gap CI95 [%.3f, %.3f])",
        source,
        target,
        evaluation["transfer"]["mae"],
        evaluation["local"]["mae"],
        *evaluation["mae_gap_ci95"],
    )
    return result


def run_city_learning_curve(
    city: str = "san_francisco", n_origins: int = 6, log_mlflow: bool = True
) -> list[LearningCurvePoint]:
    """Experiment 3: learning curve on a city's real data, using its winning model type."""
    canonical, data_hash, weather = _load_city(city)
    model_name = _load_model(city)[1]["model_name"]
    points = run_learning_curve(
        canonical,
        country_code=get_city_config(city).country_code,
        model_name=model_name,
        n_origins=n_origins,
        weather_path=weather,
    )
    minimum = minimum_weeks_to_beat_baseline(points)
    payload = {
        "city": city,
        "model_name": model_name,
        "dvc_data_hash": data_hash,
        "eval_weeks_per_origin": 8,
        "minimum_weeks_to_beat_baseline": minimum,
        "points": [asdict(p) for p in points],
    }
    (_reports_dir() / "portability_learning_curve.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    if log_mlflow:
        for point in points:
            _log_to_mlflow_if_available(
                city=city,
                run_name=f"learning_curve_{point.train_weeks}w",
                params={
                    "model_name": model_name,
                    "train_weeks": point.train_weeks,
                    "n_origins": n_origins,
                },
                metrics={
                    k: float(v)
                    for k, v in asdict(point).items()
                    if k.startswith(("val_", "baseline_", "origins_"))
                },
                tags={
                    "experiment": "learning_curve",
                    "dvc_data_hash": data_hash,
                    "beats_baseline": str(point.beats_baseline).lower(),
                    "minimum_weeks_to_beat_baseline": str(minimum),
                },
            )
    logger.info("[%s] Minimum local history to beat the baseline: %s weeks", city, minimum)
    return points


def build_summary_table(models_dir: Path, cities: Sequence[str]) -> pd.DataFrame:
    """Experiment 1: one row per city, read from each committed metadata.json."""
    rows: list[dict[str, Any]] = []
    for city in cities:
        time_step = get_city_config(city).time_step.value
        path = models_dir / city / "metadata.json"
        if not path.exists():
            rows.append({"city": city, "time_step": time_step, "status": "pending"})
            continue
        meta = json.loads(path.read_text(encoding="utf-8"))
        test, baselines = meta["test_metrics"], meta["baseline_test_metrics"]
        best = min(baselines, key=lambda name: baselines[name]["mae"])
        rows.append(
            {
                "city": city,
                "time_step": time_step,
                "status": "trained",
                "model": meta["model_name"],
                "val_mae": meta["val_metrics"]["mae"],
                "test_mae": test["mae"],
                "best_baseline": best,
                "best_baseline_test_mae": baselines[best]["mae"],
                "test_mae_gain_pct": 100 * (1 - test["mae"] / baselines[best]["mae"]),
                "test_area_period_mae": test["area_period_mae"],
                "test_poisson_deviance": test["poisson_deviance"],
                "test_top10_hit_rate": test["top10_hit_rate"],
                "best_baseline_test_top10_hit_rate": baselines[best]["top10_hit_rate"],
                "beats_all_baselines_val": meta["beats_all_baselines"]["val"],
                "beats_all_baselines_test": meta["beats_all_baselines"]["test"],
                "dvc_data_hash": meta["dvc_data_hash"],
            }
        )
    return pd.DataFrame(rows)


def _to_markdown(df: pd.DataFrame) -> str:
    def cell(value: Any) -> str:
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return "-"
        return f"{value:.3f}" if isinstance(value, float) else str(value)

    lines = ["| " + " | ".join(df.columns) + " |", "|" + " --- |" * len(df.columns)]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.to_numpy(dtype=object)]
    return "\n".join(lines)


def export_summary() -> pd.DataFrame:
    """Write the summary table (CSV) and a Markdown report covering all three experiments."""
    settings, reports = get_settings(), _reports_dir()
    table = build_summary_table(settings.artifacts_dir / "models", sorted(load_city_configs()))
    table.to_csv(reports / "portability_summary.csv", index=False)

    sections = [
        "# Portability results",
        "## Experiment 1: model vs local baselines (held-out test split)",
        _to_markdown(table.drop(columns=["dvc_data_hash"], errors="ignore")),
    ]
    transfer_path = reports / "portability_transfer.json"
    if transfer_path.exists():
        res = json.loads(transfer_path.read_text(encoding="utf-8"))
        scores = {
            f"{res['source']} model, not retrained": res["transfer"],
            f"{res['target']} model, trained locally": res["local"],
            **res["baselines"],
        }
        low, high = res["mae_gap_ci95"]
        bias = pd.DataFrame(
            {
                "crime_family": list(res["transfer_bias_pct_by_family"]),
                "transfer_bias_pct": list(res["transfer_bias_pct_by_family"].values()),
                "local_bias_pct": list(res["local_bias_pct_by_family"].values()),
            }
        )
        sections += [
            f"## Experiment 2: direct transfer {res['source']} -> {res['target']}",
            f"{res['n_periods']} test periods, {res['test_start']} to {res['test_end']}.",
            _to_markdown(pd.DataFrame([{"predictor": k, **v} for k, v in scores.items()])),
            f"Transfer MAE minus local MAE: {res['mae_gap']:+.3f} ({res['mae_gap_pct']:+.1f}%), "
            f"95% CI [{low:+.3f}, {high:+.3f}] (bootstrap over weeks).",
            "Bias of predicted totals, by crime family:",
            _to_markdown(bias),
        ]
    curve_path = reports / "portability_learning_curve.json"
    if curve_path.exists():
        curve = json.loads(curve_path.read_text(encoding="utf-8"))
        minimum = curve["minimum_weeks_to_beat_baseline"]
        sections += [
            f"## Experiment 3: learning curve on {curve['city']}",
            f"Model: {curve['model_name']}. Mean over {curve['points'][0]['n_origins']} "
            f"consecutive {curve['eval_weeks_per_origin']}-week evaluation blocks; each window "
            f"also uses {WARMUP_PERIODS} warm-up weeks to compute lags.",
            _to_markdown(pd.DataFrame(curve["points"])),
            f"Minimum local history that beats the best baseline: **{minimum} weeks**."
            if minimum
            else "No tested window beats the best baseline.",
        ]
    (reports / "portability_summary.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the portability experiments.")
    parser.add_argument("experiment", choices=["transfer", "learning-curve", "summary", "all"])
    parser.add_argument("--source", default="chicago", help="City whose model is transferred")
    parser.add_argument("--target", default="san_francisco", help="City evaluated")
    parser.add_argument("--origins", type=int, default=6, help="Learning-curve evaluation blocks")
    parser.add_argument("--no-mlflow", action="store_true", help="Do not log runs to MLflow")
    args = parser.parse_args()

    load_dotenv(override=False)
    configure_logging(get_settings().log_level)
    log_mlflow = not args.no_mlflow
    if args.experiment in ("transfer", "all"):
        run_direct_transfer(args.source, args.target, log_mlflow=log_mlflow)
    if args.experiment in ("learning-curve", "all"):
        run_city_learning_curve(args.target, n_origins=args.origins, log_mlflow=log_mlflow)
    export_summary()


if __name__ == "__main__":
    main()
