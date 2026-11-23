"""Portability experiment runners (direct transfer and learning curve).

- Direct Transfer: evaluate a Chicago-trained model on San Francisco without
  retraining versus a locally trained SF model.
- Learning Curve: retrain on 4, 8, 12, 26, and 52 weeks of local history to
  measure how much local data is needed to beat the baseline.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from crime_forecaster.features.builder import ALL_FEATURE_COLUMNS, build_features
from crime_forecaster.modeling.metrics import evaluate_predictions
from crime_forecaster.modeling.train import build_model_pipeline


@dataclass(frozen=True)
class LearningCurvePoint:
    train_weeks: int
    val_mae: float
    val_top10_hit_rate: float


def run_learning_curve(
    canonical_df: pd.DataFrame,
    country_code: str,
    window_weeks: Sequence[int] = (4, 8, 12, 26, 52),
    model_name: str = "hist_gradient_boosting_poisson",
    eval_weeks: int = 8,
) -> list[LearningCurvePoint]:
    """Train on progressively longer local history windows and evaluate on held-out tail."""
    featured = build_features(canonical_df, country_code=country_code)
    periods = sorted(featured["period_start"].unique())
    if len(periods) <= eval_weeks + min(window_weeks):
        raise ValueError("Not enough historical periods to compute learning curve.")

    eval_periods = set(periods[-eval_weeks:])
    history_periods = periods[:-eval_weeks]
    eval_df = featured[featured["period_start"].isin(eval_periods)].copy()

    results: list[LearningCurvePoint] = []
    for n_weeks in window_weeks:
        if n_weeks > len(history_periods):
            continue
        selected = set(history_periods[-n_weeks:])
        train_df = featured[featured["period_start"].isin(selected)].copy()
        pipe = build_model_pipeline(model_name=model_name)
        pipe.fit(train_df[list(ALL_FEATURE_COLUMNS)], train_df["incident_count"])
        preds = np.clip(pipe.predict(eval_df[list(ALL_FEATURE_COLUMNS)]), 0.0, None)
        scores = evaluate_predictions(eval_df, preds)
        results.append(
            LearningCurvePoint(
                train_weeks=n_weeks,
                val_mae=scores["mae"],
                val_top10_hit_rate=scores["top10_hit_rate"],
            )
        )
    return results
