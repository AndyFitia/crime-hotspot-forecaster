"""Domain evaluation metrics for count-based crime hotspot forecasting."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_poisson_deviance


def compute_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error (primary metric; Chicago benchmark to beat: 7.89)."""
    return float(mean_absolute_error(y_true, np.clip(y_pred, 0.0, None)))


def compute_poisson_deviance(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-6) -> float:
    """Mean Poisson deviance for non-negative count predictions."""
    y_true_safe = np.clip(np.asarray(y_true, dtype=float), 0.0, None)
    y_pred_safe = np.clip(np.asarray(y_pred, dtype=float), eps, None)
    return float(mean_poisson_deviance(y_true_safe, y_pred_safe))


def compute_top_k_hit_rate(
    df: pd.DataFrame,
    pred_col: str = "predicted_count",
    target_col: str = "incident_count",
    k: int = 10,
) -> float:
    """Average fraction of top-k predicted areas that are truly in the period's top-k.

    Aggregates total incidents per (period_start, area_id) before ranking.
    """
    if df.empty:
        return 0.0

    area_totals = df.groupby(["period_start", "area_id"], as_index=False)[
        [target_col, pred_col]
    ].sum()

    hits: list[float] = []
    for _, grp in area_totals.groupby("period_start"):
        effective_k = min(k, len(grp))
        if effective_k == 0:
            continue
        true_top = set(grp.nlargest(effective_k, target_col)["area_id"])
        pred_top = set(grp.nlargest(effective_k, pred_col)["area_id"])
        hits.append(len(true_top & pred_top) / effective_k)

    return float(np.mean(hits)) if hits else 0.0


def evaluate_predictions(
    df: pd.DataFrame,
    y_pred: np.ndarray,
    target_col: str = "incident_count",
    top_k: int = 10,
) -> dict[str, float]:
    """Compute the full standard metric suite logged to MLflow."""
    y_true = df[target_col].to_numpy(dtype=float)
    y_pred_clean = np.clip(np.asarray(y_pred, dtype=float), 0.0, None)
    eval_df = df[["period_start", "area_id", target_col]].copy()
    eval_df["predicted_count"] = y_pred_clean

    # Also compute area-week total MAE (matches the 7.89 Chicago benchmark definition)
    area_week = eval_df.groupby(["period_start", "area_id"], as_index=False)[
        [target_col, "predicted_count"]
    ].sum()

    return {
        "mae": compute_mae(y_true, y_pred_clean),
        "area_period_mae": compute_mae(
            area_week[target_col].to_numpy(dtype=float),
            area_week["predicted_count"].to_numpy(dtype=float),
        ),
        "poisson_deviance": compute_poisson_deviance(y_true, y_pred_clean),
        f"top{top_k}_hit_rate": compute_top_k_hit_rate(eval_df, k=top_k),
    }
