"""Reference naive baselines every ML model must beat (logged alongside ML runs)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin


class ColumnLookupBaseline(BaseEstimator, RegressorMixin):
    """Scikit-learn compatible baseline predicting directly from a historical lag column.

    Supports:
    - 'same_as_last_week'   -> lag_1
    - 'rolling_4_week_avg'  -> rolling_mean_4  (Chicago benchmark: 7.89 MAE)
    - 'same_week_last_year' -> lag_52
    """

    def __init__(self, feature_column: str = "rolling_mean_4") -> None:
        self.feature_column = feature_column

    def fit(
        self,
        X: pd.DataFrame,  # noqa: N803
        y: np.ndarray | pd.Series | None = None,
    ) -> ColumnLookupBaseline:
        if self.feature_column not in X.columns:
            raise ValueError(f"Baseline feature '{self.feature_column}' not in input DataFrame.")
        self.fallback_value_: float = float(np.nanmean(y)) if y is not None else 0.0
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:  # noqa: N803
        vals = X[self.feature_column].to_numpy(dtype=float)
        vals = np.where(np.isnan(vals), self.fallback_value_, vals)
        return np.clip(vals, 0.0, None)


def get_standard_baselines() -> dict[str, ColumnLookupBaseline]:
    """Return the three mandatory baselines from the project specification."""
    return {
        "baseline_last_period": ColumnLookupBaseline(feature_column="lag_1"),
        "baseline_rolling_4_avg": ColumnLookupBaseline(feature_column="rolling_mean_4"),
        "baseline_same_period_last_year": ColumnLookupBaseline(feature_column="lag_52"),
    }
