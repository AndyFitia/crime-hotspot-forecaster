"""Local feature attribution wrapper (SHAP with lightweight occlusion fallback)."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd
from sklearn.pipeline import Pipeline

from crime_forecaster.core.contracts import FeatureContribution


def explain_numeric_features(
    model: Pipeline,
    row_df: pd.DataFrame,
    background_means: dict[str, float],
    numeric_features: Sequence[str],
) -> list[FeatureContribution]:
    """Compute local per-feature contributions for a single forecast row.

    Uses single-feature leave-one-out occlusion against training background means
    to keep runtime memory low on Render's 512 MB tier; offline audits can pair
    this with TreeSHAP/LIME.
    """
    base_pred = float(model.predict(row_df)[0])
    contributions: list[FeatureContribution] = []

    for feat in numeric_features:
        if feat not in row_df.columns:
            continue
        perturbed = row_df.copy()
        perturbed[feat] = background_means.get(feat, 0.0)
        perturbed_pred = float(model.predict(perturbed)[0])
        contributions.append(
            FeatureContribution(
                feature=feat,
                feature_value=round(float(row_df[feat].iloc[0]), 4),
                shap_value=round(base_pred - perturbed_pred, 4),
            )
        )

    contributions.sort(key=lambda c: abs(c.shap_value), reverse=True)
    return contributions
