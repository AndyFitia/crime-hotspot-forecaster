"""Local feature attribution wrappers with a lightweight occlusion fallback."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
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
        raw = float(row_df[feat].iloc[0])
        contributions.append(
            FeatureContribution(
                feature=feat,
                feature_value=0.0 if np.isnan(raw) else round(raw, 4),
                shap_value=round(base_pred - perturbed_pred, 4),
            )
        )

    contributions.sort(key=lambda c: abs(c.shap_value), reverse=True)
    return contributions


def _select_output(values: Any, class_index: int) -> np.ndarray:
    """Normalize SHAP output across versions to shape (n_rows, n_features)."""
    if isinstance(values, list):  # older shap: one array per class
        values = values[class_index if len(values) > 1 else 0]
    arr = np.asarray(values, dtype=float)
    if arr.ndim == 3:  # newer shap: (rows, features, classes)
        arr = arr[:, :, class_index if arr.shape[2] > 1 else 0]
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr


def explain_with_treeshap(
    model: Pipeline,
    row_df: pd.DataFrame,
    numeric_features: Sequence[str],
    *,
    explainer: Any | None = None,
    background_means: dict[str, float] | None = None,
    class_index: int = 1,
) -> list[FeatureContribution]:
    """Compute local SHAP attributions via TreeExplainer, falling back to occlusion."""
    try:
        import shap
    except ImportError as exc:
        raise ImportError("TreeSHAP requires the optional 'shap' ML dependency") from exc

    if len(row_df) != 1:
        raise ValueError(f"Expected exactly one row, got {len(row_df)}")
    if not isinstance(model, Pipeline) or "model" not in model.named_steps:
        raise TypeError("TreeSHAP requires a fitted sklearn Pipeline with a 'model' step")

    estimator = model.named_steps["model"]
    preprocessor = model.named_steps.get("preprocessor")
    if preprocessor is None:
        raise TypeError("TreeSHAP requires a fitted Pipeline with a 'preprocessor' step")

    if explainer is None:
        try:
            explainer = shap.TreeExplainer(estimator)
        except (TypeError, ValueError):
            # Non-tree estimators (e.g. PoissonRegressor) fall back cleanly to occlusion
            return explain_numeric_features(
                model=model,
                row_df=row_df,
                background_means=background_means or {},
                numeric_features=numeric_features,
            )

    transformed = preprocessor.transform(row_df)
    if sparse.issparse(transformed):
        transformed = transformed.toarray()
    transformed_names = list(preprocessor.get_feature_names_out())

    row_values = _select_output(explainer.shap_values(transformed), class_index)[0]

    contributions: list[FeatureContribution] = []
    for feature in numeric_features:
        if feature not in row_df.columns:
            continue
        idx = [
            i
            for i, name in enumerate(transformed_names)
            if name == feature or name.endswith(f"__{feature}")
        ]
        if not idx:
            continue
        raw = float(row_df[feature].iloc[0])
        contributions.append(
            FeatureContribution(
                feature=feature,
                feature_value=0.0 if np.isnan(raw) else round(raw, 4),
                shap_value=round(float(row_values[idx].sum()), 4),
            )
        )

    contributions.sort(key=lambda c: abs(c.shap_value), reverse=True)
    return contributions


def build_lime_explainer(
    train_df: pd.DataFrame,
    numeric_features: Sequence[str],
    *,
    classification: bool,
    random_state: int = 42,
) -> Any:
    """Build once at startup; LIME needs training data to learn feature distributions."""
    try:
        from lime.lime_tabular import LimeTabularExplainer
    except ImportError as exc:
        raise ImportError("LIME requires the optional 'lime' ML dependency") from exc

    cols = list(numeric_features)
    data = train_df[cols].astype(float)
    data = data.fillna(data.median())  # LIME cannot handle NaN
    return LimeTabularExplainer(
        data.to_numpy(),
        feature_names=cols,
        mode="classification" if classification else "regression",
        discretize_continuous=False,  # keeps one weight per feature
        random_state=random_state,
    )


def explain_with_lime(
    model: Pipeline,
    row_df: pd.DataFrame,
    numeric_features: Sequence[str],
    explainer: Any,
    *,
    class_index: int = 1,
    num_samples: int = 1000,
) -> list[FeatureContribution]:
    """Compute local LIME attributions mapped to FeatureContribution."""
    if len(row_df) != 1:
        raise ValueError(f"Expected exactly one row, got {len(row_df)}")

    cols = [f for f in numeric_features if f in row_df.columns]
    classification = hasattr(model, "predict_proba")

    def predict_fn(samples: np.ndarray) -> np.ndarray:
        # LIME perturbs numeric features only; every other column stays fixed at the row's values
        batch = row_df.loc[row_df.index.repeat(len(samples))].reset_index(drop=True)
        batch = batch.astype({c: float for c in cols})
        batch[cols] = samples
        preds = model.predict_proba(batch) if classification else model.predict(batch)
        return np.asarray(preds, dtype=float)

    instance = row_df[cols].astype(float).fillna(0.0).to_numpy()[0]
    explanation = explainer.explain_instance(
        instance,
        predict_fn,
        num_features=len(cols),
        num_samples=num_samples,
        labels=(class_index,) if classification else (1,),
    )
    # local_exp holds one entry: the requested class (or the single regression output)
    weights = next(iter(explanation.local_exp.values()))

    contributions: list[FeatureContribution] = []
    for idx, weight in weights:
        raw = float(row_df[cols[idx]].iloc[0])
        contributions.append(
            FeatureContribution(
                feature=cols[idx],
                feature_value=0.0 if np.isnan(raw) else round(raw, 4),
                shap_value=round(float(weight), 4),
            )
        )
    contributions.sort(key=lambda c: abs(c.shap_value), reverse=True)
    return contributions
