"""Unit tests for the ICAI 2026 XAI Robustness, Fidelity & Trust Certification module."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from crime_forecaster.features.builder import ALL_FEATURE_COLUMNS, NUMERIC_FEATURE_COLUMNS
from crime_forecaster.xai.audit import (
    audit_explanation,
    compute_fidelity,
    compute_robustness,
    compute_trust_score,
    normalize_attribution_distribution,
)
from crime_forecaster.xai.benchmark import benchmark_xai_audit


def test_zero_attribution_vector_never_produces_nan() -> None:
    """Guards against the XGBoost+SHAP NaN edge case documented in ICAI 2026 Section 4.3.2."""
    dist = normalize_attribution_distribution(np.zeros(5))
    assert np.all(np.isfinite(dist))
    assert float(dist.sum()) == pytest.approx(1.0)


def test_constant_explainer_achieves_perfect_robustness() -> None:
    x = np.array([10.0, 5.0, 2.0, 1.0])
    stds = np.array([2.0, 1.0, 0.5, 0.2])
    robustness = compute_robustness(
        explain_fn=lambda _v: np.array([0.5, 0.3, 0.15, 0.05]),
        x=x,
        feature_stds=stds,
        n_perturbations=15,
    )
    assert robustness == pytest.approx(1.0, abs=1e-6)


def test_audit_explanation_returns_valid_trust_score() -> None:
    weights = np.array([0.6, 0.3, 0.1, 0.0])
    x = np.array([12.0, 8.0, 4.0, 1.0])
    means = np.array([10.0, 7.0, 3.5, 1.0])
    stds = np.array([2.0, 1.5, 1.0, 0.5])

    def predict_fn(v: np.ndarray) -> float:
        return float(np.dot(weights, v))

    def explain_fn(v: np.ndarray) -> np.ndarray:
        return weights * (v - means)

    score = audit_explanation(
        predict_fn=predict_fn,
        explain_fn=explain_fn,
        x=x,
        feature_means=means,
        feature_stds=stds,
        n_perturbations=15,
    )
    assert 0.0 <= score.robustness <= 1.0
    assert 0.0 <= score.fidelity <= 1.0
    assert score.trust_score == pytest.approx(
        compute_trust_score(score.robustness, score.fidelity), abs=1e-3
    )


def test_compute_fidelity_stays_bounded() -> None:
    x = np.array([20.0, 10.0, 2.0])
    base = np.array([5.0, 5.0, 2.0])
    f = compute_fidelity(
        predict_fn=lambda v: float(v[0] * 0.8 + v[1] * 0.2),
        x=x,
        attributions=np.array([12.0, 1.0, 0.0]),
        baseline_values=base,
    )
    assert 0.0 <= f <= 1.0


def test_benchmark_xai_audit_summarizes_sampled_rows() -> None:
    class LinearModel:
        def predict(self, frame) -> np.ndarray:
            weights = np.arange(1, len(NUMERIC_FEATURE_COLUMNS) + 1, dtype=float)
            return frame[list(NUMERIC_FEATURE_COLUMNS)].to_numpy(dtype=float) @ weights

    rows = []
    for row_idx in range(5):
        row = {
            column: float(row_idx + idx + 1)
            for idx, column in enumerate(NUMERIC_FEATURE_COLUMNS)
        }
        row.update({"area_id": str(row_idx), "crime_family": "property"})
        rows.append(row)
    test_rows = pd.DataFrame(rows, columns=ALL_FEATURE_COLUMNS)
    means = test_rows[list(NUMERIC_FEATURE_COLUMNS)].mean().to_numpy(dtype=float)
    stds = test_rows[list(NUMERIC_FEATURE_COLUMNS)].std(ddof=0).to_numpy(dtype=float)

    result = benchmark_xai_audit(
        model=LinearModel(),
        test_rows=test_rows,
        feature_means=means,
        feature_stds=stds,
        n_samples=3,
        audit_config={"n_perturbations": 5},
    )

    assert result["n_samples"] == 3
    for metric in ("robustness", "fidelity", "trust_score"):
        assert 0.0 <= result[f"{metric}_mean"] <= 1.0
        assert 0.0 <= result[f"{metric}_std"] <= 1.0
    assert 0.0 <= result["certified_pct"] <= 100.0
    assert result["mean_latency_ms"] >= 0.0
