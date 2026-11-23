"""ICAI 2026 Formal Methodological Framework for XAI Robustness, Fidelity & Trust Certification.

Implements Ralinirina, Ralaivao, Ralaivao, Ratovondrahona & Mahatody (ICAI 2026,
University of Fianarantsoa):
  1. Robustness R(x) = 1 - (1/N) * sum_i D_JS(E(x) || E(x + delta_i)), delta_i ~ N(0, sigma^2)
  2. Fidelity   F(x) = (1/|K|) * sum_{k in K} F_k(x) via top-k feature ablation
  3. Trust Score T(x) = alpha * R(x) + beta * F(x), default alpha = beta = 0.5

Engineering safeguard:
  Section 4.3.2 of the paper notes NaN robustness scores when an explainer returns
  all-zero/constant attributions. `normalize_attribution_distribution` applies safe
  epsilon smoothing so Jensen-Shannon divergence is always finite and well-defined.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from scipy.spatial.distance import jensenshannon

from crime_forecaster.core.contracts import XaiAuditScore


def normalize_attribution_distribution(attributions: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Convert raw feature attribution vector into a valid non-zero probability distribution."""
    abs_attr = np.abs(np.asarray(attributions, dtype=float))
    if abs_attr.size == 0:
        raise ValueError("Attribution vector cannot be empty.")
    total = float(abs_attr.sum())
    if not np.isfinite(total) or total <= eps:
        # Uniform fallback prevents NaN JS divergence on zero-attribution edge cases
        return np.full(abs_attr.shape, 1.0 / abs_attr.size, dtype=float)
    smoothed = abs_attr + eps
    normalized: np.ndarray = smoothed / float(smoothed.sum())
    return normalized


def compute_robustness(
    explain_fn: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    feature_stds: np.ndarray,
    sigma: float = 0.1,
    n_perturbations: int = 30,
    seed: int = 42,
) -> float:
    """Compute local explanation robustness R(x) in [0, 1] under Gaussian noise perturbations."""
    x_arr = np.asarray(x, dtype=float)
    stds = np.asarray(feature_stds, dtype=float)
    stds_safe = np.where(np.isfinite(stds) & (stds > 0.0), stds, 1.0)

    base_dist = normalize_attribution_distribution(explain_fn(x_arr))
    rng = np.random.default_rng(seed)

    divergences: list[float] = []
    for _ in range(n_perturbations):
        noise = rng.normal(loc=0.0, scale=sigma * stds_safe)
        perturbed_dist = normalize_attribution_distribution(explain_fn(x_arr + noise))
        # scipy jensenshannon returns sqrt(D_JS); base=2 bounds D_JS strictly in [0, 1]
        js_distance = float(jensenshannon(base_dist, perturbed_dist, base=2.0))
        js_div = 0.0 if not np.isfinite(js_distance) else js_distance**2
        divergences.append(float(np.clip(js_div, 0.0, 1.0)))

    return float(np.clip(1.0 - float(np.mean(divergences)), 0.0, 1.0))


def compute_fidelity(
    predict_fn: Callable[[np.ndarray], float],
    x: np.ndarray,
    attributions: np.ndarray,
    baseline_values: np.ndarray,
    k_values: Sequence[int] | None = None,
    eps: float = 1e-6,
) -> float:
    """Compute fidelity F(x) in [0, 1] via systematic top-k feature ablation.

    Ranks features by |attribution| descending, masks top-k features to
    `baseline_values` (e.g., training feature means), and averages F_k(x) over k.
    """
    x_arr = np.asarray(x, dtype=float)
    attr_arr = np.abs(np.asarray(attributions, dtype=float))
    base_arr = np.asarray(baseline_values, dtype=float)
    d = x_arr.size

    if d == 0:
        raise ValueError("Input vector x cannot be empty.")

    order = np.argsort(-attr_arr)
    ks = list(k_values) if k_values is not None else sorted({1, max(1, d // 4), max(1, d // 2), d})
    ks = [k for k in ks if 1 <= k <= d]

    base_pred = float(predict_fn(x_arr))
    denom = abs(base_pred) + eps

    fk_scores: list[float] = []
    for k in ks:
        x_ablated = x_arr.copy()
        top_k_idx = order[:k]
        x_ablated[top_k_idx] = base_arr[top_k_idx]
        ablated_pred = float(predict_fn(x_ablated))
        # Normalized prediction preservation / sensitivity score bounded in [0, 1]
        relative_change = abs(base_pred - ablated_pred) / denom
        fk = float(np.clip(1.0 - min(relative_change, 1.0), 0.0, 1.0))
        fk_scores.append(fk)

    return float(np.mean(fk_scores)) if fk_scores else 0.0


def compute_trust_score(
    robustness: float,
    fidelity: float,
    alpha: float = 0.5,
    beta: float = 0.5,
) -> float:
    """Compute unified ICAI 2026 Trust Score T(x) = alpha*R(x) + beta*F(x)."""
    if not np.isclose(alpha + beta, 1.0):
        raise ValueError(f"alpha + beta must equal 1.0 (got {alpha} + {beta}).")
    return float(np.clip(alpha * robustness + beta * fidelity, 0.0, 1.0))


def audit_explanation(
    predict_fn: Callable[[np.ndarray], float],
    explain_fn: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    feature_means: np.ndarray,
    feature_stds: np.ndarray,
    explainer_name: str = "SHAP",
    sigma: float = 0.1,
    n_perturbations: int = 30,
    alpha: float = 0.5,
    beta: float = 0.5,
    min_certified_score: float = 0.75,
    seed: int = 42,
) -> XaiAuditScore:
    """Run the complete ICAI 2026 Trust Certification audit for a single forecast."""
    attributions = explain_fn(np.asarray(x, dtype=float))
    robustness = compute_robustness(
        explain_fn=explain_fn,
        x=x,
        feature_stds=feature_stds,
        sigma=sigma,
        n_perturbations=n_perturbations,
        seed=seed,
    )
    fidelity = compute_fidelity(
        predict_fn=predict_fn,
        x=x,
        attributions=attributions,
        baseline_values=feature_means,
    )
    trust = compute_trust_score(robustness=robustness, fidelity=fidelity, alpha=alpha, beta=beta)
    return XaiAuditScore(
        explainer=explainer_name,
        robustness=round(robustness, 4),
        fidelity=round(fidelity, 4),
        trust_score=round(trust, 4),
        alpha=alpha,
        beta=beta,
        certified=trust >= min_certified_score,
        n_perturbations=n_perturbations,
        perturbation_sigma=sigma,
    )
