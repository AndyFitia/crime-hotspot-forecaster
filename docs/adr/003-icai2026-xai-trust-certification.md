# ADR-003: ICAI 2026 XAI Trust Certification Layer

- **Status**: Accepted
- **Date**: 2026-11-22
- **Owners**: Member 3 (XAI & Monitoring), Member 4 (API & DevOps)

## Context
Post-hoc explainers (SHAP, LIME) can suffer from instability under input noise or low fidelity to model behavior. To audit explanations quantitatively rather than relying on visual inspection alone, we adopt the ICAI 2026 framework (Ralinirina et al., University of Fianarantsoa) formalizing Robustness ($R$), Fidelity ($F$), and a unified Trust Score ($T = \alpha R + \beta F$).

## Decision
1. Implement `src/crime_forecaster/xai/audit.py` directly following the ICAI 2026 equations: Gaussian input perturbations with Jensen-Shannon divergence for $R(x)$, top-$k$ feature ablation for $F(x)$, and $\alpha = \beta = 0.5$ for $T(x)$.
2. Add epsilon smoothing on attribution probability normalization to eliminate the zero-vector `NaN` divergence edge case reported in Section 4.3.2 of the paper.
3. Expose `XaiAuditScore` natively on `GET /api/v1/explain` and surface it in the Frontend UI.

## Consequences
- Explanations exposed via the API and UI carry quantitative robustness and fidelity metrics.
- Provides a standardized protocol for comparing explainers across model families.
