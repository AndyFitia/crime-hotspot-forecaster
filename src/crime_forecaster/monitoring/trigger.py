"""Automated Stage 9 -> Stage 1 retrain trigger decision policy."""

from __future__ import annotations

from datetime import UTC, datetime

from crime_forecaster.core.contracts import MonitoringStatus


def evaluate_retrain_policy(
    city: str,
    drifted_feature_share: float,
    live_mae: float | None,
    reference_mae: float | None,
    mae_degradation_ratio_threshold: float = 1.15,
    drift_share_threshold: float = 0.30,
    report_url: str | None = None,
) -> MonitoringStatus:
    """Decide whether a city model must trigger automated retraining.

    Triggers retraining when EITHER:
    1. Live MAE degrades past `mae_degradation_ratio_threshold` x reference_mae, OR
    2. Evidently reports feature drift share >= `drift_share_threshold`.
    """
    reasons: list[str] = []
    drift_detected = drifted_feature_share >= drift_share_threshold
    if drift_detected:
        reasons.append(
            f"Feature drift share {drifted_feature_share:.2%} >= threshold "
            f"{drift_share_threshold:.2%}"
        )

    ratio: float | None = None
    if live_mae is not None and reference_mae is not None and reference_mae > 0:
        ratio = round(live_mae / reference_mae, 4)
        if ratio >= mae_degradation_ratio_threshold:
            reasons.append(
                f"Live MAE ({live_mae:.2f}) degraded by {ratio:.2f}x vs reference "
                f"({reference_mae:.2f}), threshold={mae_degradation_ratio_threshold:.2f}x"
            )

    return MonitoringStatus(
        city=city,
        evaluated_at=datetime.now(UTC),
        drift_detected=drift_detected,
        drifted_feature_share=round(drifted_feature_share, 4),
        live_mae=round(live_mae, 4) if live_mae is not None else None,
        reference_mae=round(reference_mae, 4) if reference_mae is not None else None,
        mae_degradation_ratio=ratio,
        should_retrain=bool(reasons),
        retrain_reasons=reasons,
        report_url=report_url,
    )
