"""Unit tests for Stage 9 automated retrain trigger policy."""

from __future__ import annotations

from crime_forecaster.monitoring.trigger import evaluate_retrain_policy


def test_retrain_policy_healthy_does_not_trigger() -> None:
    status = evaluate_retrain_policy(
        city="chicago",
        drifted_feature_share=0.10,
        live_mae=7.5,
        reference_mae=7.89,
    )
    assert not status.should_retrain
    assert not status.drift_detected
    assert status.retrain_reasons == []


def test_retrain_policy_triggers_on_mae_degradation() -> None:
    status = evaluate_retrain_policy(
        city="chicago",
        drifted_feature_share=0.05,
        live_mae=9.8,
        reference_mae=7.89,
        mae_degradation_ratio_threshold=1.15,
    )
    assert status.should_retrain
    assert any("Live MAE" in r for r in status.retrain_reasons)


def test_retrain_policy_triggers_on_feature_drift() -> None:
    status = evaluate_retrain_policy(
        city="chicago",
        drifted_feature_share=0.45,
        live_mae=7.6,
        reference_mae=7.89,
        drift_share_threshold=0.30,
    )
    assert status.should_retrain
    assert status.drift_detected
    assert any("Feature drift share" in r for r in status.retrain_reasons)
