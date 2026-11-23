"""Data drift detection via Evidently AI (with fast KS-test fallback for slim runtimes)."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
from scipy.stats import ks_2samp

logger = logging.getLogger(__name__)


def compute_feature_drift_share(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    feature_columns: Sequence[str],
    p_value_threshold: float = 0.05,
    html_report_path: Path | None = None,
) -> tuple[float, dict[str, float]]:
    """Compare reference vs current feature distributions and return (drift_share, p_values).

    Generates an Evidently HTML report when `evidently` is installed and
    `html_report_path` is provided; always computes per-feature KS p-values.
    """
    valid_cols = [
        c for c in feature_columns if c in reference_df.columns and c in current_df.columns
    ]
    if not valid_cols or reference_df.empty or current_df.empty:
        return 0.0, {}

    p_values: dict[str, float] = {}
    drifted_count = 0
    for col in valid_cols:
        ref_vals = reference_df[col].dropna().to_numpy(dtype=float)
        cur_vals = current_df[col].dropna().to_numpy(dtype=float)
        if ref_vals.size < 2 or cur_vals.size < 2:
            continue
        _, p_val = ks_2samp(ref_vals, cur_vals)
        p_values[col] = round(float(p_val), 6)
        if p_val < p_value_threshold:
            drifted_count += 1

    drift_share = drifted_count / len(p_values) if p_values else 0.0

    if html_report_path is not None:
        try:
            from evidently.metric_preset import DataDriftPreset
            from evidently.report import Report

            report = Report(metrics=[DataDriftPreset()])
            report.run(reference_data=reference_df[valid_cols], current_data=current_df[valid_cols])
            html_report_path.parent.mkdir(parents=True, exist_ok=True)
            report.save_html(str(html_report_path))
            logger.info("Saved Evidently drift report to %s", html_report_path)
        except ImportError:
            logger.info("Evidently not installed; skipping HTML report export.")

    return drift_share, p_values
