"""Strict chronological train/validation/test splitting with leakage checks."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd

from crime_forecaster.core.exceptions import DataLeakageError


@dataclass(frozen=True)
class TemporalSplit:
    """Chronologically ordered non-overlapping datasets."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def temporal_train_val_test_split(
    df: pd.DataFrame,
    train_end: date,
    val_end: date,
    date_col: str = "period_start",
) -> TemporalSplit:
    """Split dataset strictly by calendar date: train <= train_end < val <= val_end < test.

    Never shuffles rows. Raises DataLeakageError on invalid cutoffs or overlap.
    """
    if train_end >= val_end:
        raise DataLeakageError(
            f"Invalid temporal cutoffs: train_end ({train_end}) must be strictly before "
            f"val_end ({val_end})."
        )

    dates = pd.to_datetime(df[date_col]).dt.date
    train = df.loc[dates <= train_end].copy().reset_index(drop=True)
    val = df.loc[(dates > train_end) & (dates <= val_end)].copy().reset_index(drop=True)
    test = df.loc[dates > val_end].copy().reset_index(drop=True)

    # Defensive anti-leakage verification
    if not train.empty and not val.empty:
        max_train = pd.to_datetime(train[date_col]).dt.date.max()
        min_val = pd.to_datetime(val[date_col]).dt.date.min()
        if max_train >= min_val:
            raise DataLeakageError(
                f"Temporal overlap between train ({max_train}) and val ({min_val})"
            )

    if not val.empty and not test.empty:
        max_val = pd.to_datetime(val[date_col]).dt.date.max()
        min_test = pd.to_datetime(test[date_col]).dt.date.min()
        if max_val >= min_test:
            raise DataLeakageError(
                f"Temporal overlap between val ({max_val}) and test ({min_test})"
            )

    return TemporalSplit(train=train, val=val, test=test)
