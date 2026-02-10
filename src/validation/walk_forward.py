"""Purged expanding-window walk-forward cross-validation."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import pandas as pd

from src.utils.config import WalkForwardConfig

logger = logging.getLogger(__name__)


@dataclass
class CVSplit:
    """A single cross-validation split."""
    fold: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    val_start: pd.Timestamp
    val_end: pd.Timestamp


class PurgedWalkForwardCV:
    """Expanding-window CV with purge gap (embargo) between train and validation.

    - Training window expands from min_train_days
    - Embargo of embargo_days between train end and val start
    - Validation windows are step_days long
    """

    def __init__(self, config: WalkForwardConfig):
        self.config = config

    def split(self, df: pd.DataFrame) -> list[CVSplit]:
        """Generate CV split definitions.

        Args:
            df: DataFrame with DatetimeIndex.

        Returns:
            List of CVSplit objects.
        """
        dates = df.index.sort_values()
        total_days = (dates[-1] - dates[0]).days

        min_train = pd.Timedelta(days=self.config.min_train_days)
        embargo = pd.Timedelta(days=self.config.embargo_days)
        step = pd.Timedelta(days=self.config.step_days)

        splits = []
        train_start = dates[0]

        # Calculate first possible validation start
        first_val_start = train_start + min_train + embargo

        for fold in range(self.config.n_splits):
            val_start = first_val_start + fold * step
            val_end = val_start + step

            if val_end > dates[-1]:
                val_end = dates[-1]
            if val_start >= dates[-1]:
                break

            train_end = val_start - embargo

            splits.append(CVSplit(
                fold=fold,
                train_start=train_start,
                train_end=train_end,
                val_start=val_start,
                val_end=val_end,
            ))

            logger.info(
                f"Fold {fold}: train [{train_start.date()} → {train_end.date()}], "
                f"val [{val_start.date()} → {val_end.date()}]"
            )

        logger.info(f"Generated {len(splits)} CV splits")
        return splits

    def get_train_val(
        self, df: pd.DataFrame, split: CVSplit,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Extract train/val DataFrames for a given split."""
        train = df[(df.index >= split.train_start) & (df.index <= split.train_end)]
        val = df[(df.index >= split.val_start) & (df.index <= split.val_end)]
        return train, val
