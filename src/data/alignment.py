"""Align all data sources to BTC-USD daily clock via merge_asof."""

from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)


def align_to_btc_clock(
    btc_df: pd.DataFrame,
    *other_dfs: pd.DataFrame,
    tolerance: pd.Timedelta | None = None,
) -> pd.DataFrame:
    """Merge all DataFrames onto BTC-USD's DatetimeIndex using merge_asof.

    Uses backward fill to handle weekday gaps in macro data.

    Args:
        btc_df: BTC-USD DataFrame (defines the clock).
        other_dfs: Additional DataFrames to align.
        tolerance: Max time gap for merge_asof (default: 3 days).

    Returns:
        Single merged DataFrame on BTC-USD's date index.
    """
    if tolerance is None:
        tolerance = pd.Timedelta(days=3)

    result = btc_df.copy()
    result.index = pd.to_datetime(result.index)
    result = result.sort_index()

    for df in other_dfs:
        if df is None or df.empty:
            continue

        df = df.copy()
        df.index = pd.to_datetime(df.index)
        # Strip timezone info if present to match BTC clock
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)
        df.index = df.index.normalize()
        df = df.sort_index()

        # Skip columns already present
        overlap_cols = set(result.columns) & set(df.columns)
        if overlap_cols:
            logger.warning(f"Dropping overlapping columns: {overlap_cols}")
            df = df.drop(columns=list(overlap_cols))

        if df.empty:
            continue

        result = pd.merge_asof(
            result,
            df,
            left_index=True,
            right_index=True,
            direction="backward",
            tolerance=tolerance,
        )

    logger.info(
        f"Aligned dataset: {len(result)} rows, {len(result.columns)} columns"
    )
    return result
