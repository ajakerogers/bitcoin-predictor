"""On-chain feature engineering (BGeometrics + CoinMetrics)."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.utils.config import OnchainConfig

logger = logging.getLogger(__name__)

# Columns from BGeometrics and CoinMetrics
ONCHAIN_COLS = [
    "mvrv", "sopr", "cdd", "puell", "funding_rate", "open_interest",
    "cm_txcnt", "cm_adractcnt", "cm_hashrate", "cm_blkcnt",
]


class OnchainFeatureBuilder:
    """Generates on-chain features: rolling MAs and z-scores."""

    def __init__(self, config: OnchainConfig):
        self.config = config

    def build(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add on-chain features for any available on-chain columns."""
        result = df.copy()
        c = self.config

        available = [col for col in ONCHAIN_COLS if col in result.columns]
        if not available:
            logger.warning("No on-chain columns found — skipping on-chain features")
            return result

        for col in available:
            series = result[col].astype(float)

            # Rolling moving averages
            for window in c.ma_windows:
                result[f"{col}_ma_{window}d"] = series.rolling(window, min_periods=1).mean()

            # Z-score (rolling)
            rolling_mean = series.rolling(c.zscore_window, min_periods=30).mean()
            rolling_std = series.rolling(c.zscore_window, min_periods=30).std()
            result[f"{col}_zscore"] = np.where(
                rolling_std > 0,
                (series - rolling_mean) / rolling_std,
                0.0,
            )

        logger.info(f"Built on-chain features for {len(available)} metrics")
        return result
