"""Sentiment feature engineering from Fear & Greed Index."""

from __future__ import annotations

import logging

import pandas as pd

from src.utils.config import SentimentConfig

logger = logging.getLogger(__name__)


class SentimentFeatureBuilder:
    """Generates sentiment features from FGI data."""

    def __init__(self, config: SentimentConfig):
        self.config = config

    def build(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add sentiment features. Requires fgi_value column."""
        result = df.copy()
        c = self.config

        if "fgi_value" not in result.columns:
            logger.warning("fgi_value not found — skipping sentiment features")
            return result

        fgi = result["fgi_value"].astype(float)

        # Moving averages
        for window in c.fgi_ma_windows:
            result[f"fgi_ma_{window}d"] = fgi.rolling(window, min_periods=1).mean()

        # Rate of change
        result[f"fgi_roc_{c.fgi_roc_window}d"] = fgi.pct_change(c.fgi_roc_window)

        # Extreme flags
        result["fgi_extreme_fear"] = (fgi <= c.extreme_fear_threshold).astype(int)
        result["fgi_extreme_greed"] = (fgi >= c.extreme_greed_threshold).astype(int)

        # FGI deviation from MA
        result["fgi_dev_from_ma30"] = fgi - result.get(
            "fgi_ma_30d", fgi.rolling(30, min_periods=1).mean()
        )

        logger.info("Built sentiment features")
        return result
