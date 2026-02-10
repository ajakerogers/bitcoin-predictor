"""Macro feature engineering (VIX, DXY, S&P500, Gold)."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.utils.config import MacroConfig

logger = logging.getLogger(__name__)

MACRO_COLS = ["vix_close", "dxy_close", "sp500_close", "gold_close"]


class MacroFeatureBuilder:
    """Generates macro features: log returns, momentum, rolling BTC correlation."""

    def __init__(self, config: MacroConfig):
        self.config = config

    def build(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add macro features for available macro columns."""
        result = df.copy()
        c = self.config

        available = [col for col in MACRO_COLS if col in result.columns]
        if not available:
            logger.warning("No macro columns found — skipping macro features")
            return result

        btc_log_ret = np.log(result["btc_close"] / result["btc_close"].shift(1))

        for col in available:
            prefix = col.replace("_close", "")
            series = result[col].astype(float)

            # Log return
            result[f"{prefix}_log_return"] = np.log(series / series.shift(c.return_period))

            # Momentum
            result[f"{prefix}_momentum_{c.momentum_period}d"] = series.pct_change(
                c.momentum_period
            )

            # Rolling correlation with BTC
            macro_log_ret = np.log(series / series.shift(1))
            result[f"{prefix}_btc_corr_{c.correlation_window}d"] = (
                btc_log_ret.rolling(c.correlation_window, min_periods=10).corr(macro_log_ret)
            )

        logger.info(f"Built macro features for {len(available)} tickers")
        return result
