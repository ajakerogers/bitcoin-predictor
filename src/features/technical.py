"""Technical feature engineering using pandas-ta."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pandas_ta as ta

from src.utils.config import TechnicalConfig

logger = logging.getLogger(__name__)


class TechnicalFeatureBuilder:
    """Generates technical indicators from BTC OHLCV data."""

    def __init__(self, config: TechnicalConfig):
        self.config = config

    def build(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add technical features to dataframe. Requires btc_open/high/low/close/volume."""
        result = df.copy()
        c = self.config

        close = result["btc_close"]
        high = result["btc_high"]
        low = result["btc_low"]
        volume = result["btc_volume"]

        # MACD
        macd = ta.macd(close, fast=c.macd[0], slow=c.macd[1], signal=c.macd[2])
        if macd is not None:
            macd.columns = ["macd", "macd_hist", "macd_signal"]
            result = pd.concat([result, macd], axis=1)

        # RSI
        rsi = ta.rsi(close, length=c.rsi_period)
        if rsi is not None:
            result["rsi"] = rsi

        # Bollinger Bands
        bb = ta.bbands(close, length=c.bb_period, std=c.bb_std)
        if bb is not None:
            bb.columns = ["bb_lower", "bb_mid", "bb_upper", "bb_bandwidth", "bb_pct"]
            result = pd.concat([result, bb], axis=1)

        # ATR
        atr = ta.atr(high, low, close, length=c.atr_period)
        if atr is not None:
            result["atr"] = atr

        # OBV
        obv = ta.obv(close, volume)
        if obv is not None:
            result["obv"] = obv

        # EMAs
        for period in c.ema_periods:
            ema = ta.ema(close, length=period)
            if ema is not None:
                result[f"ema_{period}"] = ema

        # Stochastic %K
        stoch = ta.stoch(high, low, close, k=c.stoch_period)
        if stoch is not None:
            # pandas-ta returns STOCHk, STOCHd, and possibly STOCHj
            rename_map = {}
            for col in stoch.columns:
                col_lower = col.lower()
                if "k" in col_lower:
                    rename_map[col] = "stoch_k"
                elif "d" in col_lower:
                    rename_map[col] = "stoch_d"
                elif "j" in col_lower:
                    rename_map[col] = "stoch_j"
            stoch = stoch.rename(columns=rename_map)
            result = pd.concat([result, stoch], axis=1)

        # Log returns at various periods
        for period in c.log_return_periods:
            result[f"log_return_{period}d"] = np.log(close / close.shift(period))

        # Realized volatility
        daily_log_ret = np.log(close / close.shift(1))
        result["realized_vol"] = daily_log_ret.rolling(c.realized_vol_window).std() * np.sqrt(365)

        # Momentum (price change over N days)
        for period in c.momentum_periods:
            result[f"momentum_{period}d"] = close.pct_change(period)

        logger.info(f"Built {len(result.columns) - len(df.columns)} technical features")
        return result
