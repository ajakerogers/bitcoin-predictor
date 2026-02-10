"""YFinance collector for BTC-USD OHLCV and macro tickers."""

from __future__ import annotations

import logging
from datetime import date

import pandas as pd
import yfinance as yf

from src.data.collectors.base import BaseCollector
from src.utils.config import YFinanceConfig

logger = logging.getLogger(__name__)


class YFinanceCollector(BaseCollector):
    """Collects BTC-USD OHLCV and macro indicator closes (VIX, DXY, S&P500, Gold)."""

    name = "yfinance"

    def __init__(self, config: YFinanceConfig):
        self.btc_ticker = config.btc_ticker
        self.macro_tickers = config.macro_tickers

    def fetch(self, start: date, end: date) -> pd.DataFrame:
        start_str = start.isoformat()
        end_str = end.isoformat()

        # BTC-USD OHLCV
        logger.info(f"Fetching {self.btc_ticker} from {start_str} to {end_str}")
        btc = yf.download(self.btc_ticker, start=start_str, end=end_str, progress=False)
        if btc.empty:
            raise ValueError(f"No data returned for {self.btc_ticker}")

        # Flatten multi-level columns if present
        if isinstance(btc.columns, pd.MultiIndex):
            btc.columns = btc.columns.get_level_values(0)

        btc = btc.rename(columns={
            "Open": "btc_open",
            "High": "btc_high",
            "Low": "btc_low",
            "Close": "btc_close",
            "Volume": "btc_volume",
        })
        btc = btc[["btc_open", "btc_high", "btc_low", "btc_close", "btc_volume"]]

        # Macro tickers — close only
        for label, ticker in self.macro_tickers.items():
            logger.info(f"Fetching macro ticker: {ticker} ({label})")
            try:
                data = yf.download(ticker, start=start_str, end=end_str, progress=False)
                if isinstance(data.columns, pd.MultiIndex):
                    data.columns = data.columns.get_level_values(0)
                if not data.empty:
                    btc[f"{label}_close"] = data["Close"]
                else:
                    logger.warning(f"No data for {ticker}, filling with NaN")
                    btc[f"{label}_close"] = float("nan")
            except Exception as e:
                logger.warning(f"Failed to fetch {ticker}: {e}")
                btc[f"{label}_close"] = float("nan")

        btc.index = pd.to_datetime(btc.index)
        btc.index.name = "date"
        return btc
