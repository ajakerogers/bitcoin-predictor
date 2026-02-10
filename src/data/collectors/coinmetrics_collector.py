"""Coin Metrics Community API collector."""

from __future__ import annotations

import logging
from datetime import date

import pandas as pd
import requests

from src.data.collectors.base import BaseCollector
from src.utils.config import CoinMetricsConfig

logger = logging.getLogger(__name__)

COMMUNITY_API_BASE = "https://community-api.coinmetrics.io/v4"


class CoinMetricsCollector(BaseCollector):
    """Collects on-chain metrics from Coin Metrics Community API."""

    name = "coinmetrics"

    def __init__(self, config: CoinMetricsConfig):
        self.asset = config.asset
        self.metrics = config.metrics

    def fetch(self, start: date, end: date) -> pd.DataFrame:
        if not self.metrics:
            return pd.DataFrame()

        metrics_str = ",".join(self.metrics)
        logger.info(f"Fetching CoinMetrics: {self.asset} [{metrics_str}]")

        all_data = []
        page_url: str | None = (
            f"{COMMUNITY_API_BASE}/timeseries/asset-metrics"
            f"?assets={self.asset}"
            f"&metrics={metrics_str}"
            f"&start_time={start.isoformat()}"
            f"&end_time={end.isoformat()}"
            f"&frequency=1d"
            f"&page_size=10000"
        )

        while page_url:
            try:
                resp = requests.get(page_url, timeout=30)
                resp.raise_for_status()
                body = resp.json()
            except Exception as e:
                logger.warning(f"CoinMetrics API error: {e}")
                break

            rows = body.get("data", [])
            all_data.extend(rows)

            # Handle pagination
            next_url = body.get("next_page_url")
            page_url = next_url if next_url else None

        if not all_data:
            logger.warning("No CoinMetrics data returned")
            return pd.DataFrame()

        df = pd.DataFrame(all_data)
        df["date"] = pd.to_datetime(df["time"], utc=True).dt.tz_localize(None).dt.normalize()
        df = df.set_index("date")

        # Keep only metric columns, convert to numeric
        cols_to_keep = [m for m in self.metrics if m in df.columns]
        df = df[cols_to_keep]
        for col in cols_to_keep:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        # Rename to lowercase
        df.columns = [f"cm_{c.lower()}" for c in df.columns]

        return df.sort_index()
