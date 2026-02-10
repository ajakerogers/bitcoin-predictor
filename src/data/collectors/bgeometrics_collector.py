"""BGeometrics on-chain data collector."""

from __future__ import annotations

import logging
from datetime import date

import pandas as pd
import requests

from src.data.collectors.base import BaseCollector
from src.utils.config import BGeometricsConfig

logger = logging.getLogger(__name__)


class BGeometricsCollector(BaseCollector):
    """Collects on-chain metrics from bitcoin-data.com (BGeometrics)."""

    name = "bgeometrics"

    def __init__(self, config: BGeometricsConfig):
        self.base_url = config.base_url
        self.endpoints = config.endpoints

    def _fetch_endpoint(self, metric_name: str, endpoint: str) -> pd.DataFrame | None:
        """Fetch a single endpoint, returning None on failure."""
        url = f"{self.base_url}/{endpoint}"
        logger.info(f"Fetching BGeometrics: {url}")
        try:
            resp = requests.get(url, timeout=30)
            if resp.status_code == 404:
                logger.warning(f"BGeometrics endpoint not found: {endpoint}")
                return None
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:
            logger.warning(f"Failed to fetch {endpoint}: {e}")
            return None

        if not data:
            return None

        # BGeometrics returns list of dicts with 'd' (date) and 'v' (value)
        # or similar structures — handle common formats
        if isinstance(data, list):
            if isinstance(data[0], dict):
                # Try common key patterns
                if "d" in data[0] and "v" in data[0]:
                    df = pd.DataFrame(data)
                    df["date"] = pd.to_datetime(df["d"], format="mixed", utc=True)
                    df[metric_name] = pd.to_numeric(df["v"], errors="coerce")
                    df = df[["date", metric_name]].set_index("date")
                    df.index = df.index.tz_localize(None).normalize()
                elif "date" in data[0] and "value" in data[0]:
                    df = pd.DataFrame(data)
                    df["date"] = pd.to_datetime(df["date"], format="mixed", utc=True)
                    df[metric_name] = pd.to_numeric(df["value"], errors="coerce")
                    df = df[["date", metric_name]].set_index("date")
                    df.index = df.index.tz_localize(None).normalize()
                elif "t" in data[0]:
                    # Timestamp-based
                    df = pd.DataFrame(data)
                    df["date"] = pd.to_datetime(df["t"], unit="s")
                    val_col = [c for c in df.columns if c not in ("t", "date")][0]
                    df[metric_name] = pd.to_numeric(df[val_col], errors="coerce")
                    df = df[["date", metric_name]].set_index("date")
                    df.index = df.index.normalize()
                else:
                    # Try first two columns as date/value
                    df = pd.DataFrame(data)
                    cols = list(df.columns)
                    df["date"] = pd.to_datetime(df[cols[0]], format="mixed", utc=True)
                    df[metric_name] = pd.to_numeric(df[cols[1]], errors="coerce")
                    df = df[["date", metric_name]].set_index("date")
                    df.index = df.index.tz_localize(None).normalize()
            else:
                logger.warning(f"Unexpected data format for {endpoint}")
                return None
        else:
            logger.warning(f"Unexpected response type for {endpoint}: {type(data)}")
            return None

        return df.sort_index()

    def fetch(self, start: date, end: date) -> pd.DataFrame:
        dfs = []
        for metric_name, endpoint in self.endpoints.items():
            df = self._fetch_endpoint(metric_name, endpoint)
            if df is not None and not df.empty:
                dfs.append(df)

        if not dfs:
            logger.warning("No BGeometrics data collected — returning empty DataFrame")
            return pd.DataFrame()

        # Merge all metrics on date
        result = dfs[0]
        for df in dfs[1:]:
            result = result.join(df, how="outer")

        result.index.name = "date"

        # Filter to date range
        start_dt = pd.Timestamp(start)
        end_dt = pd.Timestamp(end)
        result = result[(result.index >= start_dt) & (result.index <= end_dt)]

        return result
