"""Alternative.me Fear & Greed Index collector."""

from __future__ import annotations

import logging
from datetime import date

import pandas as pd
import requests

from src.data.collectors.base import BaseCollector
from src.utils.config import FGIConfig

logger = logging.getLogger(__name__)


class FearGreedCollector(BaseCollector):
    """Collects Bitcoin Fear & Greed Index from Alternative.me."""

    name = "fgi"

    def __init__(self, config: FGIConfig):
        self.url = config.url
        self.limit = config.limit

    def fetch(self, start: date, end: date) -> pd.DataFrame:
        logger.info("Fetching Fear & Greed Index")
        params = {"limit": self.limit, "format": "json"}
        resp = requests.get(self.url, params=params, timeout=30)
        resp.raise_for_status()
        data = resp.json().get("data", [])

        if not data:
            raise ValueError("No FGI data returned")

        records = []
        for entry in data:
            ts = pd.to_datetime(int(entry["timestamp"]), unit="s").normalize()
            records.append({
                "date": ts,
                "fgi_value": int(entry["value"]),
                "fgi_classification": entry["value_classification"],
            })

        df = pd.DataFrame(records)
        df = df.set_index("date").sort_index()

        # Filter to date range
        start_dt = pd.Timestamp(start)
        end_dt = pd.Timestamp(end)
        df = df[(df.index >= start_dt) & (df.index <= end_dt)]

        return df
