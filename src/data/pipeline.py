"""Data pipeline orchestrator: fetch → cache → align → merge."""

from __future__ import annotations

import logging
from datetime import date
from pathlib import Path

import pandas as pd

from src.data.alignment import align_to_btc_clock
from src.data.cache import ParquetCache
from src.data.collectors.bgeometrics_collector import BGeometricsCollector
from src.data.collectors.coinmetrics_collector import CoinMetricsCollector
from src.data.collectors.fgi_collector import FearGreedCollector
from src.data.collectors.yfinance_collector import YFinanceCollector
from src.utils.config import Settings

logger = logging.getLogger(__name__)


class DataPipeline:
    """Orchestrates data collection, caching, alignment, and merging."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.cache = ParquetCache(
            cache_dir=settings.data.cache_dir,
            ttl_hours=settings.data.cache_ttl_hours,
        )
        self.collectors = {
            "yfinance": YFinanceCollector(settings.data.yfinance),
            "fgi": FearGreedCollector(settings.data.fgi),
            "bgeometrics": BGeometricsCollector(settings.data.bgeometrics),
            "coinmetrics": CoinMetricsCollector(settings.data.coinmetrics),
        }

    def _fetch_with_cache(
        self, collector_name: str, start: date, end: date, force: bool = False,
    ) -> pd.DataFrame:
        """Fetch data from collector, using cache when available."""
        cache_key = f"{collector_name}_{start}_{end}"

        if not force:
            cached = self.cache.read(cache_key)
            if cached is not None:
                return cached

        collector = self.collectors[collector_name]
        try:
            df = collector.fetch(start, end)
            if not df.empty:
                self.cache.write(cache_key, df)
            return df
        except Exception as e:
            logger.error(f"Failed to fetch {collector_name}: {e}")
            # Try to use stale cache
            cached = self.cache.read(cache_key)
            if cached is not None:
                logger.warning(f"Using stale cache for {collector_name}")
                return cached
            return pd.DataFrame()

    def run(
        self,
        start: date | None = None,
        end: date | None = None,
        force: bool = False,
    ) -> pd.DataFrame:
        """Run the full data pipeline.

        Args:
            start: Start date (default: from config).
            end: End date (default: today).
            force: Force re-fetch even if cached.

        Returns:
            Merged, aligned DataFrame.
        """
        if start is None:
            start = date.fromisoformat(self.settings.data.start_date)
        if end is None:
            end = date.today()

        logger.info(f"Running data pipeline: {start} → {end}")

        # Fetch all sources
        btc_df = self._fetch_with_cache("yfinance", start, end, force)
        if btc_df.empty:
            raise ValueError("BTC-USD data is required but was empty")

        fgi_df = self._fetch_with_cache("fgi", start, end, force)
        bgeom_df = self._fetch_with_cache("bgeometrics", start, end, force)
        cm_df = self._fetch_with_cache("coinmetrics", start, end, force)

        # Align all sources to BTC-USD clock
        merged = align_to_btc_clock(btc_df, fgi_df, bgeom_df, cm_df)

        # Forward-fill remaining gaps (max 7 days)
        merged = merged.ffill(limit=7)

        # Save processed output
        processed_dir = Path(self.settings.data.processed_dir)
        processed_dir.mkdir(parents=True, exist_ok=True)
        output_path = processed_dir / "merged_data.parquet"
        merged.to_parquet(output_path)
        logger.info(f"Saved merged data: {output_path} ({len(merged)} rows)")

        return merged
