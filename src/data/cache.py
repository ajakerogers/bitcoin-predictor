"""Parquet-based caching with TTL for data collectors."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


class ParquetCache:
    """Simple parquet cache with time-based invalidation."""

    def __init__(self, cache_dir: str | Path, ttl_hours: int = 24):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.ttl = timedelta(hours=ttl_hours)

    def _path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.parquet"

    def is_valid(self, key: str) -> bool:
        """Check if cached file exists and is within TTL."""
        path = self._path(key)
        if not path.exists():
            return False
        mtime = datetime.fromtimestamp(path.stat().st_mtime)
        return (datetime.now() - mtime) < self.ttl

    def read(self, key: str) -> pd.DataFrame | None:
        """Read cached dataframe if valid, else None."""
        if not self.is_valid(key):
            return None
        path = self._path(key)
        logger.info(f"Cache hit: {key}")
        return pd.read_parquet(path)

    def write(self, key: str, df: pd.DataFrame) -> None:
        """Write dataframe to cache."""
        path = self._path(key)
        df.to_parquet(path, index=True)
        logger.info(f"Cached: {key} ({len(df)} rows)")

    def invalidate(self, key: str) -> None:
        """Remove cached file."""
        path = self._path(key)
        if path.exists():
            path.unlink()
            logger.info(f"Invalidated: {key}")
