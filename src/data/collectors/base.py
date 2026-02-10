"""Abstract base class for data collectors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import date

import pandas as pd


class BaseCollector(ABC):
    """All collectors return a DatetimeIndex-ed DataFrame."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique identifier for caching."""

    @abstractmethod
    def fetch(self, start: date, end: date) -> pd.DataFrame:
        """Fetch data for the given date range.

        Returns:
            DataFrame with DatetimeIndex (daily), columns specific to source.
        """
