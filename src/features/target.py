"""Target variable construction: 14-step forward cumulative log returns."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.utils.config import TargetConfig

logger = logging.getLogger(__name__)


class TargetBuilder:
    """Builds multi-step forecast targets (cumulative log returns)."""

    def __init__(self, config: TargetConfig):
        self.config = config

    def build(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add target_t+1 ... target_t+H columns.

        Each target_t+k = log(close[t+k] / close[t]), the cumulative log return
        from the current close to k days ahead.
        """
        result = df.copy()
        close = result["btc_close"]

        for step in range(1, self.config.horizon + 1):
            future_close = close.shift(-step)
            result[f"target_t+{step}"] = np.log(future_close / close)

        n_targets = self.config.horizon
        n_valid = result[[f"target_t+{s}" for s in range(1, n_targets + 1)]].dropna().shape[0]
        logger.info(f"Built {n_targets} target columns ({n_valid} complete rows)")
        return result
