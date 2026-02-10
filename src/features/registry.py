"""Central feature builder registry."""

from __future__ import annotations

import logging

import pandas as pd

from src.features.macro import MacroFeatureBuilder
from src.features.onchain import OnchainFeatureBuilder
from src.features.sentiment import SentimentFeatureBuilder
from src.features.target import TargetBuilder
from src.features.technical import TechnicalFeatureBuilder
from src.utils.config import Settings

logger = logging.getLogger(__name__)


class FeatureRegistry:
    """Registers and runs all feature builders in order."""

    def __init__(self, settings: Settings):
        feat = settings.features
        self.builders = [
            ("technical", TechnicalFeatureBuilder(feat.technical)),
            ("sentiment", SentimentFeatureBuilder(feat.sentiment)),
            ("onchain", OnchainFeatureBuilder(feat.onchain)),
            ("macro", MacroFeatureBuilder(feat.macro)),
            ("target", TargetBuilder(feat.target)),
        ]

    def build_all(self, df: pd.DataFrame) -> pd.DataFrame:
        """Run all feature builders in sequence.

        Args:
            df: Raw merged data with BTC OHLCV + auxiliary columns.

        Returns:
            DataFrame with all features and targets added.
        """
        result = df.copy()
        initial_cols = len(result.columns)

        for name, builder in self.builders:
            before = len(result.columns)
            result = builder.build(result)
            added = len(result.columns) - before
            logger.info(f"[{name}] added {added} columns")

        total_added = len(result.columns) - initial_cols
        logger.info(
            f"Feature engineering complete: {initial_cols} → {len(result.columns)} columns "
            f"(+{total_added})"
        )
        return result

    def get_feature_columns(self, df: pd.DataFrame) -> list[str]:
        """Return list of feature columns (excludes targets and raw OHLCV)."""
        target_cols = [c for c in df.columns if c.startswith("target_t+")]
        raw_cols = ["btc_open", "btc_high", "btc_low", "btc_close", "btc_volume"]
        meta_cols = ["fgi_classification"]
        exclude = set(target_cols + raw_cols + meta_cols)
        return [c for c in df.columns if c not in exclude]

    def get_target_columns(self, df: pd.DataFrame) -> list[str]:
        """Return sorted list of target columns."""
        cols = [c for c in df.columns if c.startswith("target_t+")]
        return sorted(cols, key=lambda c: int(c.split("+")[1]))
