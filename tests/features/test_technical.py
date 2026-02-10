"""Tests for technical feature engineering."""

import numpy as np
import pandas as pd
import pytest

from src.features.technical import TechnicalFeatureBuilder
from src.features.registry import FeatureRegistry
from src.utils.config import TechnicalConfig, load_settings


class TestTechnicalFeatureBuilder:
    def test_builds_expected_columns(self, synthetic_btc_data):
        config = TechnicalConfig()
        builder = TechnicalFeatureBuilder(config)
        result = builder.build(synthetic_btc_data)

        expected_cols = [
            "macd", "macd_hist", "macd_signal",
            "rsi",
            "bb_lower", "bb_mid", "bb_upper", "bb_bandwidth", "bb_pct",
            "atr", "obv",
            "ema_9", "ema_21", "ema_50",
            "stoch_k", "stoch_d",
            "log_return_1d", "log_return_7d", "log_return_14d", "log_return_28d",
            "realized_vol",
            "momentum_7d", "momentum_14d", "momentum_28d",
        ]
        for col in expected_cols:
            assert col in result.columns, f"Missing column: {col}"

    def test_no_future_leakage(self, synthetic_btc_data):
        config = TechnicalConfig()
        builder = TechnicalFeatureBuilder(config)
        result = builder.build(synthetic_btc_data)

        # Technical indicators should only use past data.
        # Verify by checking that adding a future row doesn't change past values.
        subset = synthetic_btc_data.iloc[:100]
        result_subset = builder.build(subset)

        # RSI at row 50 should be the same in both
        if not np.isnan(result["rsi"].iloc[50]) and not np.isnan(result_subset["rsi"].iloc[50]):
            assert abs(result["rsi"].iloc[50] - result_subset["rsi"].iloc[50]) < 1e-10

    def test_output_has_no_inf(self, synthetic_btc_data):
        config = TechnicalConfig()
        builder = TechnicalFeatureBuilder(config)
        result = builder.build(synthetic_btc_data)

        numeric_cols = result.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            assert not np.isinf(result[col]).any(), f"Inf values in {col}"


class TestFeatureRegistry:
    def test_build_all_adds_columns(self, synthetic_btc_data):
        settings = load_settings()
        registry = FeatureRegistry(settings)
        result = registry.build_all(synthetic_btc_data)

        assert len(result.columns) > len(synthetic_btc_data.columns)

        # Should have targets
        target_cols = registry.get_target_columns(result)
        assert len(target_cols) == 14
        assert target_cols[0] == "target_t+1"
        assert target_cols[-1] == "target_t+14"

    def test_feature_columns_exclude_targets(self, synthetic_btc_data):
        settings = load_settings()
        registry = FeatureRegistry(settings)
        result = registry.build_all(synthetic_btc_data)

        feature_cols = registry.get_feature_columns(result)
        for col in feature_cols:
            assert not col.startswith("target_t+")
