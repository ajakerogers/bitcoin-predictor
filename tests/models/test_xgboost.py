"""Smoke tests for XGBoost forecaster."""

import numpy as np
import pytest

from src.models.xgboost_model import XGBoostForecaster
from src.utils.config import XGBoostConfig, XGBoostHPOConfig


class TestXGBoostForecaster:
    @pytest.fixture
    def config(self):
        return XGBoostConfig(
            n_steps=14,
            hpo=XGBoostHPOConfig(n_trials=2, optimize_step=7, timeout=60),
            fixed_params={"objective": "reg:squarederror", "n_estimators": 10, "verbosity": 0},
            search_space={
                "max_depth": [2, 4],
                "learning_rate": [0.01, 0.1],
                "n_estimators": [10, 50],
                "subsample": [0.8, 1.0],
                "colsample_bytree": [0.8, 1.0],
                "min_child_weight": [1, 3],
                "reg_alpha": [0.0, 1.0],
                "reg_lambda": [0.0, 1.0],
            },
        )

    def test_fit_predict_shape(self, featured_btc_data, config):
        from src.features.registry import FeatureRegistry
        from src.utils.config import load_settings

        settings = load_settings()
        registry = FeatureRegistry(settings)
        feature_cols = registry.get_feature_columns(featured_btc_data)
        target_cols = registry.get_target_columns(featured_btc_data)

        model = XGBoostForecaster(config, feature_cols=feature_cols)

        # Split into train/val
        clean = featured_btc_data.dropna(subset=target_cols + feature_cols)
        split = int(len(clean) * 0.8)
        train = clean.iloc[:split]
        val = clean.iloc[split:]

        model.fit(train, val)
        preds = model.predict(val)

        assert preds.shape == (len(val), 14)
        assert not np.isnan(preds).any()

    def test_save_load(self, featured_btc_data, config, tmp_path):
        from src.features.registry import FeatureRegistry
        from src.utils.config import load_settings

        settings = load_settings()
        registry = FeatureRegistry(settings)
        feature_cols = registry.get_feature_columns(featured_btc_data)
        target_cols = registry.get_target_columns(featured_btc_data)

        model = XGBoostForecaster(config, feature_cols=feature_cols)
        clean = featured_btc_data.dropna(subset=target_cols + feature_cols)
        model.fit(clean)

        # Save
        model.save(tmp_path / "xgb_test")

        # Load
        model2 = XGBoostForecaster(config)
        model2.load(tmp_path / "xgb_test")

        # Predictions should match
        preds1 = model.predict(clean.iloc[:10])
        preds2 = model2.predict(clean.iloc[:10])
        np.testing.assert_array_almost_equal(preds1, preds2)
