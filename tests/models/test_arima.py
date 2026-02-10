"""Smoke tests for ARIMA forecaster."""

import numpy as np
import pytest

from src.models.arima_model import ARIMAForecaster
from src.utils.config import ARIMAConfig


class TestARIMAForecaster:
    @pytest.fixture
    def config(self):
        return ARIMAConfig(
            order=[1, 1, 1],
            seasonal_order=[0, 0, 0, 7],
            exog_cols=[],
            trend="c",
        )

    def test_fit_predict_shape(self, synthetic_btc_data, config):
        model = ARIMAForecaster(config)
        train = synthetic_btc_data.iloc[:400]
        val = synthetic_btc_data.iloc[400:410]

        model.fit(train)
        preds = model.predict(val)

        assert preds.shape == (len(val), 14)

    def test_predictions_are_reasonable(self, synthetic_btc_data, config):
        model = ARIMAForecaster(config)
        train = synthetic_btc_data.iloc[:400]
        model.fit(train)

        val = synthetic_btc_data.iloc[400:405]
        preds = model.predict(val)

        # Log returns should be small (not wildly off)
        assert np.abs(preds).max() < 1.0, "Predictions seem unreasonably large"
