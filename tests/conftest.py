"""Shared test fixtures: synthetic BTC data, mock API responses."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def synthetic_btc_data() -> pd.DataFrame:
    """Generate synthetic BTC-like OHLCV data for testing."""
    np.random.seed(42)
    n_days = 500
    dates = pd.date_range("2020-01-01", periods=n_days, freq="D")

    # Random walk price
    returns = np.random.normal(0.001, 0.03, n_days)
    close = 10000 * np.exp(np.cumsum(returns))

    df = pd.DataFrame({
        "btc_open": close * (1 + np.random.normal(0, 0.005, n_days)),
        "btc_high": close * (1 + np.abs(np.random.normal(0, 0.02, n_days))),
        "btc_low": close * (1 - np.abs(np.random.normal(0, 0.02, n_days))),
        "btc_close": close,
        "btc_volume": np.random.lognormal(20, 1, n_days),
        "vix_close": 20 + np.random.normal(0, 5, n_days),
        "dxy_close": 100 + np.random.normal(0, 2, n_days),
        "sp500_close": 3500 + np.cumsum(np.random.normal(1, 20, n_days)),
        "gold_close": 1800 + np.cumsum(np.random.normal(0, 10, n_days)),
        "fgi_value": np.random.randint(10, 90, n_days).astype(float),
        "mvrv": 1.5 + np.random.normal(0, 0.5, n_days),
        "sopr": 1.0 + np.random.normal(0, 0.05, n_days),
        "cm_txcnt": np.random.lognormal(12, 0.5, n_days),
        "cm_femedusd": np.random.lognormal(1, 1, n_days),
    }, index=dates)
    df.index.name = "date"
    return df


@pytest.fixture
def featured_btc_data(synthetic_btc_data):
    """Synthetic BTC data with features and targets applied."""
    from src.utils.config import load_settings
    from src.features.registry import FeatureRegistry

    settings = load_settings()
    registry = FeatureRegistry(settings)
    return registry.build_all(synthetic_btc_data)


@pytest.fixture
def mock_fgi_response():
    """Mock Alternative.me FGI API response."""
    import time
    base_ts = int(time.mktime(date(2023, 1, 1).timetuple()))
    return {
        "data": [
            {
                "value": str(np.random.randint(10, 90)),
                "value_classification": "Fear",
                "timestamp": str(base_ts + i * 86400),
            }
            for i in range(30)
        ]
    }


@pytest.fixture
def mock_bgeometrics_response():
    """Mock BGeometrics API response."""
    return [
        {"d": f"2023-01-{i+1:02d}", "v": str(1.5 + np.random.normal(0, 0.3))}
        for i in range(30)
    ]
