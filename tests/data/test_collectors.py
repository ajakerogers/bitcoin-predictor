"""Tests for data collectors with mocked HTTP responses."""

from datetime import date
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from src.data.collectors.fgi_collector import FearGreedCollector
from src.data.collectors.bgeometrics_collector import BGeometricsCollector
from src.data.collectors.coinmetrics_collector import CoinMetricsCollector
from src.utils.config import FGIConfig, BGeometricsConfig, CoinMetricsConfig


class TestFearGreedCollector:
    def test_fetch_parses_response(self, mock_fgi_response):
        config = FGIConfig()
        collector = FearGreedCollector(config)

        with patch("src.data.collectors.fgi_collector.requests.get") as mock_get:
            mock_resp = MagicMock()
            mock_resp.json.return_value = mock_fgi_response
            mock_resp.raise_for_status = MagicMock()
            mock_get.return_value = mock_resp

            df = collector.fetch(date(2023, 1, 1), date(2023, 1, 31))

        assert isinstance(df, pd.DataFrame)
        assert "fgi_value" in df.columns
        assert "fgi_classification" in df.columns
        assert df.index.name == "date"

    def test_fetch_empty_response(self):
        config = FGIConfig()
        collector = FearGreedCollector(config)

        with patch("src.data.collectors.fgi_collector.requests.get") as mock_get:
            mock_resp = MagicMock()
            mock_resp.json.return_value = {"data": []}
            mock_resp.raise_for_status = MagicMock()
            mock_get.return_value = mock_resp

            with pytest.raises(ValueError, match="No FGI data"):
                collector.fetch(date(2023, 1, 1), date(2023, 1, 31))


class TestBGeometricsCollector:
    def test_fetch_parses_dv_format(self, mock_bgeometrics_response):
        config = BGeometricsConfig(
            base_url="https://bitcoin-data.com/v1",
            endpoints={"mvrv": "mvrv"},
        )
        collector = BGeometricsCollector(config)

        with patch("src.data.collectors.bgeometrics_collector.requests.get") as mock_get:
            mock_resp = MagicMock()
            mock_resp.status_code = 200
            mock_resp.json.return_value = mock_bgeometrics_response
            mock_resp.raise_for_status = MagicMock()
            mock_get.return_value = mock_resp

            df = collector.fetch(date(2023, 1, 1), date(2023, 1, 31))

        assert isinstance(df, pd.DataFrame)
        assert "mvrv" in df.columns

    def test_fetch_handles_404(self):
        config = BGeometricsConfig(
            base_url="https://bitcoin-data.com/v1",
            endpoints={"bad_metric": "nonexistent"},
        )
        collector = BGeometricsCollector(config)

        with patch("src.data.collectors.bgeometrics_collector.requests.get") as mock_get:
            mock_resp = MagicMock()
            mock_resp.status_code = 404
            mock_get.return_value = mock_resp

            df = collector.fetch(date(2023, 1, 1), date(2023, 1, 31))

        assert df.empty


class TestCoinMetricsCollector:
    def test_fetch_parses_response(self):
        config = CoinMetricsConfig(asset="btc", metrics=["TxCnt", "FeeMedUSD"])
        collector = CoinMetricsCollector(config)

        mock_data = {
            "data": [
                {"time": "2023-01-01T00:00:00Z", "TxCnt": "250000", "FeeMedUSD": "1.5"}
                for _ in range(10)
            ]
        }

        with patch("src.data.collectors.coinmetrics_collector.requests.get") as mock_get:
            mock_resp = MagicMock()
            mock_resp.json.return_value = mock_data
            mock_resp.raise_for_status = MagicMock()
            mock_get.return_value = mock_resp

            df = collector.fetch(date(2023, 1, 1), date(2023, 1, 31))

        assert isinstance(df, pd.DataFrame)
        assert "cm_txcnt" in df.columns
        assert "cm_feemedusd" in df.columns
