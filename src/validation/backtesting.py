"""Forecast-based backtesting with vectorbt."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.utils.config import BacktestingConfig

logger = logging.getLogger(__name__)


@dataclass
class BacktestResult:
    """Summary of backtest performance."""
    total_return: float
    sharpe_ratio: float
    max_drawdown: float
    win_rate: float
    n_trades: int
    equity_curve: pd.Series


class ForecastBacktester:
    """Convert 14-day predictions to long/flat signals and backtest."""

    def __init__(self, config: BacktestingConfig):
        self.config = config

    def generate_signals(
        self, predictions: np.ndarray, dates: pd.DatetimeIndex,
    ) -> pd.Series:
        """Convert 14-day predicted log returns to binary signals.

        Uses weighted average favoring medium/long-term steps (which have
        higher directional accuracy) with minimum holding period.
        """
        n_steps = predictions.shape[1]
        # Weight longer horizons more — they have better directional accuracy
        weights = np.linspace(0.5, 1.5, n_steps)
        weights /= weights.sum()
        weighted_return = (predictions * weights[np.newaxis, :]).sum(axis=1)

        raw_signals = (weighted_return > self.config.signal_threshold).astype(int)

        # Minimum holding period to reduce whipsaw trades
        min_hold = getattr(self.config, "min_hold_days", 7)
        signals = np.zeros_like(raw_signals)
        hold_until = 0
        for i in range(len(raw_signals)):
            if i < hold_until:
                signals[i] = signals[i - 1]  # maintain position
            else:
                signals[i] = raw_signals[i]
                if i > 0 and signals[i] != signals[i - 1]:
                    hold_until = i + min_hold  # lock position for min_hold days

        return pd.Series(signals, index=dates, name="signal")

    def run(
        self,
        predictions: np.ndarray,
        prices: pd.Series,
        dates: pd.DatetimeIndex | None = None,
    ) -> BacktestResult:
        """Run backtest using vectorbt.

        Args:
            predictions: (n, 14) predicted log returns.
            prices: BTC close prices aligned with predictions.
            dates: Date index (uses prices.index if None).
        """
        import vectorbt as vbt

        if dates is None:
            dates = prices.index

        signals = self.generate_signals(predictions, dates)

        # Align signals and prices
        aligned_prices = prices.loc[signals.index]

        # Entry: signal goes from 0 to 1
        entries = (signals == 1) & (signals.shift(1).fillna(0) == 0)
        # Exit: signal goes from 1 to 0
        exits = (signals == 0) & (signals.shift(1).fillna(0) == 1)

        fee_rate = self.config.fees_bps / 10_000

        pf = vbt.Portfolio.from_signals(
            close=aligned_prices,
            entries=entries,
            exits=exits,
            fees=fee_rate,
            sl_stop=self.config.stop_loss_pct / 100,
            tp_stop=self.config.take_profit_pct / 100,
            init_cash=100_000,
            freq="D",
        )

        stats = pf.stats()
        equity = pf.value()

        return BacktestResult(
            total_return=float(stats.get("Total Return [%]", 0)) / 100,
            sharpe_ratio=float(stats.get("Sharpe Ratio", 0)),
            max_drawdown=float(stats.get("Max Drawdown [%]", 0)) / 100,
            win_rate=float(stats.get("Win Rate [%]", 0)) / 100,
            n_trades=int(stats.get("Total Trades", 0)),
            equity_curve=equity,
        )
