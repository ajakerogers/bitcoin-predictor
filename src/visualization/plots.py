"""Visualization: forecast plots, intervals, SHAP, backtest equity curve."""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def plot_forecast(
    actual: pd.Series,
    predicted: np.ndarray,
    lower: np.ndarray | None = None,
    upper: np.ndarray | None = None,
    title: str = "14-Day BTC Price Forecast",
    save_path: Path | None = None,
) -> None:
    """Plot forecast trajectory with optional confidence bands.

    Args:
        actual: Actual BTC close prices (for context).
        predicted: (14,) predicted log returns from last actual date.
        lower: (14,) lower bound log returns.
        upper: (14,) upper bound log returns.
        title: Plot title.
        save_path: Optional path to save figure.
    """
    fig, ax = plt.subplots(figsize=(14, 7))

    # Plot recent history (last 60 days)
    history = actual.iloc[-60:]
    ax.plot(history.index, history.values, "b-", linewidth=1.5, label="Actual")

    # Generate forecast dates
    last_date = actual.index[-1]
    forecast_dates = pd.date_range(last_date, periods=15, freq="D")[1:]
    last_price = actual.iloc[-1]

    # Convert log returns to prices
    forecast_prices = last_price * np.exp(predicted)
    ax.plot(forecast_dates, forecast_prices, "r--", linewidth=2, label="Forecast")

    if lower is not None and upper is not None:
        lower_prices = last_price * np.exp(lower)
        upper_prices = last_price * np.exp(upper)
        ax.fill_between(
            forecast_dates, lower_prices, upper_prices,
            alpha=0.2, color="red", label="90% CI",
        )

    ax.set_title(title, fontsize=14)
    ax.set_xlabel("Date")
    ax.set_ylabel("BTC Price (USD)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved forecast plot: {save_path}")
    plt.close(fig)


def plot_metrics_comparison(
    metrics: dict[str, pd.DataFrame],
    metric_name: str = "mae",
    title: str = "Model Comparison",
    save_path: Path | None = None,
) -> None:
    """Plot per-step metric comparison across models."""
    fig, ax = plt.subplots(figsize=(12, 6))

    for model_name, df in metrics.items():
        step_data = df[df["step"] != "mean"]
        ax.plot(
            step_data["step"].astype(int),
            step_data[metric_name],
            marker="o",
            label=model_name,
        )

    ax.set_title(f"{title} — {metric_name.upper()} per Forecast Step", fontsize=14)
    ax.set_xlabel("Forecast Step (days)")
    ax.set_ylabel(metric_name.upper())
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_shap_importance(
    shap_values: np.ndarray,
    feature_names: list[str],
    top_n: int = 20,
    title: str = "SHAP Feature Importance",
    save_path: Path | None = None,
) -> None:
    """Plot SHAP feature importance waterfall."""
    mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
    indices = np.argsort(mean_abs_shap)[-top_n:]

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(
        range(len(indices)),
        mean_abs_shap[indices],
        color="steelblue",
    )
    ax.set_yticks(range(len(indices)))
    ax.set_yticklabels([feature_names[i] for i in indices])
    ax.set_title(title, fontsize=14)
    ax.set_xlabel("Mean |SHAP value|")
    ax.grid(True, axis="x", alpha=0.3)

    plt.tight_layout()
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_equity_curve(
    equity: pd.Series,
    title: str = "Backtest Equity Curve",
    save_path: Path | None = None,
) -> None:
    """Plot backtest equity curve."""
    fig, ax = plt.subplots(figsize=(14, 6))

    ax.plot(equity.index, equity.values, "g-", linewidth=1.5)
    ax.axhline(y=equity.iloc[0], color="gray", linestyle="--", alpha=0.5)

    ax.set_title(title, fontsize=14)
    ax.set_xlabel("Date")
    ax.set_ylabel("Portfolio Value (USD)")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
