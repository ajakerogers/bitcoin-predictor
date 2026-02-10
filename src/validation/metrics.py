"""Forecast evaluation metrics."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class ForecastMetrics:
    """Compute per-step and aggregate forecast metrics."""

    @staticmethod
    def mae_per_step(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        """MAE for each forecast step. Shape: (14,)."""
        return np.mean(np.abs(y_true - y_pred), axis=0)

    @staticmethod
    def rmse_per_step(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        """RMSE for each forecast step. Shape: (14,)."""
        return np.sqrt(np.mean((y_true - y_pred) ** 2, axis=0))

    @staticmethod
    def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        """Directional accuracy (% correct sign) per step. Shape: (14,)."""
        correct = np.sign(y_true) == np.sign(y_pred)
        return np.mean(correct, axis=0)

    @staticmethod
    def interval_coverage(
        y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray,
    ) -> np.ndarray:
        """Fraction of true values within prediction intervals, per step."""
        covered = (y_true >= lower) & (y_true <= upper)
        return np.mean(covered, axis=0)

    @classmethod
    def compute_all(
        cls,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        lower: np.ndarray | None = None,
        upper: np.ndarray | None = None,
    ) -> pd.DataFrame:
        """Compute all metrics and return as a tidy DataFrame.

        Args:
            y_true: (n, 14) actual values
            y_pred: (n, 14) predictions
            lower: (n, 14) optional lower bounds
            upper: (n, 14) optional upper bounds

        Returns:
            DataFrame with columns: step, mae, rmse, directional_accuracy, [coverage]
        """
        n_steps = y_true.shape[1]
        results = {
            "step": list(range(1, n_steps + 1)),
            "mae": cls.mae_per_step(y_true, y_pred).tolist(),
            "rmse": cls.rmse_per_step(y_true, y_pred).tolist(),
            "directional_accuracy": cls.directional_accuracy(y_true, y_pred).tolist(),
        }

        if lower is not None and upper is not None:
            results["interval_coverage"] = cls.interval_coverage(
                y_true, lower, upper
            ).tolist()

        df = pd.DataFrame(results)

        # Add summary row
        summary = df.drop(columns="step").mean()
        summary["step"] = "mean"
        summary_df = pd.DataFrame([summary])
        df = pd.concat([df, summary_df], ignore_index=True)

        return df
