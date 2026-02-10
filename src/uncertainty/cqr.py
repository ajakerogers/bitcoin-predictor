"""Conformalized Quantile Regression via MAPIE."""

from __future__ import annotations

import logging
import pickle
from pathlib import Path

import numpy as np

from src.utils.config import CQRConfig

logger = logging.getLogger(__name__)


class CQRWrapper:
    """Compute conformity scores on calibration set for prediction intervals.

    Uses the simple split-conformal approach:
    1. Compute residuals on calibration set
    2. Take the (1-alpha) quantile of |residuals| per step
    3. Add/subtract from point predictions for intervals
    """

    def __init__(self, config: CQRConfig):
        self.config = config
        self.conformity_scores: np.ndarray | None = None  # (14,)

    def calibrate(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
    ) -> None:
        """Compute conformity scores from calibration data.

        Args:
            y_true: (n_cal, 14) true values.
            y_pred: (n_cal, 14) predicted values.
        """
        residuals = np.abs(y_true - y_pred)
        quantile = 1 - self.config.alpha
        self.conformity_scores = np.quantile(residuals, quantile, axis=0)  # (14,)

        logger.info(
            f"CQR calibrated: {len(y_true)} samples, "
            f"target coverage={1 - self.config.alpha:.0%}, "
            f"avg conformity score={self.conformity_scores.mean():.6f}"
        )

    def predict_intervals(
        self, y_pred: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Generate prediction intervals from point predictions.

        Args:
            y_pred: (n, 14) point predictions.

        Returns:
            Tuple of (lower, upper), each (n, 14).
        """
        if self.conformity_scores is None:
            raise RuntimeError("CQR not calibrated — call calibrate() first")

        lower = y_pred - self.conformity_scores
        upper = y_pred + self.conformity_scores
        return lower, upper

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        with open(path / "cqr.pkl", "wb") as f:
            pickle.dump({"conformity_scores": self.conformity_scores}, f)

    def load(self, path: Path) -> None:
        with open(path / "cqr.pkl", "rb") as f:
            data = pickle.load(f)
            self.conformity_scores = data["conformity_scores"]
