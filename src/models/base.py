"""Abstract base class for all forecasters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


class BaseForecaster(ABC):
    """All forecasters output (n_samples, 14) arrays of log-return predictions."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique model identifier."""

    @abstractmethod
    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame | None = None) -> None:
        """Train the model.

        Args:
            train_df: Training data with features and targets.
            val_df: Optional validation data for early stopping.
        """

    @abstractmethod
    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Generate point predictions.

        Args:
            df: Input data with features.

        Returns:
            Array of shape (n_samples, 14) with predicted log returns.
        """

    def predict_quantiles(
        self, df: pd.DataFrame, quantiles: list[float] | None = None,
    ) -> dict[float, np.ndarray]:
        """Generate quantile predictions (optional).

        Args:
            df: Input data with features.
            quantiles: List of quantile levels (e.g., [0.1, 0.5, 0.9]).

        Returns:
            Dict mapping quantile → (n_samples, 14) array.
        """
        raise NotImplementedError(f"{self.name} does not support quantile predictions")

    @abstractmethod
    def save(self, path: Path) -> None:
        """Save model artifacts to directory."""

    @abstractmethod
    def load(self, path: Path) -> None:
        """Load model artifacts from directory."""

    def get_params(self) -> dict[str, Any]:
        """Return model parameters for logging."""
        return {}
