"""Stacking meta-learner for combining base model predictions."""

from __future__ import annotations

import json
import logging
import pickle
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from src.utils.config import EnsembleConfig

logger = logging.getLogger(__name__)


class StackingMetaLearner:
    """Ridge regression meta-learner on concatenated base predictions.

    Input: 5 models x 14 steps = 70 features → 14 output steps.
    One Ridge per step for interpretability.
    """

    def __init__(self, config: EnsembleConfig, n_models: int = 5, n_steps: int = 14):
        self.config = config
        self.n_models = n_models
        self.n_steps = n_steps
        self.scalers: list[StandardScaler] = []
        self.regressors: list[Ridge] = []
        self.model_names: list[str] = []

    def fit(
        self,
        oof_predictions: dict[str, np.ndarray],
        y_true: np.ndarray,
    ) -> None:
        """Train meta-learner on out-of-fold predictions.

        Args:
            oof_predictions: {model_name: (n, 14) array} for each base model.
            y_true: (n, 14) actual target values.
        """
        self.model_names = sorted(oof_predictions.keys())

        # Concatenate all base predictions: (n, n_models * 14)
        X = np.concatenate(
            [oof_predictions[name] for name in self.model_names], axis=1
        )

        # Sanitize NaN/inf from base models (e.g. ARIMA overflow)
        X = np.nan_to_num(X, nan=0.0, posinf=1.0, neginf=-1.0)

        logger.info(
            f"Training meta-learner: {X.shape[0]} samples, "
            f"{X.shape[1]} features ({len(self.model_names)} models x {self.n_steps} steps)"
        )

        self.scalers = []
        self.regressors = []

        for step in range(self.n_steps):
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)

            ridge = Ridge(alpha=self.config.ridge_alpha)
            ridge.fit(X_scaled, y_true[:, step])

            self.scalers.append(scaler)
            self.regressors.append(ridge)

        logger.info("Meta-learner training complete")

    def predict(self, base_predictions: dict[str, np.ndarray]) -> np.ndarray:
        """Generate ensemble predictions from fresh base predictions.

        Args:
            base_predictions: {model_name: (n, 14)} from each base model.

        Returns:
            (n, 14) ensemble predictions.
        """
        X = np.concatenate(
            [base_predictions[name] for name in self.model_names], axis=1
        )

        # Sanitize NaN/inf
        X = np.nan_to_num(X, nan=0.0, posinf=1.0, neginf=-1.0)

        n = X.shape[0]
        predictions = np.zeros((n, self.n_steps))

        for step in range(self.n_steps):
            X_scaled = self.scalers[step].transform(X)
            predictions[:, step] = self.regressors[step].predict(X_scaled)

        return predictions

    def get_weights(self) -> dict[str, np.ndarray]:
        """Extract meta-learner weights for interpretability.

        Returns:
            Dict mapping model_name → (n_steps,) array of average absolute weights.
        """
        weights = {}
        for i, name in enumerate(self.model_names):
            # Each model contributes n_steps features (indices i*14 to (i+1)*14)
            start = i * self.n_steps
            end = (i + 1) * self.n_steps

            model_weights = np.zeros(self.n_steps)
            for step in range(self.n_steps):
                coefs = self.regressors[step].coef_
                model_weights[step] = np.mean(np.abs(coefs[start:end]))

            weights[name] = model_weights

        return weights

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        with open(path / "meta_learner.pkl", "wb") as f:
            pickle.dump({
                "scalers": self.scalers,
                "regressors": self.regressors,
                "model_names": self.model_names,
            }, f)

    def load(self, path: Path) -> None:
        with open(path / "meta_learner.pkl", "rb") as f:
            data = pickle.load(f)
            self.scalers = data["scalers"]
            self.regressors = data["regressors"]
            self.model_names = data["model_names"]
