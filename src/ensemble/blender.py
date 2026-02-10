"""Ensemble blender: OOF prediction generation + meta-learner training."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.ensemble.stacking import StackingMetaLearner
from src.models.base import BaseForecaster
from src.utils.config import Settings
from src.validation.walk_forward import PurgedWalkForwardCV

logger = logging.getLogger(__name__)


class EnsembleBlender:
    """Generate out-of-fold predictions and train stacking meta-learner."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.cv = PurgedWalkForwardCV(settings.validation.walk_forward)
        self.meta_learner = StackingMetaLearner(
            settings.ensemble,
            n_steps=settings.features.target.horizon,
        )

    def generate_oof_predictions(
        self,
        models: dict[str, BaseForecaster],
        df: pd.DataFrame,
        target_cols: list[str],
    ) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
        """Generate out-of-fold predictions for all base models.

        Args:
            models: {name: forecaster} dict.
            df: Full featured DataFrame.
            target_cols: List of target column names.

        Returns:
            Tuple of (oof_predictions dict, y_true array, oof_indices array).
        """
        splits = self.cv.split(df)

        # Initialize storage
        oof_preds: dict[str, list[np.ndarray]] = {name: [] for name in models}
        all_true: list[np.ndarray] = []
        all_indices: list[np.ndarray] = []

        for split in splits:
            train, val = self.cv.get_train_val(df, split)
            val_clean = val.dropna(subset=target_cols)
            if len(val_clean) == 0:
                continue

            y_true = val_clean[target_cols].values
            all_true.append(y_true)
            all_indices.append(np.arange(len(val_clean)))

            for name, model in models.items():
                logger.info(f"[Fold {split.fold}] Training {name}...")
                model.fit(train, val)
                preds = model.predict(val_clean)
                oof_preds[name].append(preds)

        # Concatenate across folds
        oof_predictions = {
            name: np.concatenate(preds_list)
            for name, preds_list in oof_preds.items()
        }
        y_true = np.concatenate(all_true)
        indices = np.concatenate(all_indices)

        logger.info(
            f"OOF predictions: {y_true.shape[0]} samples, "
            f"{len(models)} models"
        )

        return oof_predictions, y_true, indices

    def fit(
        self,
        models: dict[str, BaseForecaster],
        df: pd.DataFrame,
        target_cols: list[str],
    ) -> dict[str, np.ndarray]:
        """Full ensemble training: generate OOF preds + train meta-learner.

        Returns:
            OOF predictions dict for analysis.
        """
        oof_preds, y_true, _ = self.generate_oof_predictions(models, df, target_cols)
        self.meta_learner.fit(oof_preds, y_true)
        return oof_preds

    def predict(
        self, models: dict[str, BaseForecaster], df: pd.DataFrame,
    ) -> np.ndarray:
        """Generate ensemble prediction from fresh base predictions."""
        base_preds = {}
        for name, model in models.items():
            base_preds[name] = model.predict(df)
        return self.meta_learner.predict(base_preds)

    def save(self, path: Path) -> None:
        self.meta_learner.save(path / "meta_learner")

    def load(self, path: Path) -> None:
        self.meta_learner.load(path / "meta_learner")
