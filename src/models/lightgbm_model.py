"""LightGBM direct multi-output forecaster with Optuna HPO."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.models.base import BaseForecaster
from src.utils.config import LightGBMConfig

logger = logging.getLogger(__name__)


class LightGBMForecaster(BaseForecaster):
    """14 separate LGBMRegressors (direct multi-output strategy)."""

    name = "lightgbm"

    def __init__(self, config: LightGBMConfig, feature_cols: list[str] | None = None):
        self.config = config
        self.feature_cols = feature_cols
        self.models: list[lgb.LGBMRegressor | None] = [None] * config.n_steps
        self.best_params: dict | None = None

    def _get_features(self, df: pd.DataFrame) -> np.ndarray:
        if self.feature_cols is None:
            raise ValueError("feature_cols must be set before prediction")
        return df[self.feature_cols].values

    def _optimize(
        self, X_train: np.ndarray, y_train: np.ndarray,
        X_val: np.ndarray, y_val: np.ndarray,
    ) -> dict:
        """Run Optuna HPO."""
        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        cfg = self.config.hpo

        def objective(trial: optuna.Trial) -> float:
            params = {
                "num_leaves": trial.suggest_int("num_leaves", 15, 127),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "n_estimators": trial.suggest_int("n_estimators", 100, 1000),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
                "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 10.0),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.0, 10.0),
            }

            step_idx = cfg.optimize_step - 1
            model = lgb.LGBMRegressor(**params, verbose=-1)
            model.fit(X_train, y_train[:, step_idx])
            preds = model.predict(X_val)
            return float(np.mean(np.abs(preds - y_val[:, step_idx])))

        study = optuna.create_study(direction="minimize")
        study.optimize(objective, n_trials=cfg.n_trials, timeout=cfg.timeout)

        logger.info(f"LightGBM Optuna best MAE: {study.best_value:.6f} (step {cfg.optimize_step})")
        return study.best_params

    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame | None = None) -> None:
        if self.feature_cols is None:
            target_cols = [c for c in train_df.columns if c.startswith("target_t+")]
            raw_cols = ["btc_open", "btc_high", "btc_low", "btc_close", "btc_volume"]
            meta_cols = ["fgi_classification"]
            exclude = set(target_cols + raw_cols + meta_cols)
            self.feature_cols = [c for c in train_df.columns if c not in exclude]

        target_cols = [f"target_t+{s}" for s in range(1, self.config.n_steps + 1)]
        train_valid = train_df.dropna(subset=target_cols + self.feature_cols)
        X_train = train_valid[self.feature_cols].values
        y_train = train_valid[target_cols].values

        logger.info(f"LightGBM training: {X_train.shape[0]} samples, {X_train.shape[1]} features")

        if val_df is not None and len(val_df) > 0:
            val_valid = val_df.dropna(subset=target_cols + self.feature_cols)
            X_val = val_valid[self.feature_cols].values
            y_val = val_valid[target_cols].values
            if len(X_val) > 0:
                logger.info("Running Optuna HPO...")
                self.best_params = self._optimize(X_train, y_train, X_val, y_val)
            else:
                self.best_params = {}
        else:
            self.best_params = {}

        params = {**self.best_params}
        for step in range(self.config.n_steps):
            model = lgb.LGBMRegressor(**params, verbose=-1)
            model.fit(X_train, y_train[:, step])
            self.models[step] = model
            logger.info(f"  Trained step {step + 1}/{self.config.n_steps}")

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X = self._get_features(df)
        predictions = np.zeros((len(X), self.config.n_steps))
        for step, model in enumerate(self.models):
            if model is None:
                raise RuntimeError(f"Model for step {step + 1} not fitted")
            predictions[:, step] = model.predict(X)
        return np.clip(predictions, -0.3, 0.3)

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        for step, model in enumerate(self.models):
            if model is not None:
                model.booster_.save_model(str(path / f"lgb_step_{step + 1}.txt"))
        with open(path / "lgb_meta.json", "w") as f:
            json.dump({"feature_cols": self.feature_cols, "best_params": self.best_params}, f)

    def load(self, path: Path) -> None:
        with open(path / "lgb_meta.json") as f:
            meta = json.load(f)
        self.feature_cols = meta["feature_cols"]
        self.best_params = meta["best_params"]
        for step in range(self.config.n_steps):
            model_path = path / f"lgb_step_{step + 1}.txt"
            if model_path.exists():
                booster = lgb.Booster(model_file=str(model_path))
                model = lgb.LGBMRegressor()
                model._Booster = booster
                model.fitted_ = True
                self.models[step] = model
