"""XGBoost direct multi-output forecaster with Optuna HPO and SHAP."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from src.models.base import BaseForecaster
from src.utils.config import XGBoostConfig

logger = logging.getLogger(__name__)


class XGBoostForecaster(BaseForecaster):
    """14 separate XGBRegressors (direct multi-output strategy)."""

    name = "xgboost"

    def __init__(self, config: XGBoostConfig, feature_cols: list[str] | None = None):
        self.config = config
        self.feature_cols = feature_cols
        self.models: list[xgb.XGBRegressor | None] = [None] * config.n_steps
        self.best_params: dict | None = None

    def _get_features(self, df: pd.DataFrame) -> np.ndarray:
        if self.feature_cols is None:
            raise ValueError("feature_cols must be set before prediction")
        return df[self.feature_cols].values

    def _optimize(
        self, X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray,
    ) -> dict:
        """Run Optuna HPO on the optimize_step target."""
        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        cfg = self.config.hpo
        ss = self.config.search_space

        def objective(trial: optuna.Trial) -> float:
            params = {
                "max_depth": trial.suggest_int("max_depth", ss["max_depth"][0], ss["max_depth"][1]),
                "learning_rate": trial.suggest_float(
                    "learning_rate", ss["learning_rate"][0], ss["learning_rate"][1], log=True
                ),
                "n_estimators": trial.suggest_int(
                    "n_estimators", ss["n_estimators"][0], ss["n_estimators"][1]
                ),
                "subsample": trial.suggest_float(
                    "subsample", ss["subsample"][0], ss["subsample"][1]
                ),
                "colsample_bytree": trial.suggest_float(
                    "colsample_bytree", ss["colsample_bytree"][0], ss["colsample_bytree"][1]
                ),
                "min_child_weight": trial.suggest_int(
                    "min_child_weight", ss["min_child_weight"][0], ss["min_child_weight"][1]
                ),
                "reg_alpha": trial.suggest_float(
                    "reg_alpha", ss["reg_alpha"][0], ss["reg_alpha"][1]
                ),
                "reg_lambda": trial.suggest_float(
                    "reg_lambda", ss["reg_lambda"][0], ss["reg_lambda"][1]
                ),
            }
            params.update(self.config.fixed_params)

            model = xgb.XGBRegressor(**params)
            step_idx = cfg.optimize_step - 1  # 0-indexed
            model.fit(
                X_train, y_train[:, step_idx],
                eval_set=[(X_val, y_val[:, step_idx])],
                verbose=False,
            )
            preds = model.predict(X_val)
            mae = np.mean(np.abs(preds - y_val[:, step_idx]))
            return mae

        study = optuna.create_study(direction="minimize")
        study.optimize(objective, n_trials=cfg.n_trials, timeout=cfg.timeout)

        logger.info(
            f"Optuna best MAE: {study.best_value:.6f} (step {cfg.optimize_step})"
        )
        return study.best_params

    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame | None = None) -> None:
        if self.feature_cols is None:
            # Auto-detect feature columns
            target_cols = [c for c in train_df.columns if c.startswith("target_t+")]
            raw_cols = ["btc_open", "btc_high", "btc_low", "btc_close", "btc_volume"]
            meta_cols = ["fgi_classification"]
            exclude = set(target_cols + raw_cols + meta_cols)
            self.feature_cols = [c for c in train_df.columns if c not in exclude]

        target_cols = [f"target_t+{s}" for s in range(1, self.config.n_steps + 1)]

        # Drop rows with NaN targets
        train_valid = train_df.dropna(subset=target_cols + self.feature_cols)
        X_train = train_valid[self.feature_cols].values
        y_train = train_valid[target_cols].values

        logger.info(f"XGBoost training: {X_train.shape[0]} samples, {X_train.shape[1]} features")

        # HPO if val data provided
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

        # Train 14 models with shared params
        params = {**self.config.fixed_params, **self.best_params}
        for step in range(self.config.n_steps):
            model = xgb.XGBRegressor(**params)
            model.fit(X_train, y_train[:, step], verbose=False)
            self.models[step] = model
            logger.info(f"  Trained step {step + 1}/{self.config.n_steps}")

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X = self._get_features(df)
        predictions = np.zeros((len(X), self.config.n_steps))
        for step, model in enumerate(self.models):
            if model is None:
                raise RuntimeError(f"Model for step {step + 1} not fitted")
            predictions[:, step] = model.predict(X)
        # Clip to reasonable 14-day log-return range
        return np.clip(predictions, -0.3, 0.3)

    def get_shap_values(self, df: pd.DataFrame, step: int = 7) -> np.ndarray:
        """Compute SHAP values for a specific forecast step."""
        import shap

        model = self.models[step - 1]
        if model is None:
            raise RuntimeError(f"Model for step {step} not fitted")
        X = self._get_features(df)
        explainer = shap.TreeExplainer(model)
        return explainer.shap_values(X)

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        for step, model in enumerate(self.models):
            if model is not None:
                model.save_model(str(path / f"xgb_step_{step + 1}.json"))
        with open(path / "xgb_meta.json", "w") as f:
            json.dump({
                "feature_cols": self.feature_cols,
                "best_params": self.best_params,
            }, f)

    def load(self, path: Path) -> None:
        with open(path / "xgb_meta.json") as f:
            meta = json.load(f)
        self.feature_cols = meta["feature_cols"]
        self.best_params = meta["best_params"]
        for step in range(self.config.n_steps):
            model_path = path / f"xgb_step_{step + 1}.json"
            if model_path.exists():
                model = xgb.XGBRegressor()
                model.load_model(str(model_path))
                self.models[step] = model
