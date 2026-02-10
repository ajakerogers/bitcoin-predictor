"""SARIMAX forecaster via statsmodels."""

from __future__ import annotations

import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.models.base import BaseForecaster
from src.utils.config import ARIMAConfig

logger = logging.getLogger(__name__)


class ARIMAForecaster(BaseForecaster):
    """SARIMAX model that outputs price forecasts converted to log returns."""

    name = "arima"

    def __init__(self, config: ARIMAConfig):
        self.config = config
        self.order = tuple(config.order)
        self.seasonal_order = tuple(config.seasonal_order)
        self.exog_cols = config.exog_cols
        self.trend = config.trend
        self._model_fit = None
        self._last_close: float | None = None

    def _get_exog(self, df: pd.DataFrame) -> pd.DataFrame | None:
        available = [c for c in self.exog_cols if c in df.columns]
        if not available:
            return None
        exog = df[available].copy()
        # Forward fill and drop remaining NaNs
        exog = exog.ffill().bfill()
        return exog

    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame | None = None) -> None:
        endog = train_df["btc_close"].dropna()
        exog = self._get_exog(train_df)
        if exog is not None:
            exog = exog.loc[endog.index]

        logger.info(
            f"Fitting SARIMAX({self.order}, {self.seasonal_order}) on {len(endog)} observations"
        )
        model = SARIMAX(
            endog,
            exog=exog,
            order=self.order,
            seasonal_order=self.seasonal_order,
            trend=self.trend,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        self._model_fit = model.fit(disp=False, maxiter=200)
        self._last_close = endog.iloc[-1]
        logger.info(f"ARIMA AIC: {self._model_fit.aic:.1f}")

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if self._model_fit is None:
            raise RuntimeError("Model not fitted")

        n = len(df)
        predictions = np.zeros((n, 14))

        # Generate one 14-step forecast from end of training data
        exog_future = None
        if self.exog_cols:
            available = [c for c in self.exog_cols if c in df.columns]
            if available:
                exog_future = pd.DataFrame(
                    {c: [df[c].iloc[-1]] * 14 for c in available}
                )

        try:
            forecast = self._model_fit.forecast(steps=14, exog=exog_future)
            base_price_preds = forecast.values
        except Exception as e:
            logger.warning(f"ARIMA forecast failed: {e}")
            return predictions

        # Convert absolute price forecast to log returns relative to last training close.
        # The forecast is anchored at the end of training, so the correct reference is
        # _last_close, not each individual row's close.
        if self._last_close and self._last_close > 0:
            log_returns = np.log(base_price_preds / self._last_close)
        else:
            log_returns = np.zeros(14)

        # Broadcast same log-return forecast to all rows
        predictions[:, :] = log_returns[np.newaxis, :]

        # Clip to sane range — ARIMA can produce extreme extrapolations
        predictions = np.clip(predictions, -0.5, 0.5)
        predictions = np.nan_to_num(predictions, nan=0.0, posinf=0.5, neginf=-0.5)

        return predictions

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        with open(path / "arima_model.pkl", "wb") as f:
            pickle.dump(self._model_fit, f)
        with open(path / "arima_meta.pkl", "wb") as f:
            pickle.dump({"last_close": self._last_close, "config": self.config}, f)

    def load(self, path: Path) -> None:
        with open(path / "arima_model.pkl", "rb") as f:
            self._model_fit = pickle.load(f)
        with open(path / "arima_meta.pkl", "rb") as f:
            meta = pickle.load(f)
            self._last_close = meta["last_close"]
