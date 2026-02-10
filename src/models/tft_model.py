"""Temporal Fusion Transformer forecaster via NeuralForecast."""

from __future__ import annotations

import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.base import BaseForecaster
from src.utils.config import TFTConfig
from src.utils.device import get_accelerator

logger = logging.getLogger(__name__)


def _to_long_format(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Convert wide DataFrame to NeuralForecast long format."""
    long = pd.DataFrame({
        "unique_id": "BTC",
        "ds": df.index,
        "y": df["btc_close"].values,
    })
    for col in feature_cols:
        if col in df.columns:
            long[col] = df[col].values
    return long.reset_index(drop=True)


class TFTForecaster(BaseForecaster):
    """Temporal Fusion Transformer via NeuralForecast with MQLoss quantiles."""

    name = "tft"

    def __init__(self, config: TFTConfig, feature_cols: list[str] | None = None):
        self.config = config
        self.feature_cols = feature_cols or []
        self._nf = None
        self._last_train_close: float | None = None

    def _build_model(self, max_steps: int | None = None):
        from neuralforecast import NeuralForecast
        from neuralforecast.losses.pytorch import MQLoss
        from neuralforecast.models import TFT

        c = self.config
        steps = max_steps or c.max_steps

        model = TFT(
            h=14,
            input_size=c.input_size,
            hidden_size=c.hidden_size,
            n_head=c.n_head,
            learning_rate=c.learning_rate,
            max_steps=steps,
            batch_size=c.batch_size,
            dropout=c.dropout,
            loss=MQLoss(quantiles=c.quantiles),
            hist_exog_list=self.feature_cols if self.feature_cols else None,
            early_stop_patience_steps=c.early_stop_patience,
            val_check_steps=c.val_check_steps,
            scaler_type="robust",
            accelerator=get_accelerator(),
            enable_progress_bar=True,
        )

        self._nf = NeuralForecast(models=[model], freq="D")

    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame | None = None) -> None:
        if not self.feature_cols:
            # Auto-detect
            exclude_prefixes = ("target_t+", "btc_open", "btc_high", "btc_low", "btc_volume")
            self.feature_cols = [
                c for c in train_df.columns
                if not any(c.startswith(p) for p in exclude_prefixes)
                and c not in ("btc_close", "fgi_classification")
            ]

        self._build_model()

        train_long = _to_long_format(train_df, self.feature_cols)
        val_long = _to_long_format(val_df, self.feature_cols) if val_df is not None else None

        logger.info(f"Fitting TFT on {len(train_long)} rows, {len(self.feature_cols)} features")

        if val_long is not None:
            combined = pd.concat([train_long, val_long], ignore_index=True)
            self._nf.fit(df=combined, val_size=len(val_long))
        else:
            self._nf.fit(df=train_long)

        self._last_train_close = train_df["btc_close"].iloc[-1]

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if self._nf is None:
            raise RuntimeError("Model not fitted")

        n = len(df)
        predictions = np.zeros((n, 14))

        # NeuralForecast predicts from the end of the provided series
        for i in range(n):
            # Use data up to and including row i as context
            context = df.iloc[: i + 1]
            context_long = _to_long_format(context, self.feature_cols)

            forecast = self._nf.predict(df=context_long)

            # Extract median (q=0.5)
            median_col = [c for c in forecast.columns if "0.5" in str(c)]
            if median_col:
                price_preds = forecast[median_col[0]].values[:14]
            else:
                price_preds = forecast.iloc[:, 0].values[:14]

            # Convert to log returns
            current_close = df["btc_close"].iloc[i]
            if current_close > 0 and len(price_preds) == 14:
                predictions[i, :] = np.log(price_preds / current_close)

        return predictions

    def predict_quantiles(
        self, df: pd.DataFrame, quantiles: list[float] | None = None,
    ) -> dict[float, np.ndarray]:
        if self._nf is None:
            raise RuntimeError("Model not fitted")

        if quantiles is None:
            quantiles = self.config.quantiles

        n = len(df)
        result = {q: np.zeros((n, 14)) for q in quantiles}

        for i in range(n):
            context = df.iloc[: i + 1]
            context_long = _to_long_format(context, self.feature_cols)
            forecast = self._nf.predict(df=context_long)

            current_close = df["btc_close"].iloc[i]
            for q in quantiles:
                q_col = [c for c in forecast.columns if str(q) in str(c)]
                if q_col:
                    price_q = forecast[q_col[0]].values[:14]
                    if current_close > 0 and len(price_q) == 14:
                        result[q][i, :] = np.log(price_q / current_close)

        return result

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        if self._nf is not None:
            self._nf.save(str(path / "nf_tft"), overwrite=True)
        with open(path / "tft_meta.pkl", "wb") as f:
            pickle.dump({"feature_cols": self.feature_cols}, f)

    def load(self, path: Path) -> None:
        from neuralforecast import NeuralForecast

        self._nf = NeuralForecast.load(str(path / "nf_tft"))
        with open(path / "tft_meta.pkl", "rb") as f:
            meta = pickle.load(f)
            self.feature_cols = meta["feature_cols"]
