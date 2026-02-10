"""Chronos-2 zero-shot forecaster."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.base import BaseForecaster
from src.utils.config import ChronosConfig
from src.utils.device import get_device

logger = logging.getLogger(__name__)


class ChronosForecaster(BaseForecaster):
    """Zero-shot forecasting with Chronos-2 (no training, just inference)."""

    name = "chronos"

    def __init__(self, config: ChronosConfig):
        self.config = config
        self._pipeline = None

    def _load_pipeline(self):
        """Lazy-load the Chronos pipeline."""
        if self._pipeline is not None:
            return

        import torch
        from chronos import ChronosPipeline

        # Use CPU for Chronos — small T5 model runs faster on CPU than MPS
        device_map = "cpu"

        logger.info(f"Loading Chronos model: {self.config.model_id} on {device_map}")
        self._pipeline = ChronosPipeline.from_pretrained(
            self.config.model_id,
            device_map=device_map,
            dtype=torch.float32,
        )

    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame | None = None) -> None:
        """No-op for zero-shot model. Just loads the model."""
        self._load_pipeline()
        logger.info("Chronos fit complete (zero-shot — no training)")

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        import torch

        self._load_pipeline()

        n = len(df)
        predictions = np.zeros((n, 14))
        close = df["btc_close"].values
        ctx_len = self.config.context_length

        # Batch predictions in chunks for speed
        batch_size = 32
        for batch_start in range(0, n, batch_size):
            batch_end = min(batch_start + batch_size, n)
            contexts = []
            for i in range(batch_start, batch_end):
                start = max(0, i - ctx_len + 1)
                contexts.append(torch.tensor(close[start: i + 1], dtype=torch.float32))

            forecast = self._pipeline.predict(
                contexts,
                prediction_length=14,
                num_samples=self.config.num_samples,
            )  # shape: (batch, num_samples, 14)

            samples = forecast.numpy()  # (batch, num_samples, 14)
            for j, i in enumerate(range(batch_start, batch_end)):
                price_preds = samples[j].mean(axis=0)  # (14,)
                current_close = close[i]
                if current_close > 0:
                    predictions[i, :] = np.log(price_preds / current_close)

        return predictions

    def predict_quantiles(
        self, df: pd.DataFrame, quantiles: list[float] | None = None,
    ) -> dict[float, np.ndarray]:
        import torch

        self._load_pipeline()
        if quantiles is None:
            quantiles = [0.1, 0.25, 0.5, 0.75, 0.9]

        n = len(df)
        result = {q: np.zeros((n, 14)) for q in quantiles}
        close = df["btc_close"].values
        ctx_len = self.config.context_length

        for i in range(n):
            start = max(0, i - ctx_len + 1)
            context = close[start: i + 1]
            context_tensor = torch.tensor(context, dtype=torch.float32).unsqueeze(0)

            forecast = self._pipeline.predict(
                context_tensor,
                prediction_length=14,
                num_samples=self.config.num_samples,
            )

            samples = forecast.numpy()[0]  # (num_samples, 14)
            current_close = close[i]

            for q in quantiles:
                price_q = np.quantile(samples, q, axis=0)
                if current_close > 0:
                    result[q][i, :] = np.log(price_q / current_close)
                else:
                    result[q][i, :] = 0.0

        return result

    def save(self, path: Path) -> None:
        """No-op — Chronos uses pretrained weights."""
        path.mkdir(parents=True, exist_ok=True)
        (path / "chronos_config.txt").write_text(self.config.model_id)

    def load(self, path: Path) -> None:
        """No-op — will re-load from HuggingFace cache."""
        self._load_pipeline()
