"""Generate 14-day BTC price prediction with confidence intervals."""

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ensemble.blender import EnsembleBlender
from src.features.registry import FeatureRegistry
from src.models.arima_model import ARIMAForecaster
from src.models.chronos_model import ChronosForecaster
from src.models.nhits_model import NHiTSForecaster
from src.models.tft_model import TFTForecaster
from src.models.xgboost_model import XGBoostForecaster
from src.uncertainty.cqr import CQRWrapper
from src.utils.config import load_settings
from src.visualization.plots import plot_forecast

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    settings = load_settings()
    models_dir = Path(settings.paths.models_dir)

    # Load processed data
    data_path = Path(settings.data.processed_dir) / "merged_data.parquet"
    df = pd.read_parquet(data_path)

    # Build features
    registry = FeatureRegistry(settings)
    df = registry.build_all(df)
    feature_cols = registry.get_feature_columns(df)

    # Load trained models
    models = {}
    model_configs = {
        "arima": (ARIMAForecaster, settings.models.arima),
        "xgboost": (XGBoostForecaster, settings.models.xgboost),
        "chronos": (ChronosForecaster, settings.models.chronos),
        "tft": (TFTForecaster, settings.models.tft),
        "nhits": (NHiTSForecaster, settings.models.nhits),
    }

    for name, (cls, config) in model_configs.items():
        model_path = models_dir / name
        if model_path.exists():
            if name in ("xgboost", "tft", "nhits"):
                model = cls(config, feature_cols=feature_cols)
            else:
                model = cls(config)
            model.load(model_path)
            models[name] = model
            logger.info(f"Loaded model: {name}")

    # Load ensemble
    blender = EnsembleBlender(settings)
    blender.load(models_dir / "ensemble")

    # Load CQR
    cqr = CQRWrapper(settings.uncertainty.cqr)
    cqr.load(models_dir / "cqr")

    # Predict on the latest data point
    latest = df.iloc[[-1]]
    ensemble_pred = blender.predict(models, latest)  # (1, 14)
    lower, upper = cqr.predict_intervals(ensemble_pred)

    # Display results
    last_price = df["btc_close"].iloc[-1]
    last_date = df.index[-1]
    forecast_dates = pd.date_range(last_date, periods=15, freq="D")[1:]

    logger.info(f"\n{'='*60}")
    logger.info(f"14-Day Bitcoin Price Forecast")
    logger.info(f"From: {last_date.date()} (${last_price:,.0f})")
    logger.info(f"{'='*60}")

    for i in range(14):
        pred_price = last_price * np.exp(ensemble_pred[0, i])
        lo_price = last_price * np.exp(lower[0, i])
        hi_price = last_price * np.exp(upper[0, i])
        logger.info(
            f"  Day {i+1:2d} ({forecast_dates[i].date()}): "
            f"${pred_price:>10,.0f}  "
            f"[${lo_price:>10,.0f} — ${hi_price:>10,.0f}]"
        )

    # Save forecast plot
    results_dir = Path(settings.paths.results_dir)
    plot_forecast(
        actual=df["btc_close"],
        predicted=ensemble_pred[0],
        lower=lower[0],
        upper=upper[0],
        save_path=results_dir / "forecast.png",
    )

    logger.info(f"\nForecast plot saved to {results_dir / 'forecast.png'}")


if __name__ == "__main__":
    main()
