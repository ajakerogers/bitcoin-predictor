"""Train stacking ensemble on out-of-fold base model predictions."""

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
from src.validation.metrics import ForecastMetrics

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    settings = load_settings()

    # Load processed data
    data_path = Path(settings.data.processed_dir) / "merged_data.parquet"
    if not data_path.exists():
        logger.error(f"Data not found. Run `make fetch` first.")
        sys.exit(1)

    df = pd.read_parquet(data_path)

    # Build features
    registry = FeatureRegistry(settings)
    df = registry.build_all(df)
    feature_cols = registry.get_feature_columns(df)
    target_cols = registry.get_target_columns(df)

    # Initialize all 5 base models
    models = {
        "arima": ARIMAForecaster(settings.models.arima),
        "xgboost": XGBoostForecaster(settings.models.xgboost, feature_cols=feature_cols),
        "chronos": ChronosForecaster(settings.models.chronos),
        "tft": TFTForecaster(settings.models.tft, feature_cols=feature_cols),
        "nhits": NHiTSForecaster(settings.models.nhits, feature_cols=feature_cols),
    }

    # Train ensemble via OOF predictions
    blender = EnsembleBlender(settings)
    oof_preds = blender.fit(models, df, target_cols)

    # Evaluate ensemble on OOF
    # Re-generate true values for metrics
    oof_ensemble = blender.meta_learner.predict(oof_preds)
    splits = blender.cv.split(df)
    all_true = []
    for split in splits:
        _, val = blender.cv.get_train_val(df, split)
        val_clean = val.dropna(subset=target_cols)
        if len(val_clean) > 0:
            all_true.append(val_clean[target_cols].values)

    y_true = np.concatenate(all_true)
    metrics = ForecastMetrics.compute_all(y_true, oof_ensemble)
    logger.info(f"\nEnsemble metrics:\n{metrics.to_string()}")

    # Calibrate CQR on last fold's OOF predictions
    n_cal = int(len(y_true) * settings.uncertainty.cqr.calibration_fraction)
    cqr = CQRWrapper(settings.uncertainty.cqr)
    cqr.calibrate(y_true[-n_cal:], oof_ensemble[-n_cal:])

    # Save everything
    models_dir = Path(settings.paths.models_dir)
    blender.save(models_dir / "ensemble")
    cqr.save(models_dir / "cqr")

    # Save final trained models (re-fit on all data)
    logger.info("Re-training base models on full dataset...")
    train_df = df.dropna(subset=target_cols)
    for name, model in models.items():
        model.fit(train_df)
        model.save(models_dir / name)

    results_dir = Path(settings.paths.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(results_dir / "ensemble_metrics.csv", index=False)

    logger.info("Ensemble training complete.")


if __name__ == "__main__":
    main()
