"""Train and evaluate baseline models (ARIMA, XGBoost, Chronos)."""

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.features.registry import FeatureRegistry
from src.models.arima_model import ARIMAForecaster
from src.models.chronos_model import ChronosForecaster
from src.models.xgboost_model import XGBoostForecaster
from src.utils.config import load_settings
from src.validation.metrics import ForecastMetrics
from src.validation.walk_forward import PurgedWalkForwardCV

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def evaluate_model(model, cv, df, target_cols):
    """Run walk-forward CV for a single model and return metrics."""
    splits = cv.split(df)
    all_preds = []
    all_true = []

    for split in splits:
        train, val = cv.get_train_val(df, split)
        val_clean = val.dropna(subset=target_cols)
        if len(val_clean) == 0:
            continue

        logger.info(f"[{model.name}] Fold {split.fold}: training on {len(train)} rows")
        model.fit(train, val)

        preds = model.predict(val_clean)
        true = val_clean[target_cols].values

        all_preds.append(preds)
        all_true.append(true)

    if not all_preds:
        logger.warning(f"No valid predictions for {model.name}")
        return None

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_true)
    return ForecastMetrics.compute_all(y_true, y_pred)


def main():
    settings = load_settings()

    # Load processed data
    data_path = Path(settings.data.processed_dir) / "merged_data.parquet"
    if not data_path.exists():
        logger.error(f"Data not found at {data_path}. Run `make fetch` first.")
        sys.exit(1)

    df = pd.read_parquet(data_path)
    logger.info(f"Loaded data: {df.shape}")

    # Build features
    registry = FeatureRegistry(settings)
    df = registry.build_all(df)
    feature_cols = registry.get_feature_columns(df)
    target_cols = registry.get_target_columns(df)
    logger.info(f"Features: {len(feature_cols)}, Targets: {len(target_cols)}")

    # Setup CV
    cv = PurgedWalkForwardCV(settings.validation.walk_forward)

    # Train and evaluate each model
    models = {
        "arima": ARIMAForecaster(settings.models.arima),
        "xgboost": XGBoostForecaster(settings.models.xgboost, feature_cols=feature_cols),
        "chronos": ChronosForecaster(settings.models.chronos),
    }

    results = {}
    for name, model in models.items():
        logger.info(f"\n{'='*60}\nEvaluating: {name}\n{'='*60}")
        metrics = evaluate_model(model, cv, df, target_cols)
        if metrics is not None:
            results[name] = metrics
            logger.info(f"\n{name} metrics:\n{metrics.to_string()}")

    # Save results
    results_dir = Path(settings.paths.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    for name, metrics_df in results.items():
        metrics_df.to_csv(results_dir / f"{name}_metrics.csv", index=False)

    # Save models
    models_dir = Path(settings.paths.models_dir)
    for name, model in models.items():
        model.save(models_dir / name)

    logger.info("\nBaseline training complete.")


if __name__ == "__main__":
    main()
