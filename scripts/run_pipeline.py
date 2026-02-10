"""End-to-end pipeline: fetch → features → train → ensemble → CQR → evaluate → backtest → predict."""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    from src.utils.config import load_settings

    settings = load_settings()
    logger.info("Starting end-to-end pipeline")

    # Step 1: Fetch data
    logger.info("\n" + "=" * 60)
    logger.info("STEP 1: Fetching data")
    logger.info("=" * 60)
    from src.data.pipeline import DataPipeline

    pipeline = DataPipeline(settings)
    df = pipeline.run()
    logger.info(f"Data shape: {df.shape}")

    # Step 2: Build features
    logger.info("\n" + "=" * 60)
    logger.info("STEP 2: Building features")
    logger.info("=" * 60)
    from src.features.registry import FeatureRegistry

    registry = FeatureRegistry(settings)
    df = registry.build_all(df)
    feature_cols = registry.get_feature_columns(df)
    target_cols = registry.get_target_columns(df)
    logger.info(f"Features: {len(feature_cols)}, Targets: {len(target_cols)}")

    # Save featured data
    processed_dir = Path(settings.data.processed_dir)
    df.to_parquet(processed_dir / "featured_data.parquet")

    # Step 3: Train base models with walk-forward CV
    logger.info("\n" + "=" * 60)
    logger.info("STEP 3: Training base models")
    logger.info("=" * 60)
    import numpy as np

    from src.models.arima_model import ARIMAForecaster
    from src.models.chronos_model import ChronosForecaster
    from src.models.nhits_model import NHiTSForecaster
    from src.models.tft_model import TFTForecaster
    from src.models.xgboost_model import XGBoostForecaster
    from src.validation.metrics import ForecastMetrics
    from src.validation.walk_forward import PurgedWalkForwardCV

    models = {
        "arima": ARIMAForecaster(settings.models.arima),
        "xgboost": XGBoostForecaster(settings.models.xgboost, feature_cols=feature_cols),
        "chronos": ChronosForecaster(settings.models.chronos),
        "tft": TFTForecaster(settings.models.tft, feature_cols=feature_cols),
        "nhits": NHiTSForecaster(settings.models.nhits, feature_cols=feature_cols),
    }

    # Step 4: Train ensemble
    logger.info("\n" + "=" * 60)
    logger.info("STEP 4: Training stacking ensemble")
    logger.info("=" * 60)
    from src.ensemble.blender import EnsembleBlender

    blender = EnsembleBlender(settings)
    oof_preds = blender.fit(models, df, target_cols)

    # Evaluate ensemble
    cv = PurgedWalkForwardCV(settings.validation.walk_forward)
    splits = cv.split(df)
    all_true = []
    for split in splits:
        _, val = cv.get_train_val(df, split)
        val_clean = val.dropna(subset=target_cols)
        if len(val_clean) > 0:
            all_true.append(val_clean[target_cols].values)
    y_true = np.concatenate(all_true)
    oof_ensemble = blender.meta_learner.predict(oof_preds)
    metrics = ForecastMetrics.compute_all(y_true, oof_ensemble)
    logger.info(f"\nEnsemble metrics:\n{metrics.to_string()}")

    # Step 5: Calibrate CQR
    logger.info("\n" + "=" * 60)
    logger.info("STEP 5: Calibrating CQR intervals")
    logger.info("=" * 60)
    from src.uncertainty.cqr import CQRWrapper

    n_cal = int(len(y_true) * settings.uncertainty.cqr.calibration_fraction)
    cqr = CQRWrapper(settings.uncertainty.cqr)
    cqr.calibrate(y_true[-n_cal:], oof_ensemble[-n_cal:])

    # Step 6: Re-train on full data and save
    logger.info("\n" + "=" * 60)
    logger.info("STEP 6: Final training on full dataset")
    logger.info("=" * 60)
    models_dir = Path(settings.paths.models_dir)
    train_df = df.dropna(subset=target_cols)
    for name, model in models.items():
        logger.info(f"Training {name} on full data...")
        model.fit(train_df)
        model.save(models_dir / name)

    blender.save(models_dir / "ensemble")
    cqr.save(models_dir / "cqr")

    # Step 7: Backtest
    logger.info("\n" + "=" * 60)
    logger.info("STEP 7: Backtesting")
    logger.info("=" * 60)
    from src.validation.backtesting import ForecastBacktester
    from src.visualization.plots import plot_equity_curve, plot_forecast

    test_start = int(len(df) * 0.8)
    test_df = df.iloc[test_start:].dropna(subset=target_cols)
    predictions = blender.predict(models, test_df)

    backtester = ForecastBacktester(settings.backtesting)
    bt_result = backtester.run(predictions=predictions, prices=test_df["btc_close"])

    results_dir = Path(settings.paths.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Sharpe: {bt_result.sharpe_ratio:.2f}, "
                f"Return: {bt_result.total_return:.1%}, "
                f"Max DD: {bt_result.max_drawdown:.1%}")

    plot_equity_curve(bt_result.equity_curve, save_path=results_dir / "equity_curve.png")

    # Step 8: Generate live forecast
    logger.info("\n" + "=" * 60)
    logger.info("STEP 8: Generating 14-day forecast")
    logger.info("=" * 60)
    latest = df.iloc[[-1]]
    ensemble_pred = blender.predict(models, latest)
    lower, upper = cqr.predict_intervals(ensemble_pred)

    last_price = df["btc_close"].iloc[-1]
    import pandas as pd

    forecast_dates = pd.date_range(df.index[-1], periods=15, freq="D")[1:]

    for i in range(14):
        pred_price = last_price * np.exp(ensemble_pred[0, i])
        lo_price = last_price * np.exp(lower[0, i])
        hi_price = last_price * np.exp(upper[0, i])
        logger.info(
            f"  Day {i+1:2d} ({forecast_dates[i].date()}): "
            f"${pred_price:>10,.0f}  [{lo_price:>10,.0f} — ${hi_price:>10,.0f}]"
        )

    plot_forecast(
        actual=df["btc_close"],
        predicted=ensemble_pred[0],
        lower=lower[0],
        upper=upper[0],
        save_path=results_dir / "forecast.png",
    )

    # Save metrics
    metrics.to_csv(results_dir / "ensemble_metrics.csv", index=False)

    logger.info("\nPipeline complete!")


if __name__ == "__main__":
    main()
