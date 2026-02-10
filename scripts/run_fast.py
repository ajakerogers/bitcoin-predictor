"""Fast end-to-end pipeline: reduced training steps for quicker iteration."""

import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
# Suppress verbose loggers
logging.getLogger("pytorch_lightning").setLevel(logging.WARNING)
logging.getLogger("lightning_fabric").setLevel(logging.WARNING)
logging.getLogger("optuna").setLevel(logging.WARNING)
logging.getLogger("statsmodels").setLevel(logging.WARNING)

logger = logging.getLogger(__name__)

# Which models to run — set via CLI or default to fast set
FAST_MODELS = {"arima", "xgboost", "lightgbm"}
ALL_MODELS = {"arima", "xgboost", "lightgbm", "chronos", "tft", "nhits"}


def main():
    from src.utils.config import load_settings

    settings = load_settings()

    # Parse CLI arg
    use_all = "--all" in sys.argv
    active_models = ALL_MODELS if use_all else FAST_MODELS

    # Override for speed
    settings.models.tft.max_steps = 50
    settings.models.nhits.max_steps = 50
    settings.models.xgboost.hpo.n_trials = 30
    settings.models.xgboost.hpo.timeout = 180
    settings.models.lightgbm.hpo.n_trials = 30
    settings.models.lightgbm.hpo.timeout = 180
    settings.models.chronos.num_samples = 10
    settings.models.chronos.context_length = 64
    # More folds to cover 2020-2023 (before the 2023+ test period)
    settings.validation.walk_forward.n_splits = 12
    settings.validation.walk_forward.step_days = 90

    # Use fewer features for NeuralForecast models
    NF_FEATURE_LIMIT = 15

    # ── Step 1: Fetch data ───────────────────────────────────────────────────
    logger.info("\n" + "=" * 60)
    logger.info("STEP 1: Fetching data")
    logger.info("=" * 60)
    from src.data.pipeline import DataPipeline

    pipeline = DataPipeline(settings)
    df = pipeline.run()
    logger.info(f"Data shape: {df.shape}, columns: {list(df.columns)}")

    # ── Step 2: Build features ───────────────────────────────────────────────
    logger.info("\n" + "=" * 60)
    logger.info("STEP 2: Building features")
    logger.info("=" * 60)
    from src.features.registry import FeatureRegistry

    registry = FeatureRegistry(settings)
    df = registry.build_all(df)
    feature_cols = registry.get_feature_columns(df)
    target_cols = registry.get_target_columns(df)
    logger.info(f"Features: {len(feature_cols)}, Targets: {len(target_cols)}")

    # Select top features for NeuralForecast (correlated with target_t+7)
    clean = df.dropna(subset=target_cols + feature_cols)
    if "target_t+7" in clean.columns:
        corrs = clean[feature_cols].corrwith(clean["target_t+7"]).abs().sort_values(ascending=False)
        nf_feature_cols = corrs.head(NF_FEATURE_LIMIT).index.tolist()
        logger.info(f"NF top features: {nf_feature_cols}")
    else:
        nf_feature_cols = feature_cols[:NF_FEATURE_LIMIT]

    # ── Step 3: Initialize models ────────────────────────────────────────────
    logger.info("\n" + "=" * 60)
    logger.info(f"STEP 3: Initializing models: {sorted(active_models)}")
    logger.info("=" * 60)
    from src.models.arima_model import ARIMAForecaster
    from src.models.chronos_model import ChronosForecaster
    from src.models.lightgbm_model import LightGBMForecaster
    from src.models.nhits_model import NHiTSForecaster
    from src.models.tft_model import TFTForecaster
    from src.models.xgboost_model import XGBoostForecaster

    model_factories = {
        "arima": lambda: ARIMAForecaster(settings.models.arima),
        "xgboost": lambda: XGBoostForecaster(settings.models.xgboost, feature_cols=feature_cols),
        "lightgbm": lambda: LightGBMForecaster(settings.models.lightgbm, feature_cols=feature_cols),
        "chronos": lambda: ChronosForecaster(settings.models.chronos),
        "tft": lambda: TFTForecaster(settings.models.tft, feature_cols=nf_feature_cols),
        "nhits": lambda: NHiTSForecaster(settings.models.nhits, feature_cols=nf_feature_cols),
    }
    models = {name: factory() for name, factory in model_factories.items() if name in active_models}

    # ── Step 4: Walk-forward OOF ─────────────────────────────────────────────
    logger.info("\n" + "=" * 60)
    logger.info("STEP 4: Walk-forward OOF predictions")
    logger.info("=" * 60)
    from src.validation.walk_forward import PurgedWalkForwardCV
    from src.validation.metrics import ForecastMetrics

    cv = PurgedWalkForwardCV(settings.validation.walk_forward)
    splits = cv.split(df)

    oof_preds: dict[str, list[np.ndarray]] = {name: [] for name in models}
    all_true: list[np.ndarray] = []

    for split in splits:
        train, val = cv.get_train_val(df, split)
        val_clean = val.dropna(subset=target_cols + feature_cols)
        if len(val_clean) == 0:
            continue

        y_true = val_clean[target_cols].values
        all_true.append(y_true)

        for name, model in models.items():
            logger.info(f"  [Fold {split.fold}] Training {name}...")

            # Fresh model per fold to avoid state leakage
            model_fresh = model_factories[name]()
            model_fresh.fit(train, val)

            preds = model_fresh.predict(val_clean)
            oof_preds[name].append(preds)
            logger.info(f"  [Fold {split.fold}] {name} predictions: {preds.shape}")

    # Concatenate
    oof_predictions = {name: np.concatenate(preds) for name, preds in oof_preds.items()}
    y_true = np.concatenate(all_true)
    logger.info(f"OOF samples: {y_true.shape[0]}")

    # ── Step 5: Train meta-learner ───────────────────────────────────────────
    logger.info("\n" + "=" * 60)
    logger.info("STEP 5: Training meta-learner")
    logger.info("=" * 60)
    from src.ensemble.stacking import StackingMetaLearner

    meta = StackingMetaLearner(settings.ensemble, n_models=len(models))
    meta.fit(oof_predictions, y_true)

    oof_ensemble = meta.predict(oof_predictions)

    # ── Evaluate ─────────────────────────────────────────────────────────────
    logger.info("\n" + "-" * 60)
    logger.info("OOF Metrics (mean across steps):")
    logger.info("-" * 60)
    for name, preds in oof_predictions.items():
        m = ForecastMetrics.compute_all(y_true, preds)
        row = m[m["step"] == "mean"].iloc[0]
        logger.info(f"  {name:>10s}: MAE={row['mae']:.6f}  RMSE={row['rmse']:.6f}  DirAcc={row['directional_accuracy']:.1%}")

    ens_m = ForecastMetrics.compute_all(y_true, oof_ensemble)
    row = ens_m[ens_m["step"] == "mean"].iloc[0]
    logger.info(f"  {'ENSEMBLE':>10s}: MAE={row['mae']:.6f}  RMSE={row['rmse']:.6f}  DirAcc={row['directional_accuracy']:.1%}")

    logger.info(f"\nEnsemble per-step metrics:\n{ens_m.to_string()}")

    # Meta-learner weights
    weights = meta.get_weights()
    logger.info("\nMeta-learner avg |weights|:")
    for name, w in weights.items():
        logger.info(f"  {name:>10s}: {w.mean():.4f}")

    # ── Step 6: CQR ─────────────────────────────────────────────────────────
    logger.info("\n" + "=" * 60)
    logger.info("STEP 6: Calibrating CQR")
    logger.info("=" * 60)
    from src.uncertainty.cqr import CQRWrapper

    n_cal = max(30, int(len(y_true) * settings.uncertainty.cqr.calibration_fraction))
    cqr = CQRWrapper(settings.uncertainty.cqr)
    cqr.calibrate(y_true[-n_cal:], oof_ensemble[-n_cal:])

    # ── Step 7: Walk-forward backtest (periodic retraining, no leakage) ──────
    logger.info("\n" + "=" * 60)
    logger.info("STEP 7: Walk-forward backtest (retrain every 90 days)")
    logger.info("=" * 60)
    from src.validation.backtesting import ForecastBacktester
    from src.visualization.plots import plot_equity_curve, plot_forecast

    results_dir = Path(settings.paths.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    # Use last 30% as test set (more data = more robust evaluation)
    test_start = int(len(df) * 0.7)
    full_test_df = df.iloc[test_start:].dropna(subset=target_cols + feature_cols)
    logger.info(f"Test period: {full_test_df.index.min().date()} → {full_test_df.index.max().date()} "
                f"({len(full_test_df)} samples)")

    # Walk-forward: retrain models every retrain_days using only prior data
    retrain_days = 90
    test_dates = full_test_df.index
    all_predictions = np.zeros((len(full_test_df), 14))
    current_bt_models = None
    last_retrain_idx = -retrain_days  # force retrain on first iteration

    for i in range(len(full_test_df)):
        if i - last_retrain_idx >= retrain_days or current_bt_models is None:
            # Retrain on ALL data before this point
            cutoff = test_dates[i]
            train_slice = df[df.index < cutoff].dropna(subset=target_cols + feature_cols)
            logger.info(f"  Retraining at {cutoff.date()} (train: {len(train_slice)} samples)")

            current_bt_models = {}
            for name in models:
                current_bt_models[name] = model_factories[name]()
                current_bt_models[name].fit(train_slice)
            last_retrain_idx = i

        # Predict for this single row
        row_df = full_test_df.iloc[[i]]
        base_preds_row = {}
        for name, model in current_bt_models.items():
            base_preds_row[name] = model.predict(row_df)
        all_predictions[i:i+1, :] = meta.predict(base_preds_row)

    backtester = ForecastBacktester(settings.backtesting)
    bt_result = backtester.run(predictions=all_predictions, prices=full_test_df["btc_close"])

    # Buy-and-hold benchmark
    bh_start = full_test_df["btc_close"].iloc[0]
    bh_end = full_test_df["btc_close"].iloc[-1]
    bh_return = (bh_end - bh_start) / bh_start

    logger.info(f"\n{'='*60}")
    logger.info(f"BACKTEST RESULTS (walk-forward, retrain every {retrain_days}d)")
    logger.info(f"{'='*60}")
    logger.info(f"  Strategy Return:  {bt_result.total_return:>8.1%}")
    logger.info(f"  Buy & Hold:       {bh_return:>8.1%}")
    logger.info(f"  Excess Return:    {bt_result.total_return - bh_return:>8.1%}")
    logger.info(f"  Sharpe Ratio:     {bt_result.sharpe_ratio:>8.2f}")
    logger.info(f"  Max Drawdown:     {bt_result.max_drawdown:>8.1%}")
    logger.info(f"  Win Rate:         {bt_result.win_rate:>8.1%}")
    logger.info(f"  Total Trades:     {bt_result.n_trades:>8d}")

    plot_equity_curve(bt_result.equity_curve, save_path=results_dir / "equity_curve.png")

    # ── Step 8: Re-train final models on ALL data (for live forecast) ─────
    logger.info("\n" + "=" * 60)
    logger.info("STEP 8: Final training on full data (for live forecast)")
    logger.info("=" * 60)
    models_dir = Path(settings.paths.models_dir)
    train_df = df.dropna(subset=target_cols + feature_cols)
    for name in models:
        logger.info(f"  Training {name}...")
        models[name] = model_factories[name]()
        models[name].fit(train_df)
        models[name].save(models_dir / name)

    meta.save(models_dir / "meta_learner")
    cqr.save(models_dir / "cqr")

    # ── Step 9: Live forecast ────────────────────────────────────────────────
    logger.info("\n" + "=" * 60)
    logger.info("STEP 9: 14-Day Forecast")
    logger.info("=" * 60)
    latest = df.iloc[[-1]]
    latest_base = {}
    for name, model in models.items():
        latest_base[name] = model.predict(latest)
    ensemble_pred = meta.predict(latest_base)
    lower, upper = cqr.predict_intervals(ensemble_pred)

    last_price = df["btc_close"].iloc[-1]
    forecast_dates = pd.date_range(df.index[-1], periods=15, freq="D")[1:]

    logger.info(f"From: {df.index[-1].date()} (${last_price:,.0f})")
    for i in range(14):
        pred_price = last_price * np.exp(ensemble_pred[0, i])
        lo_price = last_price * np.exp(lower[0, i])
        hi_price = last_price * np.exp(upper[0, i])
        logger.info(
            f"  Day {i+1:2d} ({forecast_dates[i].date()}): "
            f"${pred_price:>10,.0f}  [${lo_price:>10,.0f} - ${hi_price:>10,.0f}]"
        )

    plot_forecast(
        actual=df["btc_close"],
        predicted=ensemble_pred[0],
        lower=lower[0],
        upper=upper[0],
        save_path=results_dir / "forecast.png",
    )

    ens_m.to_csv(results_dir / "ensemble_metrics.csv", index=False)
    logger.info(f"\nPlots saved to {results_dir}/")
    logger.info("Pipeline complete!")


if __name__ == "__main__":
    main()
