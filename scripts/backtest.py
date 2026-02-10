"""Run backtest on ensemble predictions."""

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
from src.utils.config import load_settings
from src.validation.backtesting import ForecastBacktester
from src.visualization.plots import plot_equity_curve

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
    target_cols = registry.get_target_columns(df)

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

    # Load ensemble
    blender = EnsembleBlender(settings)
    blender.load(models_dir / "ensemble")

    # Generate predictions on test period (last 20% of data)
    test_start = int(len(df) * 0.8)
    test_df = df.iloc[test_start:].dropna(subset=target_cols)

    logger.info(f"Generating predictions for backtest: {len(test_df)} samples")
    predictions = blender.predict(models, test_df)

    # Run backtest
    backtester = ForecastBacktester(settings.backtesting)
    result = backtester.run(
        predictions=predictions,
        prices=test_df["btc_close"],
    )

    logger.info(f"\n{'='*60}")
    logger.info(f"Backtest Results")
    logger.info(f"{'='*60}")
    logger.info(f"  Total Return:  {result.total_return:>8.1%}")
    logger.info(f"  Sharpe Ratio:  {result.sharpe_ratio:>8.2f}")
    logger.info(f"  Max Drawdown:  {result.max_drawdown:>8.1%}")
    logger.info(f"  Win Rate:      {result.win_rate:>8.1%}")
    logger.info(f"  Total Trades:  {result.n_trades:>8d}")

    # Save equity curve
    results_dir = Path(settings.paths.results_dir)
    plot_equity_curve(
        equity=result.equity_curve,
        save_path=results_dir / "equity_curve.png",
    )

    logger.info(f"\nEquity curve saved to {results_dir / 'equity_curve.png'}")


if __name__ == "__main__":
    main()
