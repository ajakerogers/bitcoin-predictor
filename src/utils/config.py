"""YAML configuration loader with pydantic validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


# ── Data source configs ──────────────────────────────────────────────────────

class YFinanceConfig(BaseModel):
    btc_ticker: str = "BTC-USD"
    macro_tickers: dict[str, str] = Field(default_factory=dict)


class FGIConfig(BaseModel):
    url: str = "https://api.alternative.me/fng/"
    limit: int = 0


class BGeometricsConfig(BaseModel):
    base_url: str = "https://bitcoin-data.com/v1"
    endpoints: dict[str, str] = Field(default_factory=dict)


class CoinMetricsConfig(BaseModel):
    asset: str = "btc"
    metrics: list[str] = Field(default_factory=list)


class DataConfig(BaseModel):
    start_date: str = "2018-02-01"
    cache_dir: str = "data/raw"
    processed_dir: str = "data/processed"
    cache_ttl_hours: int = 24
    yfinance: YFinanceConfig = Field(default_factory=YFinanceConfig)
    fgi: FGIConfig = Field(default_factory=FGIConfig)
    bgeometrics: BGeometricsConfig = Field(default_factory=BGeometricsConfig)
    coinmetrics: CoinMetricsConfig = Field(default_factory=CoinMetricsConfig)


# ── Feature configs ──────────────────────────────────────────────────────────

class TechnicalConfig(BaseModel):
    macd: list[int] = [12, 26, 9]
    rsi_period: int = 14
    bb_period: int = 20
    bb_std: float = 2.0
    atr_period: int = 14
    ema_periods: list[int] = [9, 21, 50]
    stoch_period: int = 14
    log_return_periods: list[int] = [1, 7, 14, 28]
    realized_vol_window: int = 20
    momentum_periods: list[int] = [7, 14, 28]


class SentimentConfig(BaseModel):
    fgi_ma_windows: list[int] = [7, 30]
    fgi_roc_window: int = 7
    extreme_fear_threshold: int = 25
    extreme_greed_threshold: int = 75


class OnchainConfig(BaseModel):
    ma_windows: list[int] = [7, 14, 30]
    zscore_window: int = 90


class MacroConfig(BaseModel):
    return_period: int = 1
    momentum_period: int = 14
    correlation_window: int = 30


class TargetConfig(BaseModel):
    horizon: int = 14
    type: str = "cumulative_log_return"


class FeaturesConfig(BaseModel):
    technical: TechnicalConfig = Field(default_factory=TechnicalConfig)
    sentiment: SentimentConfig = Field(default_factory=SentimentConfig)
    onchain: OnchainConfig = Field(default_factory=OnchainConfig)
    macro: MacroConfig = Field(default_factory=MacroConfig)
    target: TargetConfig = Field(default_factory=TargetConfig)


# ── Model configs ────────────────────────────────────────────────────────────

class ARIMAConfig(BaseModel):
    order: list[int] = [2, 1, 2]
    seasonal_order: list[int] = [1, 0, 1, 7]
    exog_cols: list[str] = Field(default_factory=list)
    trend: str = "c"


class XGBoostHPOConfig(BaseModel):
    n_trials: int = 100
    optimize_step: int = 7
    timeout: int = 3600


class XGBoostConfig(BaseModel):
    n_steps: int = 14
    hpo: XGBoostHPOConfig = Field(default_factory=XGBoostHPOConfig)
    fixed_params: dict[str, Any] = Field(default_factory=dict)
    search_space: dict[str, list[Any]] = Field(default_factory=dict)


class TFTConfig(BaseModel):
    input_size: int = 90
    hidden_size: int = 128
    n_head: int = 4
    learning_rate: float = 0.001
    max_steps: int = 500
    batch_size: int = 32
    dropout: float = 0.1
    quantiles: list[float] = [0.1, 0.25, 0.5, 0.75, 0.9]
    early_stop_patience: int = 10
    val_check_steps: int = 50


class NHiTSConfig(BaseModel):
    input_size: int = 90
    n_stacks: int = 3
    n_pool_kernel_size: list[int] = [8, 4, 1]
    n_freq_downsample: list[int] = [8, 4, 1]
    learning_rate: float = 0.001
    max_steps: int = 500
    batch_size: int = 32
    quantiles: list[float] = [0.1, 0.25, 0.5, 0.75, 0.9]
    early_stop_patience: int = 10
    val_check_steps: int = 50


class ChronosConfig(BaseModel):
    model_id: str = "amazon/chronos-t5-small"
    context_length: int = 512
    num_samples: int = 20
    temperature: float = 1.0


class LightGBMConfig(BaseModel):
    n_steps: int = 14
    hpo: XGBoostHPOConfig = Field(default_factory=XGBoostHPOConfig)


class ModelsConfig(BaseModel):
    arima: ARIMAConfig = Field(default_factory=ARIMAConfig)
    xgboost: XGBoostConfig = Field(default_factory=XGBoostConfig)
    lightgbm: LightGBMConfig = Field(default_factory=LightGBMConfig)
    tft: TFTConfig = Field(default_factory=TFTConfig)
    nhits: NHiTSConfig = Field(default_factory=NHiTSConfig)
    chronos: ChronosConfig = Field(default_factory=ChronosConfig)


# ── Validation / Ensemble / Backtesting configs ──────────────────────────────

class WalkForwardConfig(BaseModel):
    min_train_days: int = 730
    n_splits: int = 5
    embargo_days: int = 14
    step_days: int = 90


class MetricsConfig(BaseModel):
    primary: str = "mae"
    report: list[str] = ["mae", "rmse", "directional_accuracy", "interval_coverage"]


class ValidationConfig(BaseModel):
    walk_forward: WalkForwardConfig = Field(default_factory=WalkForwardConfig)
    metrics: MetricsConfig = Field(default_factory=MetricsConfig)


class EnsembleConfig(BaseModel):
    meta_learner: str = "ridge"
    ridge_alpha: float = 1.0
    cv_for_oof: bool = True


class CQRConfig(BaseModel):
    alpha: float = 0.1
    calibration_fraction: float = 0.2


class UncertaintyConfig(BaseModel):
    cqr: CQRConfig = Field(default_factory=CQRConfig)
    interval_method: str = "aggregate"


class BacktestingConfig(BaseModel):
    fees_bps: int = 10
    stop_loss_pct: float = 5.0
    take_profit_pct: float = 10.0
    signal_threshold: float = 0.005
    min_hold_days: int = 7


class PathsConfig(BaseModel):
    models_dir: str = "data/models"
    results_dir: str = "data/results"


# ── Root config ──────────────────────────────────────────────────────────────

class Settings(BaseModel):
    data: DataConfig = Field(default_factory=DataConfig)
    features: FeaturesConfig = Field(default_factory=FeaturesConfig)
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    validation: ValidationConfig = Field(default_factory=ValidationConfig)
    ensemble: EnsembleConfig = Field(default_factory=EnsembleConfig)
    uncertainty: UncertaintyConfig = Field(default_factory=UncertaintyConfig)
    backtesting: BacktestingConfig = Field(default_factory=BacktestingConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)


_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_CONFIG = _PROJECT_ROOT / "config" / "settings.yaml"


def load_settings(config_path: Path | str | None = None) -> Settings:
    """Load and validate settings from YAML."""
    path = Path(config_path) if config_path else _DEFAULT_CONFIG
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path) as f:
        raw = yaml.safe_load(f)
    return Settings.model_validate(raw)


# Module-level singleton (lazy)
_settings: Settings | None = None


def get_settings(config_path: Path | str | None = None) -> Settings:
    """Get or create the global settings singleton."""
    global _settings
    if _settings is None:
        _settings = load_settings(config_path)
    return _settings
