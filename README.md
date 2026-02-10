# Bitcoin 14-Day Price Prediction

A machine learning ensemble system for predicting Bitcoin prices 14 days ahead using multiple models and data sources.

## Features

- **Multi-source data collection**: yfinance (BTC/macro), Fear & Greed Index, CoinMetrics, BGEometrics
- **Ensemble modeling**: ARIMA, XGBoost, LightGBM with Ridge meta-learner
- **Walk-forward validation**: Time-series cross-validation with 14-day embargo
- **Technical indicators**: MACD, RSI, Bollinger Bands, ATR, Stochastic
- **On-chain metrics**: MVRV, SOPR, CDD, Puell Multiple
- **Backtesting framework**: Performance evaluation with realistic fees

## Project Structure

```
bitcoin/
├── config/           # Configuration files (settings.yaml)
├── data/
│   ├── raw/          # Cached API responses
│   ├── processed/    # Feature-engineered datasets
│   ├── models/       # Trained model artifacts
│   └── results/      # Predictions, metrics, plots
├── scripts/          # Entry points for training, prediction, backtesting
├── src/
│   ├── data/         # Data collection modules
│   ├── features/     # Feature engineering
│   ├── models/       # Model implementations
│   ├── ensemble/     # Stacking ensemble
│   └── validation/   # Walk-forward CV
└── tests/            # Unit and integration tests
```

## Requirements

- Python 3.12
- Dependencies managed via `pyproject.toml`
- macOS users: `brew install libomp` (required for XGBoost)

## Installation

```bash
# Create virtual environment
uv venv --python python3.12 .venv
source .venv/bin/activate

# Install dependencies
pip install -e .
```

## Usage

### Quick Start

```bash
# Run the fast pipeline (ARIMA + XGBoost + LightGBM)
python scripts/run_fast.py

# Run backtesting
python scripts/backtest.py
```

### Step-by-Step

```bash
# 1. Fetch data from all sources
python scripts/fetch_data.py

# 2. Train base models
python scripts/train_base_models.py

# 3. Train ensemble
python scripts/train_ensemble.py

# 4. Generate predictions
python scripts/predict.py
```

## Configuration

All settings are in `config/settings.yaml`:
- Data sources and date ranges
- Feature engineering parameters
- Model hyperparameters
- Validation strategy
- Backtesting rules

## Model Architecture

1. **Base Models**: Each outputs (n_samples, 14) log-return predictions
   - ARIMA: Statistical baseline
   - XGBoost: Gradient boosting with Optuna HPO
   - LightGBM: Fast gradient boosting

2. **Meta-Learner**: Ridge regression stacks base model predictions

3. **Time Alignment**: BTC-USD is the clock; all sources merged via backward fill

## Performance Notes

- Predictions clipped to ±0.3 to prevent extrapolation
- Longer horizons weighted higher in signal generation
- 5% stop-loss / 10% take-profit works best for BTC daily trading
- min_hold_days=3 reduces whipsaw

## Testing

```bash
pytest tests/
```

## License

MIT
