.PHONY: install test lint fetch train-base train-ensemble predict backtest pipeline clean

install:
	pip install -e ".[dev,chronos]"

test:
	pytest tests/ -v --tb=short

test-fast:
	pytest tests/ -v --tb=short -m "not slow and not integration"

lint:
	ruff check src/ tests/
	ruff format --check src/ tests/

format:
	ruff format src/ tests/
	ruff check --fix src/ tests/

fetch:
	python scripts/fetch_data.py

train-base:
	python scripts/train_base_models.py

train-ensemble:
	python scripts/train_ensemble.py

predict:
	python scripts/predict.py

backtest:
	python scripts/backtest.py

pipeline:
	python scripts/run_pipeline.py

clean:
	rm -rf data/raw/*.parquet data/processed/*.parquet data/models/* data/results/*
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
