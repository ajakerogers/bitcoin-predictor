"""Fetch and merge all data sources."""

import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.pipeline import DataPipeline
from src.utils.config import load_settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    settings = load_settings()
    pipeline = DataPipeline(settings)
    df = pipeline.run()
    logger.info(f"Final dataset shape: {df.shape}")
    logger.info(f"Columns: {list(df.columns)}")
    logger.info(f"Date range: {df.index.min()} → {df.index.max()}")
    logger.info(f"Missing values:\n{df.isnull().sum()}")


if __name__ == "__main__":
    main()
