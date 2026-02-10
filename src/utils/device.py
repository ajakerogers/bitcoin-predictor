"""Device detection for PyTorch (MPS / CUDA / CPU)."""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)


def get_device() -> str:
    """Detect the best available PyTorch device.

    Returns 'mps' on Apple Silicon, 'cuda' if NVIDIA GPU available, else 'cpu'.
    """
    try:
        import torch
    except ImportError:
        logger.warning("PyTorch not installed — defaulting to CPU")
        return "cpu"

    if torch.backends.mps.is_available():
        # Enable MPS fallback for unsupported ops
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        logger.info("Using MPS (Apple Silicon GPU)")
        return "mps"

    if torch.cuda.is_available():
        logger.info("Using CUDA GPU")
        return "cuda"

    logger.info("Using CPU")
    return "cpu"


def get_accelerator() -> str:
    """Get NeuralForecast/PyTorch Lightning accelerator string."""
    device = get_device()
    if device == "mps":
        return "mps"
    if device == "cuda":
        return "gpu"
    return "cpu"
