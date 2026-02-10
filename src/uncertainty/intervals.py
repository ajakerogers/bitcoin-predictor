"""Aggregate prediction intervals from multiple sources."""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)


class IntervalAggregator:
    """Combine intervals from TFT/N-HiTS/Chronos quantiles + CQR."""

    @staticmethod
    def aggregate(
        intervals: list[tuple[np.ndarray, np.ndarray]],
        method: str = "mean",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Aggregate multiple (lower, upper) interval pairs.

        Args:
            intervals: List of (lower, upper) arrays, each (n, 14).
            method: 'mean' (average bounds), 'widest' (max width), 'tightest' (min width).

        Returns:
            Aggregated (lower, upper) tuple.
        """
        if not intervals:
            raise ValueError("No intervals to aggregate")

        if len(intervals) == 1:
            return intervals[0]

        lowers = np.stack([lo for lo, _ in intervals])  # (k, n, 14)
        uppers = np.stack([up for _, up in intervals])

        if method == "mean":
            agg_lower = np.mean(lowers, axis=0)
            agg_upper = np.mean(uppers, axis=0)
        elif method == "widest":
            agg_lower = np.min(lowers, axis=0)
            agg_upper = np.max(uppers, axis=0)
        elif method == "tightest":
            agg_lower = np.max(lowers, axis=0)
            agg_upper = np.min(uppers, axis=0)
        else:
            raise ValueError(f"Unknown method: {method}")

        # Ensure lower <= upper
        swap_mask = agg_lower > agg_upper
        if swap_mask.any():
            midpoint = (agg_lower + agg_upper) / 2
            agg_lower = np.where(swap_mask, midpoint, agg_lower)
            agg_upper = np.where(swap_mask, midpoint, agg_upper)

        logger.info(
            f"Aggregated {len(intervals)} interval sources (method={method}), "
            f"avg width={np.mean(agg_upper - agg_lower):.6f}"
        )

        return agg_lower, agg_upper

    @staticmethod
    def from_quantiles(
        quantile_preds: dict[float, np.ndarray],
        lower_q: float = 0.1,
        upper_q: float = 0.9,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Extract intervals from quantile predictions.

        Args:
            quantile_preds: {quantile: (n, 14)} dict from predict_quantiles().
            lower_q: Lower quantile level.
            upper_q: Upper quantile level.

        Returns:
            (lower, upper) arrays.
        """
        if lower_q not in quantile_preds or upper_q not in quantile_preds:
            available = sorted(quantile_preds.keys())
            raise ValueError(
                f"Requested quantiles ({lower_q}, {upper_q}) not available. "
                f"Available: {available}"
            )

        return quantile_preds[lower_q], quantile_preds[upper_q]
