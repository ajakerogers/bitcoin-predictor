"""Tests for walk-forward cross-validation."""

import pandas as pd
import pytest

from src.validation.walk_forward import PurgedWalkForwardCV
from src.utils.config import WalkForwardConfig


class TestPurgedWalkForwardCV:
    @pytest.fixture
    def config(self):
        return WalkForwardConfig(
            min_train_days=200,
            n_splits=3,
            embargo_days=14,
            step_days=60,
        )

    def test_generates_correct_number_of_splits(self, synthetic_btc_data, config):
        cv = PurgedWalkForwardCV(config)
        splits = cv.split(synthetic_btc_data)
        assert len(splits) <= config.n_splits

    def test_no_overlap_between_train_and_val(self, synthetic_btc_data, config):
        cv = PurgedWalkForwardCV(config)
        splits = cv.split(synthetic_btc_data)

        for split in splits:
            # Train end + embargo should be <= val start
            gap = (split.val_start - split.train_end).days
            assert gap >= config.embargo_days

    def test_train_window_expands(self, synthetic_btc_data, config):
        cv = PurgedWalkForwardCV(config)
        splits = cv.split(synthetic_btc_data)

        if len(splits) >= 2:
            # All splits share the same train_start
            assert splits[0].train_start == splits[1].train_start
            # Later folds have later train_end
            assert splits[1].train_end > splits[0].train_end

    def test_get_train_val_returns_data(self, synthetic_btc_data, config):
        cv = PurgedWalkForwardCV(config)
        splits = cv.split(synthetic_btc_data)

        if splits:
            train, val = cv.get_train_val(synthetic_btc_data, splits[0])
            assert len(train) > 0
            assert len(val) > 0
            assert train.index.max() < val.index.min()
