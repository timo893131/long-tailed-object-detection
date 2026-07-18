"""Tests for src.losses.class_balanced."""

import pytest

from src.data.class_stats import class_weights_from_counts
from src.losses.class_balanced import class_balanced_weights


class TestClassBalancedWeights:
    def test_matches_class_weights_from_counts_in_index_order(self):
        class_counts = [23275, 1345, 3363, 5348]

        result = class_balanced_weights(class_counts, beta=0.999)

        expected = class_weights_from_counts(
            {i: n for i, n in enumerate(class_counts)}, beta=0.999
        )
        assert result == [expected[0], expected[1], expected[2], expected[3]]

    def test_single_class_gives_weight_one(self):
        result = class_balanced_weights([500])

        assert result == pytest.approx([1.0])

    def test_empty_sequence_raises(self):
        with pytest.raises(ValueError):
            class_balanced_weights([])

    def test_zero_count_raises(self):
        with pytest.raises(ValueError):
            class_balanced_weights([100, 0])
