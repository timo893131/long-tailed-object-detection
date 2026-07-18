"""Tests for src.losses.class_balanced."""

import pytest

from src.data.class_stats import class_weights_from_counts
from src.losses.class_balanced import class_balanced_weights, focal_weight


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


class TestFocalWeight:
    def test_prob_zero_gives_weight_one(self):
        assert focal_weight(0.0, gamma=2.0) == pytest.approx(1.0)

    def test_prob_one_gives_weight_zero(self):
        assert focal_weight(1.0, gamma=2.0) == pytest.approx(0.0)

    def test_gamma_zero_gives_weight_one(self):
        assert focal_weight(0.5, gamma=0.0) == pytest.approx(1.0)

    def test_higher_confidence_gives_lower_weight(self):
        assert focal_weight(0.9, gamma=2.0) < focal_weight(0.1, gamma=2.0)

    def test_prob_below_zero_raises(self):
        with pytest.raises(ValueError, match="-0.1"):
            focal_weight(-0.1, gamma=2.0)

    def test_prob_above_one_raises(self):
        with pytest.raises(ValueError, match="1.1"):
            focal_weight(1.1, gamma=2.0)
