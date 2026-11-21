"""Tests for the pure statistics helpers in src/stats.py."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.stats import (
    comparison_direction,
    gap_ratio,
    holm_adjust,
    success_threshold,
)


def test_success_threshold_uses_absolute_at_zero():
    assert success_threshold(0.0) == 1e-2
    assert success_threshold(-0.0) == 1e-2


def test_success_threshold_uses_one_percent_otherwise():
    assert success_threshold(100.0) == 1.0
    assert success_threshold(-50.0) == 0.5
    assert success_threshold(1.0) == 0.01


def test_comparison_direction_basic():
    assert comparison_direction(0.0, 1.0) == "win"
    assert comparison_direction(1.0, 0.0) == "loss"
    assert comparison_direction(1.0, 1.0) == "tie"
    assert comparison_direction(0.5, 1.0) == "win"


def test_comparison_direction_tolerates_tiny_differences():
    assert comparison_direction(1.0, 1.0 + 1e-15) == "tie"
    assert comparison_direction(1.0, 1.0 - 1e-15) == "tie"


def test_gap_ratio_basic():
    assert gap_ratio(0.5, 1.0) == 0.5
    assert gap_ratio(2.0, 1.0) == 2.0
    assert gap_ratio(0.0, 1.0) == 0.0


def test_gap_ratio_zero_baseline_is_one_when_level_also_zero():
    assert gap_ratio(0.0, 0.0) == 1.0
    assert gap_ratio(1e-15, 1e-15) == 1.0


def test_gap_ratio_zero_baseline_is_infinite_when_level_is_not():
    assert math.isinf(gap_ratio(1.0, 0.0))
    assert gap_ratio(1.0, 0.0) == np.inf


def test_holm_adjust_empty():
    result = holm_adjust(np.array([]))
    assert result.shape == (0,)


def test_holm_adjust_single_value():
    result = holm_adjust(np.array([0.03]))
    assert result[0] == pytest.approx(0.03)


def test_holm_adjust_caps_at_one():
    result = holm_adjust(np.array([0.5, 0.6]))
    assert np.all(result <= 1.0)
    assert result.max() == 1.0


def test_holm_adjust_monotone_order():
    pvalues = np.array([0.01, 0.04, 0.03])
    result = holm_adjust(pvalues)
    assert result[0] == pytest.approx(0.03)
    assert result[2] == pytest.approx(0.06)
    assert result[1] == pytest.approx(0.06)


def test_holm_adjust_preserves_input_order():
    pvalues = np.array([0.04, 0.01, 0.03])
    result = holm_adjust(pvalues)
    assert result.shape == (3,)
    assert result[1] < result[0]
    assert result[1] < result[2]


def test_holm_adjust_rejects_non_finite():
    with pytest.raises(ValueError):
        holm_adjust(np.array([0.1, np.nan]))
    with pytest.raises(ValueError):
        holm_adjust(np.array([0.1, np.inf]))


def test_holm_adjust_does_not_mutate_input():
    original = np.array([0.01, 0.04, 0.03])
    copy = original.copy()
    holm_adjust(original)
    np.testing.assert_array_equal(original, copy)


def test_holm_adjust_standard_example():
    result = holm_adjust(np.array([0.01, 0.04, 0.03]))
    expected = np.array([0.03, 0.06, 0.06])
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)
