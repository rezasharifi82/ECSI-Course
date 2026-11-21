"""Tests for src/benchmarks.py.

The naive references below are deliberately written as scalar loops. They are
the independent check that the vectorized implementations in src/benchmarks.py
compute the formulas, not just a second copy of the same numpy code.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.benchmarks import (
    BENCHMARKS,
    all_benchmarks,
    get_benchmark,
    penalty_term,
)


def naive_evaluate(benchmark_id: str, point: np.ndarray) -> float:
    x = [float(value) for value in point]
    n = len(x)

    if benchmark_id == "F1":
        return sum(value * value for value in x)

    if benchmark_id == "F3":
        total = 0.0
        prefix = 0.0
        for value in x:
            prefix += value
            total += prefix * prefix
        return total

    if benchmark_id == "F5":
        return sum(
            100.0 * (x[i + 1] - x[i] ** 2) ** 2 + (x[i] - 1.0) ** 2
            for i in range(n - 1)
        )

    if benchmark_id == "F6":
        return sum(math.floor(value + 0.5) ** 2 for value in x)

    if benchmark_id == "F8":
        return sum(-value * math.sin(math.sqrt(abs(value))) for value in x)

    if benchmark_id == "F9":
        return sum(
            value * value - 10.0 * math.cos(2.0 * math.pi * value) + 10.0
            for value in x
        )

    if benchmark_id == "F10":
        mean_square = sum(value * value for value in x) / n
        mean_cosine = sum(math.cos(2.0 * math.pi * value) for value in x) / n
        return (
            -20.0 * math.exp(-0.2 * math.sqrt(mean_square))
            - math.exp(mean_cosine)
            + 20.0
            + math.e
        )

    if benchmark_id == "F11":
        product = math.prod(
            math.cos(value / math.sqrt(i)) for i, value in enumerate(x, start=1)
        )
        return sum(value * value for value in x) / 4000.0 - product + 1.0

    if benchmark_id == "F12":
        y = [1.0 + (value + 1.0) / 4.0 for value in x]
        total = 10.0 * math.sin(math.pi * y[0]) ** 2
        for i in range(n - 1):
            total += (y[i] - 1.0) ** 2 * (
                1.0 + 10.0 * math.sin(math.pi * y[i + 1]) ** 2
            )
        total += (y[-1] - 1.0) ** 2
        penalty = 0.0
        for value in x:
            if value > 10.0:
                penalty += 100.0 * (value - 10.0) ** 4
            elif value < -10.0:
                penalty += 100.0 * (-value - 10.0) ** 4
        return (math.pi / n) * total + penalty

    if benchmark_id == "F16":
        if n != 2:
            raise ValueError("F16 is defined only for n=2")
        x_1, x_2 = x
        return (
            4.0 * x_1**2
            - 2.1 * x_1**4
            + x_1**6 / 3.0
            + x_1 * x_2
            - 4.0 * x_2**2
            + 4.0 * x_2**4
        )

    raise ValueError(f"no naive reference for {benchmark_id}")


@pytest.mark.parametrize("benchmark_id", list(BENCHMARKS))
def test_optimum_value(benchmark_id: str) -> None:
    benchmark = BENCHMARKS[benchmark_id]
    n = benchmark.fixed_dimension or 10
    tolerance = 1e-3 * n if benchmark_id == "F8" else 1e-4 if benchmark_id == "F16" else 1e-6
    for point in benchmark.optima(n):
        value = benchmark.evaluate(point)
        assert abs(value - benchmark.f_star(n)) <= tolerance


@pytest.mark.parametrize("benchmark_id", list(BENCHMARKS))
def test_single_and_batch_shapes(benchmark_id: str) -> None:
    benchmark = BENCHMARKS[benchmark_id]
    n = benchmark.fixed_dimension or 5
    lo, hi = benchmark.bounds(n)
    point = np.full(n, (lo[0] + hi[0]) / 2.0)

    single = benchmark.evaluate(point)
    assert np.shape(single) == ()

    batch = benchmark.evaluate(np.vstack([point, point]))
    assert batch.shape == (2,)
    assert single == pytest.approx(batch[0])
    assert batch[0] == pytest.approx(batch[1])

    with pytest.raises(ValueError):
        benchmark.evaluate(np.zeros((2, n, 1)))


@pytest.mark.parametrize(
    ("benchmark_id", "point", "expected"),
    [
        # F1: 1^2 + 2^2 = 5; -1^2 + 1^2 = 2.
        ("F1", [1.0, 2.0], 5.0),
        ("F1", [-1.0, 1.0], 2.0),
        # F3: cumsum(1,2) = (1,3), 1^2 + 3^2 = 10.
        ("F3", [1.0, 2.0], 10.0),
        # F3: cumsum(1,-1) = (1,0), 1^2 + 0^2 = 1.
        ("F3", [1.0, -1.0], 1.0),
        # F5: (x2 - x1^2) = 0, (x1 - 1)^2 = 0.
        ("F5", [1.0, 1.0], 0.0),
        # F5: (0 - 0)^2 term and (0 - 1)^2 = 1.
        ("F5", [0.0, 0.0], 1.0),
        # F5: 100*(1 - 0)^2 + (0 - 1)^2 = 101.
        ("F5", [0.0, 1.0], 101.0),
        # F6: floor(0.99) = 0, floor(0) = 0.
        ("F6", [0.49, -0.5], 0.0),
        # F6: floor(1.0) = 1 twice, 1^2 + 1^2 = 2.
        ("F6", [0.5, 0.5], 2.0),
        # F6: floor(1.9) = 1, floor(2.1) = 2, 1^2 + 2^2 = 5.
        ("F6", [1.4, 1.6], 5.0),
        # F8: -1*sin(1) - 1*sin(1) = -2 sin(1).
        ("F8", [1.0, 1.0], -2.0 * math.sin(1.0)),
        # F8: -(-1)*sin(1) twice = +2 sin(1).
        ("F8", [-1.0, -1.0], 2.0 * math.sin(1.0)),
        # F9: (1 - 10 cos(2pi) + 10) = 1, twice.
        ("F9", [1.0, 1.0], 2.0),
        # F9: (0.25 - 10 cos(pi) + 10) = 20.25, twice.
        ("F9", [0.5, 0.5], 40.5),
        # F10: at zero, -20 - exp(1) + 20 + e = 0.
        ("F10", [0.0, 0.0], 0.0),
        # F10: mean square 1, mean cos 1, -20 exp(-0.2) - e + 20 + e.
        ("F10", [1.0, 1.0], 20.0 * (1.0 - math.exp(-0.2))),
        # F10: mean square 0.5, mean cos 1, -20 exp(-0.2/sqrt(2)) + 20.
        ("F10", [1.0, 0.0], 20.0 * (1.0 - math.exp(-0.2 / math.sqrt(2.0)))),
        # F11: sum squares 2, product cos(0)*cos(1) = cos(1).
        ("F11", [0.0, math.sqrt(2.0)], 1.0005 - math.cos(1.0)),
        # F11: sum squares 1, product cos(1)*cos(0) = cos(1).
        ("F11", [1.0, 0.0], 1.00025 - math.cos(1.0)),
        # F12: y=(1,1), every term is zero.
        ("F12", [-1.0, -1.0], 0.0),
        # F12: y=(1.25,1.25). term1=5, term2=0.0625*6=0.375, term3=0.0625.
        ("F12", [0.0, 0.0], (math.pi / 2.0) * (5.0 + 0.375 + 0.0625)),
        # F12: y=(1.5,1.5). term1=10, term2=0.25*11=2.75, term3=0.25.
        ("F12", [1.0, 1.0], (math.pi / 2.0) * (10.0 + 2.75 + 0.25)),
        # F16: 4 - 2.1 + 1/3 + 1 - 4 + 4.
        ("F16", [1.0, 1.0], 4.0 - 2.1 + 1.0 / 3.0 + 1.0 - 4.0 + 4.0),
        # F16: both terms vanish at the origin.
        ("F16", [0.0, 0.0], 0.0),
    ],
)
def test_hand_computed_values(
    benchmark_id: str, point: list[float], expected: float
) -> None:
    benchmark = BENCHMARKS[benchmark_id]
    assert benchmark.evaluate(np.array(point, dtype=float)) == pytest.approx(
        expected, rel=1e-12, abs=1e-12
    )


@pytest.mark.parametrize("benchmark_id", list(BENCHMARKS))
def test_vectorized_matches_naive(benchmark_id: str) -> None:
    benchmark = BENCHMARKS[benchmark_id]
    n_values = (benchmark.fixed_dimension,) if benchmark.fixed_dimension else (2, 10)
    rng = np.random.default_rng(20261120)
    for n in n_values:
        lo, hi = benchmark.bounds(n)
        points = rng.uniform(lo, hi, size=(100, n))
        vectorized = benchmark.evaluate(points)
        naive = np.array([naive_evaluate(benchmark_id, point) for point in points])
        np.testing.assert_allclose(vectorized, naive, rtol=1e-10, atol=1e-10)


def test_f12_penalty_is_zero_inside_and_positive_outside() -> None:
    x = np.array([-11.0, -10.0, -9.999, 0.0, 9.999, 10.0, 11.0])
    penalty = penalty_term(x, 10.0, 100.0, 4.0)
    np.testing.assert_allclose(penalty, [100.0, 0.0, 0.0, 0.0, 0.0, 0.0, 100.0], rtol=0.0, atol=0.0)

    batch = penalty_term(np.zeros((3, 4)), 10.0, 100.0, 4.0)
    assert batch.shape == (3, 4)
    assert np.all(batch == 0.0)


def test_f11_uses_sqrt_i_starting_at_one() -> None:
    benchmark = BENCHMARKS["F11"]
    # Correct denominator for x_2 is sqrt(2), so x_2/sqrt(2)=1 and the product
    # is cos(1). A denominator sqrt(3) or an index starting at 0 would differ.
    point = np.array([0.0, math.sqrt(2.0)])
    expected = 1.0 + 2.0 / 4000.0 - math.cos(1.0)
    assert benchmark.evaluate(point) == pytest.approx(expected, rel=1e-12, abs=1e-12)

    single_variable = np.array([1.0])
    assert benchmark.evaluate(single_variable) == pytest.approx(
        1.0 + 1.0 / 4000.0 - math.cos(1.0), rel=1e-12, abs=1e-12
    )


def test_f3_is_the_cumulative_sum_form() -> None:
    benchmark = BENCHMARKS["F3"]
    point = np.array([1.0, 2.0, 3.0])
    # cumsum = (1, 3, 6); 1 + 9 + 36 = 46. The sum of squares of x is only 14.
    assert benchmark.evaluate(point) == pytest.approx(46.0)


def test_f6_optimum_plateau() -> None:
    benchmark = BENCHMARKS["F6"]
    for value in (0.0, 0.49, -0.5):
        assert benchmark.evaluate(np.full(10, value)) == pytest.approx(0.0)
    # At 0.5 the floor is 1, so the value is 10 for n=10.
    assert benchmark.evaluate(np.full(10, 0.5)) == pytest.approx(10.0)


def test_f16_has_two_optima_and_fixed_dimension() -> None:
    benchmark = BENCHMARKS["F16"]
    assert benchmark.dimensions() == (2,)
    optima = benchmark.optima(2)
    assert len(optima) == 2
    for point in optima:
        assert benchmark.evaluate(point) == pytest.approx(
            benchmark.f_star(2), rel=0.0, abs=1e-4
        )

    with pytest.raises(ValueError):
        benchmark.evaluate(np.zeros(3))
    with pytest.raises(ValueError):
        benchmark.bounds(3)


def test_properties_and_dimension_rules() -> None:
    assert BENCHMARKS["F8"].separable is True
    assert BENCHMARKS["F9"].separable is True
    assert BENCHMARKS["F3"].separable is False
    assert BENCHMARKS["F1"].optimum_at_center is True
    assert BENCHMARKS["F5"].optimum_at_center is False
    assert BENCHMARKS["F16"].optimum_location == "near_center"
    assert BENCHMARKS["F1"].dimensions() == (10, 30, 50)
    assert BENCHMARKS["F16"].dimensions() == (2,)

    for benchmark in all_benchmarks():
        for n in benchmark.dimensions():
            lo, hi = benchmark.bounds(n)
            assert lo.shape == (n,)
            assert hi.shape == (n,)
            assert np.all(lo < hi)
            assert np.all(lo == benchmark.lo)
            assert np.all(hi == benchmark.hi)


def test_unknown_benchmark_fails_loudly() -> None:
    with pytest.raises(KeyError, match="Unknown benchmark"):
        get_benchmark("F99")
