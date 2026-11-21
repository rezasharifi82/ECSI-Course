"""Tests for src/ga.py.

The GA is small enough to test piece by piece. The budget tests use a counting
objective so that the exact number of evaluations is checked at the call site,
not inferred from the returned counter.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import chisquare

from src.benchmarks import BENCHMARKS
from src.ga import (
    bit_flip_mutation,
    crossover_cuts,
    decode,
    encode,
    one_point_crossover,
    run_ga,
    swap_tails,
    tournament_select,
)

SPHERE = BENCHMARKS["F1"]
RASTRIGIN = BENCHMARKS["F9"]


class CountingObjective:
    """Wrap a batch objective and count both calls and evaluated points."""

    def __init__(self, function):
        self.function = function
        self.calls = 0
        self.points = 0

    def __call__(self, values):
        values = np.asarray(values)
        self.calls += 1
        self.points += values.shape[0]
        return self.function(values)


def test_decode_uses_zero_and_all_ones_as_endpoints() -> None:
    lo = np.array([-100.0, -5.12, 0.5])
    hi = np.array([100.0, 5.12, 9.5])
    bits_per_var = np.array([16, 15, 14])
    total_bits = int(bits_per_var.sum())

    lower = np.zeros((1, total_bits), dtype=np.uint8)
    upper = np.ones((1, total_bits), dtype=np.uint8)

    np.testing.assert_array_equal(decode(lower, lo, hi, bits_per_var), lo[None, :])
    np.testing.assert_array_equal(decode(upper, lo, hi, bits_per_var), hi[None, :])


def test_decode_matches_the_formula_for_a_mixed_width_chromosome() -> None:
    lo = np.array([-1.0, 10.0])
    hi = np.array([1.0, 20.0])
    bits_per_var = np.array([4, 3])
    bits = np.array([[1, 0, 0, 0, 0, 1, 1]], dtype=np.uint8)
    # x1 integer 8 of 15 -> -1 + 2*8/15; x2 integer 3 of 7 -> 10 + 10*3/7.
    expected = np.array([[-1.0 + 2.0 * 8.0 / 15.0, 10.0 + 10.0 * 3.0 / 7.0]])
    np.testing.assert_allclose(decode(bits, lo, hi, bits_per_var), expected, rtol=0.0, atol=0.0)


def test_encode_decode_round_trip_on_every_grid_point() -> None:
    lo = np.array([-3.0, 0.0])
    hi = np.array([7.0, 1.0])
    bits_per_var = np.array([5, 4])
    total_bits = int(bits_per_var.sum())
    integers = np.arange(2**total_bits, dtype=np.int64)
    shifts = np.arange(total_bits - 1, -1, -1, dtype=np.int64)
    bits = ((integers[:, None] >> shifts[None, :]) & 1).astype(np.uint8)

    decoded = decode(bits, lo, hi, bits_per_var)
    np.testing.assert_array_equal(encode(decoded, lo, hi, bits_per_var), bits)


def test_encode_round_trip_is_within_one_resolution_step() -> None:
    rng = np.random.default_rng(7)
    lo = np.array([-100.0, -5.12])
    hi = np.array([100.0, 5.12])
    bits_per_var = np.array([16, 16])
    values = rng.uniform(lo, hi, size=(200, 2))

    decoded = decode(encode(values, lo, hi, bits_per_var), lo, hi, bits_per_var)
    resolution = (hi - lo) / (2**bits_per_var - 1)
    assert np.all(np.abs(decoded - values) <= resolution[None, :])


def test_decode_rejects_wrong_shapes() -> None:
    lo = np.zeros(2)
    hi = np.ones(2)
    bits_per_var = np.array([3, 3])
    with pytest.raises(ValueError):
        decode(np.zeros(6, dtype=np.uint8), lo, hi, bits_per_var)
    with pytest.raises(ValueError):
        decode(np.zeros((1, 5), dtype=np.uint8), lo, hi, bits_per_var)
    with pytest.raises(ValueError):
        decode(np.zeros((1, 6), dtype=np.uint8), lo, hi[:1], bits_per_var)


def test_tournament_prefers_the_better_of_two_distinct_values() -> None:
    rng = np.random.default_rng(11)
    # Two contestants: the better one (index 0) wins unless both draws hit
    # index 1, which happens with probability 1/4. So the empirical fraction of
    # index 0 is about 3/4.
    objectives = np.array([0.0, 1.0])
    winners = tournament_select(objectives, rng, 40_000)
    fraction_better = float(np.mean(winners == 0))
    assert abs(fraction_better - 0.75) < 0.02

    with pytest.raises(ValueError):
        tournament_select(objectives, rng, 0)
    with pytest.raises(ValueError):
        tournament_select(objectives[None, :], rng, 1)


def test_tournament_breaks_ties_uniformly() -> None:
    rng = np.random.default_rng(12)
    objectives = np.zeros(2)
    winners = tournament_select(objectives, rng, 40_000)
    fraction_first = np.mean(winners == 0)
    # 4 standard errors at n=40000 is about 0.01.
    assert abs(fraction_first - 0.5) < 0.01


def test_zero_rates_copy_the_tournament_winners() -> None:
    rng = np.random.default_rng(13)
    bits = rng.integers(0, 2, size=(12, 20), dtype=np.uint8)
    objectives = rng.random(12)
    winners = tournament_select(objectives, rng, 10)

    offspring = one_point_crossover(bits[winners], pc=0.0, rng=rng)
    offspring = bit_flip_mutation(offspring, pm=0.0, rng=rng)

    expected = sorted(map(tuple, bits[winners]))
    actual = sorted(map(tuple, offspring))
    assert actual == expected


def test_swap_tails_preserves_the_two_bit_multiset_per_column() -> None:
    rng = np.random.default_rng(14)
    first = rng.integers(0, 2, size=(500, 16), dtype=np.uint8)
    second = rng.integers(0, 2, size=(500, 16), dtype=np.uint8)
    cuts = rng.integers(1, 16, size=500)

    out_first, out_second = swap_tails(first, second, cuts)

    before = np.sort(np.stack([first, second], axis=0), axis=0)
    after = np.sort(np.stack([out_first, out_second], axis=0), axis=0)
    np.testing.assert_array_equal(before, after)

    before_cut = np.arange(16)[None, :] < cuts[:, None]
    np.testing.assert_array_equal(out_first[before_cut], first[before_cut])
    np.testing.assert_array_equal(out_second[before_cut], second[before_cut])
    np.testing.assert_array_equal(out_first[~before_cut], second[~before_cut])
    np.testing.assert_array_equal(out_second[~before_cut], first[~before_cut])

    with pytest.raises(ValueError):
        swap_tails(first, second, np.zeros(500, dtype=int))
    with pytest.raises(ValueError):
        swap_tails(first, second, np.full(500, 16))


def test_one_point_crossover_rejects_odd_parent_counts() -> None:
    rng = np.random.default_rng(15)
    with pytest.raises(ValueError):
        one_point_crossover(np.zeros((5, 8), dtype=np.uint8), 0.8, rng)
    with pytest.raises(ValueError):
        crossover_cuts(10, 1, 1.0, rng)


def test_cut_points_are_uniform_over_one_to_length_minus_one() -> None:
    rng = np.random.default_rng(16)
    length = 16
    n_pairs = 200_000
    do_cross, cuts = crossover_cuts(n_pairs, length, pc=1.0, rng=rng)
    assert np.all(do_cross)
    counts = np.bincount(cuts, minlength=length)[1:length]
    expected = np.full(length - 1, n_pairs / (length - 1))
    result = chisquare(counts, expected)
    # A loose check: a correct generator fails at p < 1e-3 about once in 1000
    # tries. The seed is fixed, so the test is reproducible.
    assert result.pvalue > 1e-3


def test_crossover_probability_controls_actual_swaps() -> None:
    rng = np.random.default_rng(17)
    length = 8
    # Complementary parents: every row is all zeros or all ones, so a row that
    # mixes both bit values can only come from a recombination event.
    pool = np.zeros((100, length), dtype=np.uint8)
    pool[1::2] = 1

    without_crossing = one_point_crossover(pool, pc=0.0, rng=np.random.default_rng(18))
    assert sorted(map(tuple, pool)) == sorted(map(tuple, without_crossing))

    with_crossing = one_point_crossover(pool, pc=1.0, rng=rng)
    mixed_rows = np.any(with_crossing == 0, axis=1) & np.any(with_crossing == 1, axis=1)
    assert np.any(mixed_rows)


def test_mutation_rate_is_close_to_pm_over_a_million_bits() -> None:
    rng = np.random.default_rng(19)
    pm = 0.05
    bits = np.zeros((1000, 1000), dtype=np.uint8)
    mutated = bit_flip_mutation(bits, pm, rng)
    rate = float(np.mean(mutated))
    assert abs(rate - pm) / pm <= 0.02

    assert np.array_equal(bit_flip_mutation(bits, 0.0, rng), bits)
    assert np.array_equal(bit_flip_mutation(bits, 1.0, rng), 1 - bits)
    with pytest.raises(ValueError):
        bit_flip_mutation(bits, 1.1, rng)


@pytest.mark.parametrize("pop_size", [50, 100, 200])
def test_budget_is_exactly_10000_for_the_standard_populations(pop_size: int) -> None:
    lo, hi = SPHERE.bounds(10)
    objective = CountingObjective(SPHERE.evaluate)
    result = run_ga(
        objective,
        lo,
        hi,
        np.full(10, 16),
        pop_size=pop_size,
        pc=0.8,
        pm=1.0 / (16 * 10),
        max_evals=10_000,
        rng=np.random.default_rng(20 + pop_size),
    )
    assert result.n_evals_used == 10_000
    assert objective.points == 10_000
    assert result.best_so_far.shape == (10_000,)


@pytest.mark.parametrize(
    ("pop_size", "max_evals"),
    [(30, 100), (7, 50), (10, 5), (100, 1)],
)
def test_budget_is_exact_for_odd_and_truncated_generations(
    pop_size: int, max_evals: int
) -> None:
    lo, hi = SPHERE.bounds(3)
    objective = CountingObjective(SPHERE.evaluate)
    result = run_ga(
        objective,
        lo,
        hi,
        np.full(3, 8),
        pop_size=pop_size,
        pc=0.8,
        pm=1.0 / 24.0,
        max_evals=max_evals,
        rng=np.random.default_rng(30 + pop_size),
    )
    assert result.n_evals_used == max_evals
    assert objective.points == max_evals
    assert result.best_so_far.shape == (max_evals,)


def test_population_of_one_is_rejected() -> None:
    lo, hi = SPHERE.bounds(2)
    with pytest.raises(ValueError):
        run_ga(
            SPHERE.evaluate,
            lo,
            hi,
            np.full(2, 4),
            pop_size=1,
            pc=0.8,
            pm=0.1,
            max_evals=10,
            rng=np.random.default_rng(0),
        )


def test_same_seed_gives_identical_curves_and_different_seeds_do_not() -> None:
    lo, hi = RASTRIGIN.bounds(10)
    bits = np.full(10, 16)

    def run(seed: int):
        return run_ga(
            RASTRIGIN.evaluate,
            lo,
            hi,
            bits,
            pop_size=30,
            pc=0.8,
            pm=1.0 / 160.0,
            max_evals=1_000,
            rng=np.random.default_rng(seed),
        )

    first = run(123)
    second = run(123)
    other = run(124)

    np.testing.assert_array_equal(first.best_so_far, second.best_so_far)
    assert first.best_value == second.best_value
    np.testing.assert_array_equal(first.best_x, second.best_x)
    assert not np.array_equal(first.best_so_far, other.best_so_far)


def test_best_so_far_is_non_increasing_and_matches_the_final_best() -> None:
    lo, hi = RASTRIGIN.bounds(10)
    result = run_ga(
        RASTRIGIN.evaluate,
        lo,
        hi,
        np.full(10, 16),
        pop_size=40,
        pc=0.8,
        pm=1.0 / 160.0,
        max_evals=2_000,
        rng=np.random.default_rng(31),
    )

    assert np.all(np.diff(result.best_so_far) <= 0.0)
    assert result.best_so_far[-1] == result.best_value
    assert RASTRIGIN.evaluate(result.best_x) == pytest.approx(result.best_value, rel=1e-12, abs=1e-12)
    assert np.all(result.best_x >= lo) and np.all(result.best_x <= hi)


def test_ga_beats_uniform_random_search_on_sphere() -> None:
    lo, hi = SPHERE.bounds(10)
    bits = np.full(10, 16)
    budget = 10_000
    wins = 0
    for seed in range(20):
        ga_rng = np.random.default_rng(1000 + seed)
        result = run_ga(
            SPHERE.evaluate,
            lo,
            hi,
            bits,
            pop_size=100,
            pc=0.8,
            pm=1.0 / 160.0,
            max_evals=budget,
            rng=ga_rng,
        )
        random_points = ga_rng.uniform(lo, hi, size=(budget, 10))
        random_best = float(np.min(SPHERE.evaluate(random_points)))
        if result.best_value < random_best:
            wins += 1
    assert wins >= 18, f"GA beat random search in only {wins}/20 seeds"
