"""Binary-coded generational GA with 1-point crossover and bit-flip mutation.

The objective is minimized. Selection is a binary tournament, which is
comparison-based, so no fitness transformation is needed. In expectation a
size-2 tournament is the same as linear ranking with bias 2.0 (Whitley 1994,
Section 10.1).
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np


class GAResult(NamedTuple):
    best_so_far: np.ndarray
    best_value: float
    best_x: np.ndarray
    n_evals_used: int


def _check_bits_per_var(bits_per_var: np.ndarray) -> tuple[np.ndarray, int]:
    bits_per_var = np.asarray(bits_per_var, dtype=int)
    if bits_per_var.ndim != 1:
        raise ValueError(f"bits_per_var must be 1-D, got shape {bits_per_var.shape}")
    if np.any(bits_per_var < 1):
        raise ValueError(f"every variable needs at least one bit, got {bits_per_var}")
    return bits_per_var, int(bits_per_var.sum())


def decode(
    bits: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    bits_per_var: np.ndarray,
) -> np.ndarray:
    """Decode rows of bits into real variables with x = lo + (hi-lo)*int/(2^b-1)."""
    bits_per_var, total_bits = _check_bits_per_var(bits_per_var)
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    bits = np.asarray(bits)
    if bits.ndim != 2:
        raise ValueError(f"bits must have shape (pop, sum(bits_per_var)), got {bits.shape}")
    if bits.shape[1] != total_bits:
        raise ValueError(f"bits has {bits.shape[1]} columns, expected {total_bits}")
    if lo.shape != hi.shape or lo.shape != bits_per_var.shape:
        raise ValueError("lo, hi, and bits_per_var must have the same length")

    values = np.empty((bits.shape[0], len(bits_per_var)), dtype=float)
    start = 0
    for variable, width in enumerate(bits_per_var):
        stop = start + width
        weights = 2 ** np.arange(width - 1, -1, -1, dtype=np.int64)
        integers = bits[:, start:stop].astype(np.int64) @ weights
        denominator = 2**width - 1
        values[:, variable] = lo[variable] + (hi[variable] - lo[variable]) * integers / denominator
        start = stop
    return values


def encode(
    values: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    bits_per_var: np.ndarray,
) -> np.ndarray:
    """Encode real variables as rows of bits, most significant bit first."""
    bits_per_var, total_bits = _check_bits_per_var(bits_per_var)
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    values = np.asarray(values, dtype=float)
    if values.ndim != 2:
        raise ValueError(f"values must have shape (pop, n), got {values.shape}")
    if values.shape[1] != len(bits_per_var):
        raise ValueError(f"values has {values.shape[1]} columns, expected {len(bits_per_var)}")
    if lo.shape != hi.shape or lo.shape != bits_per_var.shape:
        raise ValueError("lo, hi, and bits_per_var must have the same length")
    if np.any(values < lo - 1e-12) or np.any(values > hi + 1e-12):
        raise ValueError("values must lie inside the per-variable bounds")

    bits = np.empty((values.shape[0], total_bits), dtype=np.uint8)
    start = 0
    for variable, width in enumerate(bits_per_var):
        stop = start + width
        denominator = 2**width - 1
        scaled = (values[:, variable] - lo[variable]) / (hi[variable] - lo[variable])
        integers = np.rint(scaled * denominator).astype(np.int64)
        integers = np.clip(integers, 0, denominator)
        shifts = np.arange(width - 1, -1, -1, dtype=np.int64)
        bits[:, start:stop] = ((integers[:, None] >> shifts[None, :]) & 1).astype(np.uint8)
        start = stop
    return bits


def tournament_select(objectives: np.ndarray, rng: np.random.Generator, n_parents: int) -> np.ndarray:
    """Return indices of n_parents tournament winners, sampled with replacement."""
    objectives = np.asarray(objectives, dtype=float)
    if objectives.ndim != 1:
        raise ValueError(f"objectives must be 1-D, got shape {objectives.shape}")
    if n_parents < 1:
        raise ValueError(f"n_parents must be positive, got {n_parents}")

    first = rng.integers(0, len(objectives), size=n_parents)
    second = rng.integers(0, len(objectives), size=n_parents)
    first_value = objectives[first]
    second_value = objectives[second]
    tie = first_value == second_value
    first_wins = first_value < second_value
    choose_first_on_tie = rng.random(n_parents) < 0.5
    winners = np.where(
        tie,
        np.where(choose_first_on_tie, first, second),
        np.where(first_wins, first, second),
    )
    return winners


def crossover_cuts(
    n_pairs: int, length: int, pc: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Draw per-pair crossover decisions and cut points in 1..length-1."""
    if length < 2:
        raise ValueError(f"1-point crossover needs length >= 2, got {length}")
    do_cross = rng.random(n_pairs) < pc
    cuts = rng.integers(1, length, size=n_pairs)
    return do_cross, cuts


def swap_tails(
    first: np.ndarray, second: np.ndarray, cuts: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Swap the tails after each cut. Bits before the cut are left in place."""
    length = first.shape[1]
    if second.shape != first.shape:
        raise ValueError("first and second must have the same shape")
    if len(cuts) != first.shape[0]:
        raise ValueError("one cut per parent pair is required")
    if np.any(cuts < 1) or np.any(cuts >= length):
        raise ValueError(f"cuts must lie in 1..{length - 1}")
    mask = np.arange(length)[None, :] >= cuts[:, None]
    return np.where(mask, second, first), np.where(mask, first, second)


def one_point_crossover(
    parents: np.ndarray, pc: float, rng: np.random.Generator
) -> np.ndarray:
    """Shuffle parents, pair consecutive rows, and recombine with probability pc."""
    parents = np.asarray(parents)
    if parents.ndim != 2:
        raise ValueError(f"parents must have shape (even, L), got {parents.shape}")
    if parents.shape[0] % 2 != 0:
        raise ValueError(f"an even number of parents is required, got {parents.shape[0]}")

    n_pairs = parents.shape[0] // 2
    order = rng.permutation(parents.shape[0])
    shuffled = parents[order]
    first = shuffled[0::2]
    second = shuffled[1::2]
    do_cross, cuts = crossover_cuts(n_pairs, parents.shape[1], pc, rng)
    recombined_first, recombined_second = swap_tails(first, second, cuts)

    offspring = np.empty_like(parents)
    offspring[0::2] = np.where(do_cross[:, None], recombined_first, first)
    offspring[1::2] = np.where(do_cross[:, None], recombined_second, second)
    return offspring


def bit_flip_mutation(bits: np.ndarray, pm: float, rng: np.random.Generator) -> np.ndarray:
    """Flip each bit independently with probability pm."""
    bits = np.asarray(bits)
    if not 0.0 <= pm <= 1.0:
        raise ValueError(f"pm must lie in [0, 1], got {pm}")
    flips = rng.random(bits.shape) < pm
    return np.bitwise_xor(bits, flips.astype(bits.dtype))


def _evaluate(objective, values: np.ndarray, expected: int) -> np.ndarray:
    evaluated = np.asarray(objective(values), dtype=float)
    if evaluated.shape != (expected,):
        raise ValueError(f"objective returned shape {evaluated.shape}, expected {(expected,)}")
    return evaluated


def run_ga(
    objective,
    lo: np.ndarray,
    hi: np.ndarray,
    bits_per_var: np.ndarray,
    pop_size: int,
    pc: float,
    pm: float,
    max_evals: int,
    rng: np.random.Generator,
) -> GAResult:
    """Run the GA with an exact budget of max_evals objective evaluations.

    Initialization counts toward the budget. The elite is copied without
    re-evaluation. If the last generation does not fit, only the offspring that
    fit are evaluated; the elite is still kept. The returned best_so_far has
    length max_evals and records the best value after each evaluation.
    """
    pop_size = int(pop_size)
    max_evals = int(max_evals)
    if pop_size < 2:
        raise ValueError(f"pop_size must be at least 2, got {pop_size}")
    if max_evals < 1:
        raise ValueError(f"max_evals must be positive, got {max_evals}")
    if not 0.0 <= pc <= 1.0:
        raise ValueError(f"pc must lie in [0, 1], got {pc}")
    if not 0.0 <= pm <= 1.0:
        raise ValueError(f"pm must lie in [0, 1], got {pm}")

    bits_per_var, total_bits = _check_bits_per_var(bits_per_var)
    n_initial = min(pop_size, max_evals)
    bits = rng.integers(0, 2, size=(n_initial, total_bits), dtype=np.uint8)
    population_x = decode(bits, lo, hi, bits_per_var)
    objectives = _evaluate(objective, population_x, n_initial)
    n_evals_used = n_initial

    best_so_far = np.empty(max_evals, dtype=float)
    best_so_far[:n_initial] = np.minimum.accumulate(objectives)
    best_index = int(np.argmin(objectives))
    best_value = float(objectives[best_index])
    best_x = population_x[best_index].copy()

    while n_evals_used < max_evals:
        elite_index = int(np.argmin(objectives))
        elite_bits = bits[elite_index].copy()
        elite_value = float(objectives[elite_index])

        n_offspring = pop_size - 1
        n_pairs = (n_offspring + 1) // 2
        parent_indices = tournament_select(objectives, rng, 2 * n_pairs)
        parents = bits[parent_indices]
        offspring = one_point_crossover(parents, pc, rng)
        offspring = offspring[:n_offspring]
        offspring = bit_flip_mutation(offspring, pm, rng)

        remaining = max_evals - n_evals_used
        n_to_evaluate = min(n_offspring, remaining)
        offspring = offspring[:n_to_evaluate]
        offspring_x = decode(offspring, lo, hi, bits_per_var)
        offspring_values = _evaluate(objective, offspring_x, n_to_evaluate)

        start = n_evals_used
        n_evals_used += n_to_evaluate
        best_so_far[start:n_evals_used] = np.minimum(
            np.minimum.accumulate(offspring_values), best_so_far[start - 1]
        )

        local_best = int(np.argmin(offspring_values))
        if offspring_values[local_best] < best_value:
            best_value = float(offspring_values[local_best])
            best_x = offspring_x[local_best].copy()

        bits = np.vstack([elite_bits[None, :], offspring])
        objectives = np.concatenate([[elite_value], offspring_values])

    return GAResult(
        best_so_far=best_so_far,
        best_value=best_value,
        best_x=best_x,
        n_evals_used=n_evals_used,
    )
