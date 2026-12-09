"""Binary-coded and real-coded generational GAs with an identical skeleton.

Shared protocol (HW1): population 100, binary tournament selection (k=2),
1-elitism (elite copied, never re-evaluated), and an exact evaluation budget
that counts the initial population. A generation evaluates at most the
remaining budget, so every run uses exactly max_evals objective calls.

Binary: 16 bits/variable, 1-point crossover pc=0.8, bit-flip pm=1/L
(HW1 baseline, unchanged). Real: SBX pc=0.9 eta_c=5 (per-variable prob.
0.5), polynomial mutation pm=1/n eta_m=20.

Both return (best_so_far[eval-indexed, length max_evals], best_value, best_x).
"""

from __future__ import annotations

import numpy as np

from operators import (
    bit_flip_mutation,
    decode_bits,
    one_point_crossover_bits,
    polynomial_mutation,
    sbx_bounded,
    tournament_select,
    uniform_select,
)

POP_SIZE = 100
MAX_EVALS = 10_000
BITS_PER_VARIABLE = 16
BINARY_PC = 0.8
REAL_PC = 0.9
REAL_PC_VAR = 0.5
ETA_C = 5
ETA_M = 20


def _select(objectives, rng, n_parents, selection):
    if selection == "tournament":
        return tournament_select(objectives, rng, n_parents, k=2)
    if selection == "uniform":
        return uniform_select(len(objectives), rng, n_parents)
    raise ValueError(f"unknown selection {selection!r}")


def run_binary_ga(objective, lo, hi, rng, bits_per_variable=BITS_PER_VARIABLE,
                  pop_size=POP_SIZE, pc=BINARY_PC, max_evals=MAX_EVALS,
                  selection="tournament"):
    """HW1 binary GA. pm defaults to 1/L (one expected flip per chromosome)."""
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    n = len(lo)
    bits_per_var = np.full(n, bits_per_variable, dtype=int)
    total_bits = int(bits_per_var.sum())
    pm = 1.0 / total_bits
    n_initial = min(pop_size, max_evals)
    bits = rng.integers(0, 2, size=(n_initial, total_bits), dtype=np.uint8)
    pop_x = decode_bits(bits, lo, hi, bits_per_var)
    objectives = np.asarray(objective(pop_x), dtype=float)
    n_evals = n_initial
    best_so_far = np.empty(max_evals, dtype=float)
    best_so_far[:n_initial] = np.minimum.accumulate(objectives)
    bi = int(np.argmin(objectives))
    best_value, best_x = float(objectives[bi]), pop_x[bi].copy()
    while n_evals < max_evals:
        ei = int(np.argmin(objectives))
        elite_bits, elite_value = bits[ei].copy(), float(objectives[ei])
        n_off = pop_size - 1
        n_pairs = (n_off + 1) // 2
        parents = bits[_select(objectives, rng, 2 * n_pairs, selection)]
        offspring = one_point_crossover_bits(parents, pc, rng)[:n_off]
        offspring = bit_flip_mutation(offspring, pm, rng)
        n_to_eval = min(n_off, max_evals - n_evals)
        offspring = offspring[:n_to_eval]
        off_x = decode_bits(offspring, lo, hi, bits_per_var)
        off_vals = np.asarray(objective(off_x), dtype=float)
        start = n_evals
        n_evals += n_to_eval
        best_so_far[start:n_evals] = np.minimum(
            np.minimum.accumulate(off_vals), best_so_far[start - 1])
        li = int(np.argmin(off_vals))
        if off_vals[li] < best_value:
            best_value, best_x = float(off_vals[li]), off_x[li].copy()
        bits = np.vstack([elite_bits[None, :], offspring])
        objectives = np.concatenate([[elite_value], off_vals])
    return best_so_far, best_value, best_x


def run_real_ga(objective, lo, hi, rng, pop_size=POP_SIZE, pc=REAL_PC,
                pc_var=REAL_PC_VAR, eta_c=ETA_C, eta_m=ETA_M, pm=None,
                max_evals=MAX_EVALS, selection="tournament"):
    """Real-coded GA: chromosome is the real vector; SBX + polynomial mutation."""
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    n = len(lo)
    if pm is None:
        pm = 1.0 / n
    n_initial = min(pop_size, max_evals)
    pop = lo + (hi - lo) * rng.random((n_initial, n))
    objectives = np.asarray(objective(pop), dtype=float)
    n_evals = n_initial
    best_so_far = np.empty(max_evals, dtype=float)
    best_so_far[:n_initial] = np.minimum.accumulate(objectives)
    bi = int(np.argmin(objectives))
    best_value, best_x = float(objectives[bi]), pop[bi].copy()
    while n_evals < max_evals:
        ei = int(np.argmin(objectives))
        elite, elite_value = pop[ei].copy(), float(objectives[ei])
        n_off = pop_size - 1
        n_pairs = (n_off + 1) // 2
        parents = pop[_select(objectives, rng, 2 * n_pairs, selection)]
        order = rng.permutation(len(parents))
        shuffled = parents[order]
        p1, p2 = shuffled[0::2], shuffled[1::2]
        do_cross = rng.random(n_pairs) < pc
        c1 = p1.copy()
        c2 = p2.copy()
        if do_cross.any():
            x1, x2 = sbx_bounded(p1[do_cross], p2[do_cross], lo, hi, eta_c, rng, pc_var)
            c1[do_cross], c2[do_cross] = x1, x2
        offspring = np.empty((2 * n_pairs, n))
        offspring[0::2], offspring[1::2] = c1, c2
        offspring = offspring[:n_off]
        offspring = polynomial_mutation(offspring, lo, hi, eta_m, pm, rng)
        n_to_eval = min(n_off, max_evals - n_evals)
        offspring = offspring[:n_to_eval]
        off_vals = np.asarray(objective(offspring), dtype=float)
        start = n_evals
        n_evals += n_to_eval
        best_so_far[start:n_evals] = np.minimum(
            np.minimum.accumulate(off_vals), best_so_far[start - 1])
        li = int(np.argmin(off_vals))
        if off_vals[li] < best_value:
            best_value, best_x = float(off_vals[li]), offspring[li].copy()
        pop = np.vstack([elite[None, :], offspring])
        objectives = np.concatenate([[elite_value], off_vals])
    return best_so_far, best_value, best_x
