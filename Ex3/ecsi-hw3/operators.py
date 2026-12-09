"""Variation and selection operators for the binary and real-coded GAs.

Binary operators (tournament_select, one_point_crossover, decode_bits,
bit_flip_mutation) reproduce the HW1 ga.py semantics exactly, including the
order in which random numbers are drawn, so run_binary_ga replays the HW1
baseline bit-for-bit under the same seed.

Real operators implement Deb & Agrawal (1995) simulated binary crossover
(SBX, eqs. 15-20, bounded variant with children clipped to [lo, hi]) and
polynomial mutation (Deb et al. 2002).
"""

from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------
# Selection
# --------------------------------------------------------------------------

def tournament_select(objectives, rng, n_parents, k=2):
    """Indices of n_parents tournament winners of size k (default 2), with replacement.

    For k=2 this is the HW1 draw order: two integer draws, then one uniform
    per tournament for tie-breaking. For other k, the first two draws are the
    same and extra contestants are drawn after; only k=2 is used here.
    """
    objectives = np.asarray(objectives, dtype=float)
    if objectives.ndim != 1:
        raise ValueError(f"objectives must be 1-D, got shape {objectives.shape}")
    if n_parents < 1:
        raise ValueError(f"n_parents must be positive, got {n_parents}")
    if k == 2:
        # Exact HW1 draw order (two integer draws, then tie coins) so the
        # binary GA replays the HW1 baseline bit-for-bit under the same seed.
        first = rng.integers(0, len(objectives), size=n_parents)
        second = rng.integers(0, len(objectives), size=n_parents)
        first_value = objectives[first]
        second_value = objectives[second]
        tie = first_value == second_value
        first_wins = first_value < second_value
        choose_first_on_tie = rng.random(n_parents) < 0.5
        return np.where(
            tie,
            np.where(choose_first_on_tie, first, second),
            np.where(first_wins, first, second),
        )
    cands = rng.integers(0, len(objectives), size=(n_parents, k))
    vals = objectives[cands]
    return cands[np.arange(n_parents), np.argmin(vals, axis=1)]


def uniform_select(n_pop, rng, n_parents):
    """Uniform random parent indices (no fitness pressure); factorial factor."""
    return rng.integers(0, n_pop, size=n_parents)


# --------------------------------------------------------------------------
# Binary operators (HW1 semantics, copied)
# --------------------------------------------------------------------------

def decode_bits(bits, lo, hi, bits_per_var):
    """Decode rows of bits: x = lo + (hi-lo) * int / (2^b - 1) per variable."""
    bits_per_var = np.asarray(bits_per_var, dtype=int)
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    bits = np.asarray(bits)
    total = int(bits_per_var.sum())
    if bits.ndim != 2 or bits.shape[1] != total:
        raise ValueError(f"bits must have shape (pop, {total}), got {bits.shape}")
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


def one_point_crossover_bits(parents, pc, rng):
    """HW1 1-point crossover: shuffle, pair consecutive, swap tails w.p. pc."""
    parents = np.asarray(parents)
    if parents.ndim != 2 or parents.shape[0] % 2 != 0:
        raise ValueError(f"parents must have shape (even, L), got {parents.shape}")
    n_pairs = parents.shape[0] // 2
    order = rng.permutation(parents.shape[0])
    shuffled = parents[order]
    first, second = shuffled[0::2], shuffled[1::2]
    do_cross = rng.random(n_pairs) < pc
    cuts = rng.integers(1, parents.shape[1], size=n_pairs)
    mask = np.arange(parents.shape[1])[None, :] >= cuts[:, None]
    rec1 = np.where(mask, second, first)
    rec2 = np.where(mask, first, second)
    offspring = np.empty_like(parents)
    offspring[0::2] = np.where(do_cross[:, None], rec1, first)
    offspring[1::2] = np.where(do_cross[:, None], rec2, second)
    return offspring


def bit_flip_mutation(bits, pm, rng):
    """Flip each bit independently with probability pm."""
    bits = np.asarray(bits)
    if not 0.0 <= pm <= 1.0:
        raise ValueError(f"pm must lie in [0, 1], got {pm}")
    flips = rng.random(bits.shape) < pm
    return np.bitwise_xor(bits, flips.astype(bits.dtype))


# --------------------------------------------------------------------------
# SBX (Deb & Agrawal 1995, bounded variant) and polynomial mutation
# --------------------------------------------------------------------------

def sbx_beta(u, eta_c):
    """Spread factor beta_q from eqs. (19)-(20): peaked at 1, P(beta<1)=0.5."""
    u = np.asarray(u, dtype=float)
    beta = np.where(
        u <= 0.5,
        (2.0 * u) ** (1.0 / (eta_c + 1.0)),
        1.0 / (2.0 * (1.0 - u)) ** (1.0 / (eta_c + 1.0)),
    )
    return beta


def sbx_bounded(p1, p2, lo, hi, eta_c, rng, pc_var=0.5):
    """Bounded SBX on paired rows p1, p2 of shape (n_pairs, n).

    Per variable, with probability pc_var the parents are crossed (eqs. 15-18
    with per-variable beta from eqs. 19-20); children are symmetric about the
    parent mean and are then clipped to [lo, hi] (paper section 6 bounded
    variant). The caller applies pc per pair by passing only crossed pairs.
    """
    p1 = np.asarray(p1, dtype=float)
    p2 = np.asarray(p2, dtype=float)
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    y_low = np.minimum(p1, p2)
    y_high = np.maximum(p1, p2)
    u = rng.random(p1.shape)
    beta = sbx_beta(u, eta_c)[:, :] if u.ndim == 2 else sbx_beta(u, eta_c)
    beta = np.broadcast_to(beta, p1.shape)
    do_var = rng.random(p1.shape) < pc_var
    c_low = 0.5 * ((1.0 + beta) * y_low + (1.0 - beta) * y_high)
    c_high = 0.5 * ((1.0 - beta) * y_low + (1.0 + beta) * y_high)
    c1 = np.where(do_var, c_low, p1)
    c2 = np.where(do_var, c_high, p2)
    return np.clip(c1, lo, hi), np.clip(c2, lo, hi)


def polynomial_mutation(x, lo, hi, eta_m, pm, rng):
    """Bounded polynomial mutation (Deb et al. 2002), per gene w.p. pm."""
    x = np.asarray(x, dtype=float)
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    span = hi - lo
    delta1 = (x - lo) / span
    delta2 = (hi - x) / span
    r = rng.random(x.shape)
    mut = rng.random(x.shape) < pm
    low_side = r <= 0.5
    xy1 = 1.0 - delta1
    val1 = 2.0 * r + (1.0 - 2.0 * r) * (1.0 - xy1) ** (eta_m + 1.0)
    d_low = val1 ** (1.0 / (eta_m + 1.0)) - 1.0
    xy2 = 1.0 - delta2
    val2 = 2.0 * (1.0 - r) + 2.0 * (r - 0.5) * (1.0 - xy2) ** (eta_m + 1.0)
    d_high = 1.0 - val2 ** (1.0 / (eta_m + 1.0))
    delta = np.where(low_side, d_low, d_high)
    out = np.where(mut, x + delta * span, x)
    return np.clip(out, lo, hi)
