"""Partitioned parallel search for Part B.

The single GA from src.ga is run independently in several regions of the
domain. The regions together cover the full domain (with a shared cut point,
or with an explicit overlap in variant d). Each region gets its own population
and evaluation budget; the totals are kept equal to the single-GA budget P and
10000 evaluations. The final answer is the minimum over regions.

The combined best-so-far curve is indexed by the global evaluation count. The
regions are interleaved round-robin: one evaluation of region 0, one of region 1,
and so on, cycling until every region has used its budget. At each global step
the combined value is the minimum of the per-region best-so-far values using the
evaluations completed so far.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from src.ga import run_ga

MAX_EVALS = 10_000
DEFAULT_BITS = 16


@dataclass(frozen=True)
class Region:
    lo: np.ndarray
    hi: np.ndarray
    bits_per_var: np.ndarray
    pop_size: int
    budget: int


class PartitionResult(NamedTuple):
    best_so_far: np.ndarray
    best_value: float
    best_x: np.ndarray
    n_evals_used: int
    region_finals: list
    region_best_xs: list
    region_bounds: list


def _interval_cuts(lo_v: float, hi_v: float, k: int, variant: str) -> list[float]:
    width = hi_v - lo_v
    if variant == "c":
        if k != 2:
            raise ValueError("variant c requires k=2")
        return [lo_v + 0.37 * width]
    if k < 2:
        raise ValueError("k must be at least 2")
    return [lo_v + width * i / k for i in range(1, k)]


def _allocate_equal(total: int, n: int) -> list[int]:
    base = total // n
    remainder = total - base * n
    return [base + (1 if i < remainder else 0) for i in range(n)]


def _allocate_proportional(widths: list[float], total: int) -> list[int]:
    widths = np.asarray(widths, dtype=float)
    shares = widths / widths.sum() * total
    floors = np.floor(shares).astype(int)
    remainder = total - int(floors.sum())
    # Give the leftover units to the regions with the largest fractional parts.
    order = np.argsort(shares - floors)[::-1]
    for i in range(remainder):
        floors[order[i % len(order)]] += 1
    return [int(value) for value in floors]


def make_regions(
    lo,
    hi,
    bits_per_var,
    pop_size: int,
    max_evals: int,
    k: int,
    variant: str,
    split_vars: tuple[int, ...],
) -> list[Region]:
    lo = np.asarray(lo, dtype=float).copy()
    hi = np.asarray(hi, dtype=float).copy()
    bits_per_var = np.asarray(bits_per_var, dtype=int).copy()
    n = len(lo)
    split_vars = tuple(int(v) for v in split_vars)
    if not split_vars:
        raise ValueError("split_vars must not be empty")
    if any(v < 0 or v >= n for v in split_vars):
        raise ValueError("split_vars out of range")
    if variant not in ("a", "b", "c", "d"):
        raise ValueError(f"unknown variant {variant!r}")
    if variant in ("c", "d") and (k != 2 or len(split_vars) != 1):
        raise ValueError("variants c and d require k=2 with a single split variable")
    if k < 2:
        raise ValueError("k must be at least 2")

    # Cuts per split variable.
    cuts: dict[int, list[float]] = {}
    for v in split_vars:
        cuts[v] = _interval_cuts(float(lo[v]), float(hi[v]), k, variant)

    # Interval index combinations across split variables.
    n_split = len(split_vars)
    n_regions = k ** n_split
    combos = []
    for flat in range(n_regions):
        indices = []
        value = flat
        for _ in range(n_split):
            indices.append(value % k)
            value //= k
        indices.reverse()
        combos.append(tuple(indices))

    # Build bounds per region.
    region_bounds = []
    for combo in combos:
        lo_r = lo.copy()
        hi_r = hi.copy()
        for axis, v in enumerate(split_vars):
            index = combo[axis]
            cut_list = cuts[v]
            lower = lo[v] if index == 0 else cut_list[index - 1]
            upper = hi[v] if index == k - 1 else cut_list[index]
            lo_r[v] = lower
            hi_r[v] = upper
        region_bounds.append((lo_r, hi_r))

    # Overlap extension for variant d.
    if variant == "d":
        v = split_vars[0]
        mid = (lo[v] + hi[v]) / 2.0
        sub_width = (hi[v] - lo[v]) / 2.0
        delta = 0.05 * sub_width
        for lo_r, hi_r in region_bounds:
            if hi_r[v] <= mid:
                hi_r[v] = min(hi[v], hi_r[v] + delta)
            else:
                lo_r[v] = max(lo[v], lo_r[v] - delta)

    # Widths for proportional allocation (variant c uses the split variable's widths).
    if variant == "c":
        v = split_vars[0]
        widths = [float(hi_r[v] - lo_r[v]) for lo_r, hi_r in region_bounds]
    else:
        widths = [1.0] * n_regions

    if variant == "c":
        pops = _allocate_proportional(widths, pop_size)
        budgets = _allocate_proportional(widths, max_evals)
    else:
        pops = _allocate_equal(pop_size, n_regions)
        budgets = _allocate_equal(max_evals, n_regions)

    # Bits per variable per region.
    regions: list[Region] = []
    for (lo_r, hi_r), pop_r, budget_r in zip(region_bounds, pops, budgets):
        if pop_r < 2:
            raise ValueError(f"region population {pop_r} is too small")
        if budget_r < pop_r:
            raise ValueError(f"region budget {budget_r} is smaller than its population {pop_r}")
        bits_r = bits_per_var.copy()
        if variant == "b":
            reduction = int(round(math.log2(k)))
            for v in split_vars:
                bits_r[v] = bits_per_var[v] - reduction
                if bits_r[v] < 1:
                    raise ValueError("variant b leaves fewer than one bit on a split variable")
        regions.append(
            Region(
                lo=np.asarray(lo_r, dtype=float),
                hi=np.asarray(hi_r, dtype=float),
                bits_per_var=np.asarray(bits_r, dtype=int),
                pop_size=int(pop_r),
                budget=int(budget_r),
            )
        )
    if sum(r.budget for r in regions) != max_evals:
        raise ValueError("region budgets do not sum to max_evals")
    if sum(r.pop_size for r in regions) != pop_size:
        raise ValueError("region populations do not sum to pop_size")
    return regions


def _combine_curves(region_curves: list[np.ndarray], budgets: list[int], max_evals: int) -> np.ndarray:
    n_regions = len(region_curves)
    # Round-robin order of region indices over max_evals global steps.
    order: list[int] = []
    progress = [0] * n_regions
    while len(order) < max_evals:
        for r in range(n_regions):
            if progress[r] < budgets[r]:
                order.append(r)
                progress[r] += 1
                if len(order) == max_evals:
                    break
    if len(order) != max_evals:
        raise ValueError("round-robin schedule did not fill the budget")

    combined = np.empty(max_evals, dtype=float)
    counts = [0] * n_regions
    bests = [np.inf] * n_regions
    for t, r in enumerate(order):
        counts[r] += 1
        bests[r] = region_curves[r][counts[r] - 1]
        combined[t] = min(bests)
    return combined


def run_partitioned(
    objective,
    lo,
    hi,
    bits_per_var,
    pop_size: int,
    pc: float,
    pm_multiplier: float,
    max_evals: int,
    rng: np.random.Generator,
    *,
    variant: str = "a",
    k: int = 2,
    split_vars: tuple[int, ...] = (0,),
) -> PartitionResult:
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    bits_per_var = np.asarray(bits_per_var, dtype=int)

    regions = make_regions(lo, hi, bits_per_var, pop_size, max_evals, k, variant, split_vars)

    if len(regions) == 1:
        sub_rngs = [rng]
    else:
        seeds = rng.integers(0, 2**63, size=len(regions), dtype=np.uint64)
        sub_rngs = [np.random.default_rng(int(seed)) for seed in seeds]

    region_results = []
    for region, sub_rng in zip(regions, sub_rngs):
        pm = pm_multiplier / float(region.bits_per_var.sum())
        result = run_ga(
            objective,
            region.lo,
            region.hi,
            region.bits_per_var,
            pop_size=region.pop_size,
            pc=pc,
            pm=pm,
            max_evals=region.budget,
            rng=sub_rng,
        )
        region_results.append((region, result))

    region_curves = [result.best_so_far for _, result in region_results]
    budgets = [region.budget for region, _ in region_results]
    combined = _combine_curves(region_curves, budgets, max_evals)

    finals = [float(result.best_value) for _, result in region_results]
    best_region_index = int(np.argmin(finals))
    best_value = finals[best_region_index]
    best_x = np.asarray(region_results[best_region_index][1].best_x, dtype=float).copy()

    return PartitionResult(
        best_so_far=combined,
        best_value=best_value,
        best_x=best_x,
        n_evals_used=int(max_evals),
        region_finals=finals,
        region_best_xs=[np.asarray(r[1].best_x, dtype=float).copy() for r in region_results],
        region_bounds=[(r[0].lo.copy(), r[0].hi.copy()) for r in region_results],
    )
