"""Generate sampled curves for Part B using parallel execution.

The single GA baseline curves are in partA_curves.npz. This script generates
the 5880 curves for Part B methods, sampled at the standard 100 evaluation
grid: {100, 200, ..., 10000}.
"""

from __future__ import annotations

from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

from src.benchmarks import BENCHMARKS
from src.experiments import INSTANCES, MAX_EVALS, RUNS, sample_evaluations, seed_for
from src.part_b_experiments import BITS_PER_VARIABLE, METHODS
from src.partition import run_partitioned

SAMPLE_EVALS = sample_evaluations(100)  # [100, 200, ..., 10000], length 100
SAMPLE_INDICES = SAMPLE_EVALS - 1  # 0-indexed indices


def _run_one(instance_index: int, method_index: int, run: int) -> tuple[str, np.ndarray]:
    instance = INSTANCES[instance_index]
    method = METHODS[method_index]
    benchmark = BENCHMARKS[instance.benchmark_id]
    lo, hi = benchmark.bounds(instance.n)
    bits = np.full(instance.n, BITS_PER_VARIABLE)
    seed = seed_for(instance_index, run)

    result = run_partitioned(
        benchmark.evaluate,
        lo,
        hi,
        bits,
        pop_size=100,
        pc=0.8,
        pm_multiplier=1.0,
        max_evals=MAX_EVALS,
        rng=np.random.default_rng(seed),
        variant=method.variant,
        k=method.k,
        split_vars=method.split_vars,
    )
    curve_key = f"{instance.benchmark_id}_n{instance.n}_{method.slug}_r{run:02d}"
    sampled_curve = result.best_so_far[SAMPLE_INDICES]
    return curve_key, sampled_curve


def generate_curves(results_dir: Path = Path("results"), n_jobs: int = -1) -> None:
    results_dir = Path(results_dir)
    tasks = [
        (i, m, r)
        for i in range(len(INSTANCES))
        for m in range(len(METHODS))
        for r in range(RUNS)
    ]
    print(f"Generating {len(tasks)} Part B curves using {n_jobs} workers...")
    start = perf_counter()
    results = joblib.Parallel(n_jobs=n_jobs, batch_size=16, verbose=5)(
        joblib.delayed(_run_one)(i, m, r) for i, m, r in tasks
    )
    elapsed = perf_counter() - start
    print(f"Generated {len(results)} curves in {elapsed:.2f}s")

    curves_dict = {key: arr for key, arr in results}
    curves_dict["sample_evals_P100"] = SAMPLE_EVALS
    npz_path = results_dir / "partB_curves.npz"
    np.savez_compressed(npz_path, **curves_dict)
    print(f"Saved {npz_path} ({npz_path.stat().st_size} bytes)")


if __name__ == "__main__":
    generate_curves()
