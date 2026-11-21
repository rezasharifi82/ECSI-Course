"""Part B production runner: partitioned parallel search.

The single GA baseline is reused from Part A (same seeds, same rows). This
runner executes the seven partitioned methods and saves them in the same shard
format as Part A. Total evaluations per run is exactly 10000.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.benchmarks import BENCHMARKS
from src.experiments import INSTANCES, MAX_EVALS, RUNS, seed_for, spawn_run_seeds
from src.partition import run_partitioned

MASTER_SEED = 20261120
BITS_PER_VARIABLE = 16


@dataclass(frozen=True)
class Method:
    name: str
    slug: str
    variant: str
    k: int
    split_vars: tuple[int, ...]


METHODS: tuple[Method, ...] = (
    Method("k=2 (a)", "k2a", "a", 2, (0,)),
    Method("k=4 (a)", "k4a", "a", 4, (0,)),
    Method("2x2 (a)", "2x2a", "a", 2, (0, 1)),
    Method("k=2 (b)", "k2b", "b", 2, (0,)),
    Method("k=4 (b)", "k4b", "b", 4, (0,)),
    Method("k=2 (c)", "k2c", "c", 2, (0,)),
    Method("k=2 (d)", "k2d", "d", 2, (0,)),
)

RUN_COLUMNS = (
    "function", "n", "L", "method", "method_slug", "variant", "k", "run", "seed",
    "final_best", "evals_used", "f_star", "wall_time",
    "region_of_best", "best_region_lo", "best_region_hi",
)


def _region_of_best(region_finals):
    return int(np.argmin(region_finals))


def run_one_part_b(instance_index: int, method: Method, run: int) -> dict:
    instance = INSTANCES[instance_index]
    benchmark = BENCHMARKS[instance.benchmark_id]
    lo, hi = benchmark.bounds(instance.n)
    bits = np.full(instance.n, BITS_PER_VARIABLE)
    seed = seed_for(instance_index, run)

    start = perf_counter()
    result = run_partitioned(
        benchmark.evaluate, lo, hi, bits, pop_size=100, pc=0.8, pm_multiplier=1.0,
        max_evals=MAX_EVALS, rng=np.random.default_rng(seed),
        variant=method.variant, k=method.k, split_vars=method.split_vars,
    )
    wall_time = perf_counter() - start

    best_region = _region_of_best(result.region_finals)
    lo_r, hi_r = result.region_bounds[best_region]
    return {
        "function": instance.benchmark_id,
        "n": instance.n,
        "L": BITS_PER_VARIABLE * instance.n,
        "method": method.name,
        "method_slug": method.slug,
        "variant": method.variant,
        "k": method.k,
        "run": run,
        "seed": seed,
        "final_best": result.best_value,
        "evals_used": result.n_evals_used,
        "f_star": benchmark.f_star(instance.n),
        "wall_time": wall_time,
        "region_of_best": best_region,
        "best_region_lo": float(lo_r[0]),
        "best_region_hi": float(hi_r[0]),
    }


def run_part_b(results_dir: Path, force: bool = False) -> pd.DataFrame:
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = results_dir / "partB_shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    frames = []
    for instance_index, instance in enumerate(INSTANCES):
        label = f"{instance.benchmark_id} n={instance.n}"
        shard_path = shards_dir / f"instance_{instance_index:02d}_{instance.benchmark_id}_n{instance.n}.parquet"
        if shard_path.exists() and not force:
            frame = pd.read_parquet(shard_path)
            print(f"[{instance_index+1:02d}/{len(INSTANCES)}] skip  {label:10s} {len(frame):3d} rows")
            frames.append(frame)
            continue
        rows = []
        for method in METHODS:
            for run in range(RUNS):
                rows.append(run_one_part_b(instance_index, method, run))
        frame = pd.DataFrame(rows, columns=RUN_COLUMNS)
        # validate
        assert len(frame) == len(METHODS) * RUNS
        assert (frame["evals_used"] == MAX_EVALS).all()
        assert np.isfinite(frame["final_best"]).all()
        tmp = shard_path.with_name(shard_path.name + ".tmp")
        frame.to_parquet(tmp, index=False)
        tmp.replace(shard_path)
        print(f"[{instance_index+1:02d}/{len(INSTANCES)}] ran   {label:10s} {len(frame):3d} runs")
        frames.append(frame)

    runs = pd.concat(frames, ignore_index=True)
    runs.to_parquet(results_dir / "partB_runs.parquet", index=False)
    print(f"wrote {results_dir / 'partB_runs.parquet'} ({len(runs)} rows)")
    return runs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    run_part_b(args.results_dir, force=args.force)


if __name__ == "__main__":
    main()
