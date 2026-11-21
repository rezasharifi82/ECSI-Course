"""Experiment plan and Part A production runner.

The plan is fixed here so the notebook exploration, the Part A production run,
and the report all refer to the same instances, configurations, and seeds. A
run is a pure function of `(instance, config, run index)`: the seed depends only
on the instance and the run index, never on the configuration, so configurations
are paired by seed.

Part A is written one instance at a time to `results/partA_shards/`. A complete
shard is skipped on a later invocation, so a crash loses at most the instance
that was running. The final `partA_runs.parquet` and `partA_curves.npz` are
assembled from the shards.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.benchmarks import BENCHMARKS
from src.ga import run_ga

MASTER_SEED = 20261120
MAX_EVALS = 10_000
RUNS = 30
BITS_PER_VARIABLE = 16
CURVE_STEP = 100
VARIABLE_DIMENSIONS = (10, 30, 50)
VARIABLE_FUNCTIONS = ("F1", "F3", "F5", "F6", "F8", "F9", "F10", "F11", "F12")


@dataclass(frozen=True)
class Instance:
    benchmark_id: str
    n: int

    @property
    def chromosome_length(self) -> int:
        return BITS_PER_VARIABLE * self.n


@dataclass(frozen=True)
class Config:
    name: str
    slug: str
    pop_size: int
    pc: float
    pm_multiplier: float

    def mutation_rate(self, chromosome_length: int) -> float:
        return self.pm_multiplier / chromosome_length


INSTANCES: tuple[Instance, ...] = tuple(
    Instance(benchmark_id, n)
    for n in VARIABLE_DIMENSIONS
    for benchmark_id in VARIABLE_FUNCTIONS
) + (Instance("F16", 2),)

CONFIGS: tuple[Config, ...] = (
    Config("baseline", "baseline", pop_size=100, pc=0.8, pm_multiplier=1.0),
    Config("P=50", "P50", pop_size=50, pc=0.8, pm_multiplier=1.0),
    Config("P=200", "P200", pop_size=200, pc=0.8, pm_multiplier=1.0),
    Config("pc=0.6", "pc06", pop_size=100, pc=0.6, pm_multiplier=1.0),
    Config("pc=0.95", "pc095", pop_size=100, pc=0.95, pm_multiplier=1.0),
    Config("pm=0.1/L", "pm01", pop_size=100, pc=0.8, pm_multiplier=0.1),
    Config("pm=5/L", "pm5", pop_size=100, pc=0.8, pm_multiplier=5.0),
)
BASELINE = CONFIGS[0]

RUN_COLUMNS = (
    "function",
    "n",
    "L",
    "P",
    "pc",
    "pm",
    "config",
    "config_slug",
    "run",
    "seed",
    "final_best",
    "evals_used",
    "f_star",
    "wall_time",
)


def spawn_run_seeds(master_seed: int = MASTER_SEED) -> np.ndarray:
    """One seed per (instance, run), independent of the configuration."""
    children = np.random.SeedSequence(master_seed).spawn(len(INSTANCES) * RUNS)
    return np.array(
        [int(child.generate_state(1, dtype=np.uint64)[0]) for child in children],
        dtype=np.uint64,
    )


RUN_SEEDS = spawn_run_seeds()


def seed_for(instance_index: int, run: int) -> int:
    return int(RUN_SEEDS[instance_index * RUNS + run])


def sample_evaluations(pop_size: int) -> np.ndarray:
    """Evaluation counts for stored curves: the first population, every 100, last."""
    points = {int(pop_size), MAX_EVALS}
    points.update(range(2 * CURVE_STEP, MAX_EVALS + 1, CURVE_STEP))
    return np.array(sorted(points), dtype=int)


def curve_key(instance: Instance, config: Config, run: int) -> str:
    return f"{instance.benchmark_id}_n{instance.n}_{config.slug}_r{run:02d}"


def run_one(instance_index: int, config: Config, run: int) -> tuple[dict, np.ndarray]:
    """Run one GA. Return its scalar record and the full best-so-far curve."""
    instance = INSTANCES[instance_index]
    benchmark = BENCHMARKS[instance.benchmark_id]
    lo, hi = benchmark.bounds(instance.n)
    chromosome_length = instance.chromosome_length
    pm = config.mutation_rate(chromosome_length)
    seed = seed_for(instance_index, run)

    start = perf_counter()
    result = run_ga(
        benchmark.evaluate,
        lo,
        hi,
        np.full(instance.n, BITS_PER_VARIABLE),
        pop_size=config.pop_size,
        pc=config.pc,
        pm=pm,
        max_evals=MAX_EVALS,
        rng=np.random.default_rng(seed),
    )
    wall_time = perf_counter() - start

    record = {
        "function": instance.benchmark_id,
        "n": instance.n,
        "L": chromosome_length,
        "P": config.pop_size,
        "pc": config.pc,
        "pm": pm,
        "config": config.name,
        "config_slug": config.slug,
        "run": run,
        "seed": seed,
        "final_best": result.best_value,
        "evals_used": result.n_evals_used,
        "f_star": benchmark.f_star(instance.n),
        "wall_time": wall_time,
    }
    return record, result.best_so_far


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def validate_instance_runs(frame: pd.DataFrame, instance_index: int) -> None:
    instance = INSTANCES[instance_index]
    expected_rows = len(CONFIGS) * RUNS
    _require(len(frame) == expected_rows, f"{instance.benchmark_id} n={instance.n}: {len(frame)} rows, expected {expected_rows}")
    _require(tuple(frame.columns) == RUN_COLUMNS, "unexpected run columns")
    _require((frame["function"] == instance.benchmark_id).all(), "mixed function ids in a shard")
    _require((frame["n"] == instance.n).all(), "mixed dimensions in a shard")
    _require((frame["L"] == instance.chromosome_length).all(), "wrong chromosome length")
    _require(set(frame["config"]) == {config.name for config in CONFIGS}, "wrong configuration set")
    _require(not frame.duplicated(["config", "run"]).any(), "duplicate config/run rows")
    _require((frame["evals_used"] == MAX_EVALS).all(), "a run did not use exactly 10000 evaluations")
    _require(np.isfinite(frame["final_best"]).all(), "non-finite final best")
    _require(frame["final_best"].notna().all(), "missing final best")
    _require(np.isfinite(frame["wall_time"]).all() and (frame["wall_time"] > 0).all(), "bad wall time")

    tolerance = 1e-3 * instance.n if instance.benchmark_id == "F8" else 1e-6
    _require(
        bool((frame["final_best"] >= frame["f_star"] - tolerance).all()),
        "a final value lies below f* beyond tolerance",
    )

    for config in CONFIGS:
        subset = frame[frame["config"] == config.name].sort_values("run")
        _require(subset["run"].tolist() == list(range(RUNS)), f"{config.name}: wrong run indices")
        _require(np.allclose(subset["pm"], config.mutation_rate(instance.chromosome_length)), f"{config.name}: wrong pm")
        _require(np.allclose(subset["P"], config.pop_size), f"{config.name}: wrong P")
        _require(np.allclose(subset["pc"], config.pc), f"{config.name}: wrong pc")
        expected_seeds = [seed_for(instance_index, run) for run in range(RUNS)]
        _require(subset["seed"].tolist() == expected_seeds, f"{config.name}: seeds do not match the plan")


def validate_instance_curves(arrays: dict[str, np.ndarray], frame: pd.DataFrame) -> None:
    for config in CONFIGS:
        evaluations = sample_evaluations(config.pop_size)
        _require(evaluations[0] == config.pop_size, "curve does not start at the first population")
        _require(evaluations[-1] == MAX_EVALS, "curve does not end at the budget")
        for run in range(RUNS):
            # The key helper uses only the function and n, so rebuild it from the frame.
            row = frame[(frame["config"] == config.name) & (frame["run"] == run)].iloc[0]
            key = curve_key(Instance(row["function"], int(row["n"])), config, run)
            _require(key in arrays, f"missing curve {key}")
            values = np.asarray(arrays[key], dtype=float)
            _require(values.shape == evaluations.shape, f"{key}: wrong curve length")
            _require(np.isfinite(values).all(), f"{key}: non-finite curve")
            _require(bool(np.all(np.diff(values) <= 0.0)), f"{key}: best-so-far is not non-increasing")
            _require(values[-1] == row["final_best"], f"{key}: last curve value differs from final best")


def _shard_paths(results_dir: Path, instance_index: int) -> tuple[Path, Path]:
    instance = INSTANCES[instance_index]
    stem = f"instance_{instance_index:02d}_{instance.benchmark_id}_n{instance.n}"
    return (
        results_dir / "partA_shards" / f"{stem}.parquet",
        results_dir / "partA_shards" / f"{stem}_curves.npz",
    )


def _load_valid_shard(results_dir: Path, instance_index: int):
    runs_path, curves_path = _shard_paths(results_dir, instance_index)
    if not runs_path.exists() or not curves_path.exists():
        return None
    frame = pd.read_parquet(runs_path)
    try:
        validate_instance_runs(frame, instance_index)
        with np.load(curves_path) as data:
            arrays = {name: data[name] for name in data.files}
        validate_instance_curves(arrays, frame)
    except ValueError:
        return None
    return frame, arrays


def _write_shard(results_dir: Path, instance_index: int, frame: pd.DataFrame, arrays: dict[str, np.ndarray]) -> None:
    runs_path, curves_path = _shard_paths(results_dir, instance_index)
    runs_path.parent.mkdir(parents=True, exist_ok=True)

    runs_temp = runs_path.with_name(runs_path.name + ".tmp")
    frame.to_parquet(runs_temp, index=False)
    runs_temp.replace(runs_path)

    curves_temp = curves_path.with_name(curves_path.name + ".tmp.npz")
    np.savez_compressed(curves_temp, **arrays)
    curves_temp.replace(curves_path)


def run_instance(results_dir: Path, instance_index: int) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    instance = INSTANCES[instance_index]
    rows = []
    arrays = {}
    for config in CONFIGS:
        evaluations = sample_evaluations(config.pop_size)
        for run in range(RUNS):
            record, curve = run_one(instance_index, config, run)
            rows.append(record)
            arrays[curve_key(instance, config, run)] = curve[evaluations - 1]
    frame = pd.DataFrame(rows, columns=RUN_COLUMNS)
    validate_instance_runs(frame, instance_index)
    validate_instance_curves(arrays, frame)
    return frame, arrays


def run_part_a(results_dir: Path, force: bool = False) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    all_curves = {}

    for instance_index, instance in enumerate(INSTANCES):
        label = f"{instance.benchmark_id} n={instance.n}"
        loaded = None if force else _load_valid_shard(results_dir, instance_index)
        if loaded is None:
            start = perf_counter()
            frame, arrays = run_instance(results_dir, instance_index)
            elapsed = perf_counter() - start
            _write_shard(results_dir, instance_index, frame, arrays)
            print(f"[{instance_index + 1:02d}/{len(INSTANCES)}] ran   {label:10s} {len(frame):3d} runs in {elapsed:6.1f} s")
        else:
            frame, arrays = loaded
            print(f"[{instance_index + 1:02d}/{len(INSTANCES)}] skip  {label:10s} {len(frame):3d} rows already valid")
        frames.append(frame)
        all_curves.update({key: value for key, value in arrays.items() if not key.startswith("sample_evals_")})

    runs = pd.concat(frames, ignore_index=True)
    expected_rows = len(INSTANCES) * len(CONFIGS) * RUNS
    _require(len(runs) == expected_rows, f"{len(runs)} rows, expected {expected_rows}")
    _require(not runs.duplicated(["function", "n", "config", "run"]).any(), "duplicate full-plan rows")
    _require((runs["evals_used"] == MAX_EVALS).all(), "a production run did not use exactly 10000 evaluations")
    _require(np.isfinite(runs["final_best"]).all(), "non-finite production result")
    tolerance = np.where(runs["function"] == "F8", 1e-3 * runs["n"], 1e-6)
    _require(bool((runs["final_best"] >= runs["f_star"] - tolerance).all()), "production result below f*")

    sample_grids = {
        f"sample_evals_P{config.pop_size}": sample_evaluations(config.pop_size)
        for config in CONFIGS
    }
    _require(len(all_curves) == expected_rows, f"{len(all_curves)} curves, expected {expected_rows}")

    runs_path = results_dir / "partA_runs.parquet"
    runs_temp = runs_path.with_name(runs_path.name + ".tmp")
    runs.to_parquet(runs_temp, index=False)
    runs_temp.replace(runs_path)

    curves_path = results_dir / "partA_curves.npz"
    curves_temp = curves_path.with_name(curves_path.name + ".tmp.npz")
    np.savez_compressed(curves_temp, **sample_grids, **all_curves)
    curves_temp.replace(curves_path)

    print(f"wrote {runs_path} ({len(runs)} rows)")
    print(f"wrote {curves_path} ({len(all_curves)} curves)")
    return runs, all_curves


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Part A of the ECSI HW1 study.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--force", action="store_true", help="re-run every instance, ignoring valid shards")
    args = parser.parse_args()
    run_part_a(args.results_dir, force=args.force)


if __name__ == "__main__":
    main()
