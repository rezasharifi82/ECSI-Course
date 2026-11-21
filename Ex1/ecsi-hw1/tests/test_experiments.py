"""Tests for the experiment plan and the Part A shard machinery."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.benchmarks import BENCHMARKS
from src.experiments import (
    BASELINE,
    CONFIGS,
    INSTANCES,
    MAX_EVALS,
    RUNS,
    RUN_COLUMNS,
    RUN_SEEDS,
    Config,
    Instance,
    _load_valid_shard,
    _write_shard,
    curve_key,
    run_one,
    sample_evaluations,
    seed_for,
    spawn_run_seeds,
    validate_instance_curves,
    validate_instance_runs,
)


def synthetic_frame(instance_index: int = 27) -> pd.DataFrame:
    instance = INSTANCES[instance_index]
    f_star = BENCHMARKS[instance.benchmark_id].f_star(instance.n)
    rows = []
    for config in CONFIGS:
        for run in range(RUNS):
            rows.append(
                {
                    "function": instance.benchmark_id,
                    "n": instance.n,
                    "L": instance.chromosome_length,
                    "P": config.pop_size,
                    "pc": config.pc,
                    "pm": config.mutation_rate(instance.chromosome_length),
                    "config": config.name,
                    "config_slug": config.slug,
                    "run": run,
                    "seed": seed_for(instance_index, run),
                    "final_best": f_star,
                    "evals_used": MAX_EVALS,
                    "f_star": f_star,
                    "wall_time": 0.01,
                }
            )
    return pd.DataFrame(rows, columns=RUN_COLUMNS)


def synthetic_curves(instance_index: int = 27) -> dict[str, np.ndarray]:
    instance = INSTANCES[instance_index]
    f_star = BENCHMARKS[instance.benchmark_id].f_star(instance.n)
    arrays = {}
    for config in CONFIGS:
        evaluations = sample_evaluations(config.pop_size)
        values = np.linspace(f_star + 1.0, f_star, len(evaluations))
        for run in range(RUNS):
            arrays[curve_key(instance, config, run)] = values.copy()
    return arrays


def test_instance_plan_is_the_28_required_cases() -> None:
    assert len(INSTANCES) == 28
    assert [instance.benchmark_id for instance in INSTANCES[:9]] == [
        "F1", "F3", "F5", "F6", "F8", "F9", "F10", "F11", "F12"
    ]
    assert all(instance.n == 10 for instance in INSTANCES[:9])
    assert all(instance.n == 30 for instance in INSTANCES[9:18])
    assert all(instance.n == 50 for instance in INSTANCES[18:27])
    assert INSTANCES[27] == Instance("F16", 2)
    assert INSTANCES[27].chromosome_length == 32


def test_configuration_plan_is_the_seven_required_cases() -> None:
    assert len(CONFIGS) == 7
    assert BASELINE == Config("baseline", "baseline", pop_size=100, pc=0.8, pm_multiplier=1.0)
    assert {config.name for config in CONFIGS} == {
        "baseline", "P=50", "P=200", "pc=0.6", "pc=0.95", "pm=0.1/L", "pm=5/L"
    }
    assert len({config.slug for config in CONFIGS}) == 7
    assert BASELINE.mutation_rate(160) == pytest.approx(1.0 / 160.0)
    assert CONFIGS[5].mutation_rate(160) == pytest.approx(0.1 / 160.0)
    assert CONFIGS[6].mutation_rate(160) == pytest.approx(5.0 / 160.0)


def test_seeds_are_one_per_instance_run_and_config_independent() -> None:
    assert len(RUN_SEEDS) == len(INSTANCES) * RUNS
    assert len(set(RUN_SEEDS.tolist())) == len(RUN_SEEDS)
    assert seed_for(0, 0) == int(RUN_SEEDS[0])
    assert seed_for(5, 17) == int(RUN_SEEDS[5 * RUNS + 17])
    assert seed_for(27, 29) == int(RUN_SEEDS[-1])
    # The helper takes only the instance and run, so every configuration uses
    # the same seed for the same run index by construction.
    assert seed_for(3, 4) == seed_for(3, 4)

    repeated = spawn_run_seeds()
    np.testing.assert_array_equal(repeated, RUN_SEEDS)
    different = spawn_run_seeds(20261121)
    assert not np.array_equal(different, RUN_SEEDS)


@pytest.mark.parametrize("pop_size", [50, 100, 200])
def test_curve_sampling_grid(pop_size: int) -> None:
    evaluations = sample_evaluations(pop_size)
    expected = np.array(
        sorted({pop_size, MAX_EVALS} | set(range(200, MAX_EVALS + 1, 100))),
        dtype=int,
    )
    np.testing.assert_array_equal(evaluations, expected)
    assert evaluations[0] == pop_size
    assert evaluations[-1] == MAX_EVALS
    assert np.all(np.diff(evaluations) > 0)
    # P=200 coincides with the first every-100 sample, so it has one point fewer.
    assert len(evaluations) in (99, 100)


def test_run_one_records_the_plan_values_and_is_reproducible() -> None:
    instance_index = 27
    instance = INSTANCES[instance_index]
    record, curve = run_one(instance_index, BASELINE, run=0)

    assert record["function"] == "F16"
    assert record["n"] == 2
    assert record["L"] == 32
    assert record["P"] == 100
    assert record["pc"] == 0.8
    assert record["pm"] == pytest.approx(1.0 / 32.0)
    assert record["seed"] == seed_for(instance_index, 0)
    assert record["evals_used"] == MAX_EVALS
    assert np.isfinite(record["final_best"])
    assert record["wall_time"] > 0.0
    assert curve.shape == (MAX_EVALS,)
    assert np.all(np.diff(curve) <= 0.0)
    assert curve[-1] == record["final_best"]
    assert record["final_best"] >= record["f_star"] - 1e-6

    evaluations = sample_evaluations(BASELINE.pop_size)
    sampled = curve[evaluations - 1]
    assert sampled.shape == (100,)
    assert np.all(np.diff(sampled) <= 0.0)
    assert sampled[-1] == record["final_best"]

    repeated_record, repeated_curve = run_one(instance_index, BASELINE, run=0)
    assert repeated_record["final_best"] == record["final_best"]
    np.testing.assert_array_equal(repeated_curve, curve)


def test_validation_accepts_a_correct_synthetic_instance() -> None:
    frame = synthetic_frame()
    validate_instance_runs(frame, 27)
    validate_instance_curves(synthetic_curves(), frame)


def test_validation_rejects_wrong_evaluation_count() -> None:
    frame = synthetic_frame()
    frame.loc[0, "evals_used"] = MAX_EVALS - 1
    with pytest.raises(ValueError, match="10000"):
        validate_instance_runs(frame, 27)


def test_validation_rejects_a_value_below_the_optimum() -> None:
    frame = synthetic_frame()
    frame.loc[0, "final_best"] = frame.loc[0, "f_star"] - 1.0
    with pytest.raises(ValueError, match="below f\\*"):
        validate_instance_runs(frame, 27)


def test_validation_rejects_a_seed_that_is_not_in_the_plan() -> None:
    frame = synthetic_frame()
    frame.loc[0, "seed"] = 1
    with pytest.raises(ValueError, match="seeds"):
        validate_instance_runs(frame, 27)


def test_validation_rejects_a_duplicate_run() -> None:
    frame = synthetic_frame()
    frame.loc[1, "run"] = frame.loc[0, "run"]
    with pytest.raises(ValueError):
        validate_instance_runs(frame, 27)


def test_shard_round_trip_and_corruption_rejection(tmp_path) -> None:
    frame = synthetic_frame()
    arrays = synthetic_curves()
    _write_shard(tmp_path, 27, frame, arrays)

    loaded = _load_valid_shard(tmp_path, 27)
    assert loaded is not None
    loaded_frame, loaded_arrays = loaded
    pd.testing.assert_frame_equal(loaded_frame, frame)
    assert set(loaded_arrays) == set(arrays)
    for key in arrays:
        np.testing.assert_array_equal(loaded_arrays[key], arrays[key])

    bad_frame = frame.copy()
    bad_frame.loc[0, "evals_used"] = MAX_EVALS - 1
    _write_shard(tmp_path / "bad", 27, bad_frame, arrays)
    assert _load_valid_shard(tmp_path / "bad", 27) is None

    bad_arrays = dict(arrays)
    first_key = next(iter(bad_arrays))
    bad_arrays[first_key] = np.linspace(0.0, 1.0, len(bad_arrays[first_key]))
    _write_shard(tmp_path / "bad_curve", 27, frame, bad_arrays)
    assert _load_valid_shard(tmp_path / "bad_curve", 27) is None
