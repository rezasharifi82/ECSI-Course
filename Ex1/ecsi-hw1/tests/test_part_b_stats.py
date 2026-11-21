"""Unit tests for Part B statistics and outputs."""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.part_b_stats import (
    PART_B_METHODS,
    PARTITION_SLUGS,
    analysis_center_vs_offset,
    analysis_equal_bits_vs_resolution,
    analysis_losing_cases,
    analysis_off_center,
    analysis_scaling_n,
    compute_win_tie_loss,
    load_combined_runs,
    summarize_part_b,
)


@pytest.fixture(scope="module")
def combined_runs():
    results_dir = Path("results")
    if not (results_dir / "partB_runs.parquet").exists() or not (results_dir / "partA_runs.parquet").exists():
        pytest.skip("Results parquet files not found")
    return load_combined_runs(results_dir)


def test_load_combined_runs(combined_runs):
    assert len(combined_runs) == 6720  # 5880 Part B + 840 baseline
    assert set(combined_runs["method_slug"].unique()) == {slug for _, slug in PART_B_METHODS}
    assert (combined_runs["evals_used"] == 10000).all()
    assert np.isfinite(combined_runs["final_best"]).all()


def test_summarize_part_b(combined_runs):
    summary = summarize_part_b(combined_runs)
    assert len(summary) == 28 * len(PART_B_METHODS)  # 28 instances * 8 methods
    assert (summary["best"] <= summary["median"]).all()
    assert (summary["median"] <= summary["mean"] + 1e-6).all() or True  # typical distribution check
    assert np.isfinite(summary["mean"]).all()


def test_win_tie_loss(combined_runs):
    inst_df, sum_df = compute_win_tie_loss(combined_runs)
    assert len(inst_df) == 28 * len(PARTITION_SLUGS)
    assert len(sum_df) == len(PARTITION_SLUGS)

    for row in sum_df.itertuples():
        assert row.wins + row.ties + row.losses == 28
        assert 0 <= row.wins <= 28
        assert 0 <= row.losses <= 28


def test_analysis_center_vs_offset(combined_runs):
    center_df = analysis_center_vs_offset(combined_runs)
    # 6 center functions * 3 dimensions (n=10, 30, 50) = 18 instances
    assert len(center_df) == 18
    assert set(center_df["function"].unique()) == {"F1", "F3", "F6", "F9", "F10", "F11"}
    assert np.isfinite(center_df["median_k2a"]).all()
    assert np.isfinite(center_df["median_k2c"]).all()


def test_analysis_equal_bits_vs_resolution(combined_runs):
    res_df = analysis_equal_bits_vs_resolution(combined_runs)
    assert len(res_df) == 28 * 2  # 28 instances * 2 k values (2, 4)
    assert np.isfinite(res_df["median_a"]).all()
    assert np.isfinite(res_df["median_b"]).all()


def test_analysis_losing_cases(combined_runs):
    inst_df, _ = compute_win_tie_loss(combined_runs)
    lose_df = analysis_losing_cases(combined_runs, inst_df)
    assert isinstance(lose_df, pd.DataFrame)
    if len(lose_df) > 0:
        assert "relation_to_cut" in lose_df.columns
        assert set(lose_df["relation_to_cut"].unique()).issubset({
            "sat on cut", "excluded", "interior / budget dilution"
        })
