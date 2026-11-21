"""Generate every Part B table and figure from saved results.

Run from repository root:
    python3 -m src.part_b_outputs

Reads results/partB_runs.parquet, results/partA_runs.parquet,
and curve files to produce tables and plots.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.part_b_plots import (
    plot_part_b_convergence,
    plot_scaling_by_dimension,
    plot_win_loss_summary,
)
from src.part_b_stats import (
    analysis_center_vs_offset,
    analysis_equal_bits_vs_resolution,
    analysis_losing_cases,
    analysis_off_center,
    analysis_scaling_n,
    compute_win_tie_loss,
    load_combined_runs,
    summarize_part_b,
    write_part_b_tables,
)


def generate_all_part_b(
    results_dir: Path = Path("results"),
    tables_dir: Path = Path("report/tables"),
    figures_dir: Path = Path("figures"),
) -> dict:
    results_dir = Path(results_dir)
    tables_dir = Path(tables_dir)
    figures_dir = Path(figures_dir)

    print("Loading Part B runs...")
    runs = load_combined_runs(results_dir)
    print(f"Loaded {len(runs)} combined runs (Single GA baseline + 7 Part B methods)")

    print("Computing summaries and statistical tests...")
    summary = summarize_part_b(runs)
    inst_df, sum_df = compute_win_tie_loss(runs)
    center_df = analysis_center_vs_offset(runs)
    off_center_df = analysis_off_center(runs)
    scaling_df = analysis_scaling_n(inst_df)
    res_df = analysis_equal_bits_vs_resolution(runs)
    lose_df = analysis_losing_cases(runs, inst_df)

    # Save CSVs
    results_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(results_dir / "partB_summary.csv", index=False)
    inst_df.to_csv(results_dir / "partB_instance_results.csv", index=False)
    sum_df.to_csv(results_dir / "partB_win_loss.csv", index=False)
    center_df.to_csv(results_dir / "partB_center_offset.csv", index=False)
    off_center_df.to_csv(results_dir / "partB_off_center.csv", index=False)
    scaling_df.to_csv(results_dir / "partB_scaling_n.csv", index=False)
    res_df.to_csv(results_dir / "partB_resolution_ab.csv", index=False)
    lose_df.to_csv(results_dir / "partB_losing_cases.csv", index=False)

    print("Writing LaTeX tables...")
    write_part_b_tables(summary, sum_df, center_df, res_df, lose_df, tables_dir)
    print(f"Wrote Part B LaTeX tables to {tables_dir}")

    # Visualizations
    win_loss_fig = plot_win_loss_summary(sum_df, figures_dir)
    scaling_fig = plot_scaling_by_dimension(scaling_df, figures_dir)
    print(f"Generated {win_loss_fig} and {scaling_fig}")

    # Check for curve files
    curves_path_b = results_dir / "partB_curves.npz"
    curves_path_a = results_dir / "partA_curves.npz"
    conv_count = 0
    if curves_path_b.exists() and curves_path_a.exists():
        print("Loading curves for convergence plots...")
        with np.load(curves_path_b) as data_b, np.load(curves_path_a) as data_a:
            curves = {}
            for k in data_b.files:
                if not k.startswith("sample_evals_"):
                    curves[k] = data_b[k]
            for k in data_a.files:
                if "_baseline_" in k:
                    curves[k] = data_a[k]
            grid = data_b["sample_evals_P100"]

        print("Plotting Part B convergence figures...")
        conv_count = plot_part_b_convergence(runs, curves, grid, figures_dir)
        print(f"Plotted {conv_count} Part B convergence figures in {figures_dir}")
    else:
        print("Curves not yet generated; skipped convergence plots.")

    print("\n=== Part B Summary Results ===")
    print(sum_df.to_string(index=False))

    return {
        "runs": runs,
        "summary": summary,
        "win_loss": sum_df,
        "center_offset": center_df,
        "off_center": off_center_df,
        "scaling": scaling_df,
        "resolution_ab": res_df,
        "losing_cases": lose_df,
        "conv_count": conv_count,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Part B outputs.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--tables-dir", type=Path, default=Path("report/tables"))
    parser.add_argument("--figures-dir", type=Path, default=Path("figures"))
    args = parser.parse_args()
    generate_all_part_b(args.results_dir, args.tables_dir, args.figures_dir)


if __name__ == "__main__":
    main()
