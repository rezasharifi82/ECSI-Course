"""Generate every Part A table and figure from the saved results.

Run from the repository root:

    python -m src.part_a_outputs

This reads `results/partA_runs.parquet` and `results/partA_curves.npz`, writes
derived CSV files back to `results/`, LaTeX tables to `report/tables/`, and
vector PDF figures to `figures/`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from src.plots import plot_all
from src.stats import (
    baseline_table,
    difficulty_table,
    effects_by_dimension,
    load_part_a,
    sensitivity_summary,
    sensitivity_table,
    summarize,
    write_tables,
)


def generate_all(
    results_dir: Path = Path("results"),
    tables_dir: Path = Path("report/tables"),
    figures_dir: Path = Path("figures"),
) -> dict:
    results_dir = Path(results_dir)
    tables_dir = Path(tables_dir)
    figures_dir = Path(figures_dir)

    runs, curves, grids = load_part_a(results_dir)
    summary = summarize(runs)
    baseline = baseline_table(summary)
    difficulty = difficulty_table(summary)
    sensitivity = sensitivity_table(runs)
    summary_table = sensitivity_summary(sensitivity)
    effects = effects_by_dimension(sensitivity)

    results_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(results_dir / "partA_summary.csv", index=False)
    baseline.to_csv(results_dir / "partA_baseline_summary.csv", index=False)
    difficulty.to_csv(results_dir / "partA_difficulty.csv", index=False)
    sensitivity.to_csv(results_dir / "partA_sensitivity.csv", index=False)
    summary_table.to_csv(results_dir / "partA_sensitivity_summary.csv", index=False)
    effects.to_csv(results_dir / "partA_effects_by_dimension.csv", index=False)

    write_tables(
        summary,
        baseline,
        difficulty,
        sensitivity,
        summary_table,
        effects,
        tables_dir,
    )
    counts = plot_all(runs, curves, grids, effects, figures_dir)

    print(f"loaded {len(runs)} runs and {len(curves)} curves")
    print(f"summary rows: {len(summary)}, sensitivity rows: {len(sensitivity)}")
    print(f"tables: {len(list(tables_dir.glob('partA_*.tex')))} in {tables_dir}")
    print(
        f"figures: {counts['baseline']} baseline, {counts['ofat']} OFAT, "
        f"{counts['effects']} effect-by-dimension in {figures_dir}"
    )
    print("sensitivity summary:")
    print(summary_table.to_string(index=False))
    return {
        "runs": runs,
        "summary": summary,
        "baseline": baseline,
        "difficulty": difficulty,
        "sensitivity": sensitivity,
        "sensitivity_summary": summary_table,
        "effects_by_dimension": effects,
        "figure_counts": counts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Part A tables and figures from saved results.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--tables-dir", type=Path, default=Path("report/tables"))
    parser.add_argument("--figures-dir", type=Path, default=Path("figures"))
    args = parser.parse_args()
    generate_all(args.results_dir, args.tables_dir, args.figures_dir)


if __name__ == "__main__":
    main()
