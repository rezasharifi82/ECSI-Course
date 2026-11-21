"""Convergence and sensitivity figures for Part A.

The figures use only the saved runs and sampled curves. Gaps are plotted on a
log scale and clipped at 1e-12 so a run that reaches f* remains drawable.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.stats import (
    BASELINE_NAME,
    FACTORS,
    FACTOR_LABELS,
    FUNCTION_ORDER,
    INSTANCE_ORDER,
    MAX_EVALS,
    curve_matrix,
)

GAP_FLOOR = 1e-12
LEVEL_COLORS = {
    "P=50": "tab:blue",
    "P=200": "tab:orange",
    "pc=0.6": "tab:green",
    "pc=0.95": "tab:red",
    "pm=0.1/L": "tab:purple",
    "pm=5/L": "tab:brown",
}


def _f_star(runs, function: str, n: int) -> float:
    return float(runs[(runs["function"] == function) & (runs["n"] == n)]["f_star"].iloc[0])


def _median_gap(runs, curves, grids, function: str, n: int, config: str):
    grid, matrix = curve_matrix(runs, curves, grids, function, n, config)
    values = np.maximum(np.median(matrix, axis=0) - _f_star(runs, function, n), GAP_FLOOR)
    return grid, values


def _draw_baseline_panel(axis, runs, curves, grids, function: str, n: int) -> None:
    grid, matrix = curve_matrix(runs, curves, grids, function, n, BASELINE_NAME)
    gaps = np.maximum(matrix - _f_star(runs, function, n), GAP_FLOOR)
    median = np.median(gaps, axis=0)
    lower = np.percentile(gaps, 25, axis=0)
    upper = np.percentile(gaps, 75, axis=0)

    axis.fill_between(grid, lower, upper, color="tab:blue", alpha=0.22, linewidth=0, label="IQR")
    axis.plot(grid, median, color="tab:blue", linewidth=1.4, label="median")
    axis.set_yscale("log")
    axis.set_xlim(0, MAX_EVALS)
    axis.set_xlabel("Objective evaluations")
    axis.set_ylabel("Best gap to $f^*$")
    axis.set_title(f"{function}, $n={n}$")
    axis.grid(True, which="both", alpha=0.25)


def plot_baseline_convergence(runs, curves, grids, figures_dir: Path) -> int:
    """One median-plus-IQR figure per instance, plus dimension grid figures."""
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    written = 0

    for function, n in INSTANCE_ORDER:
        figure, axis = plt.subplots(figsize=(5.4, 3.8))
        _draw_baseline_panel(axis, runs, curves, grids, function, n)
        axis.legend(fontsize=8, loc="upper right")
        figure.tight_layout()
        figure.savefig(figures_dir / f"partA_baseline_{function}_n{n}.pdf")
        plt.close(figure)
        written += 1

    for dimension in (10, 30, 50):
        functions = list(FUNCTION_ORDER)
        figure, axes = plt.subplots(3, 3, figsize=(13.0, 9.8), sharex=True)
        for axis, function in zip(axes.ravel(), functions):
            _draw_baseline_panel(axis, runs, curves, grids, function, dimension)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        figure.suptitle(f"Baseline median and interquartile band, $n={dimension}$", y=0.995)
        figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.925))
        figure.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.965),
            ncol=2,
            frameon=False,
        )
        figure.savefig(figures_dir / f"partA_baseline_grid_n{dimension}.pdf")
        plt.close(figure)
        written += 1

    figure, axis = plt.subplots(figsize=(5.6, 3.8))
    _draw_baseline_panel(axis, runs, curves, grids, "F16", 2)
    axis.legend(fontsize=8, loc="upper right")
    figure.tight_layout()
    figure.savefig(figures_dir / "partA_baseline_grid_F16.pdf")
    plt.close(figure)
    written += 1
    return written


def plot_ofat(runs, curves, grids, figures_dir: Path) -> int:
    """One three-panel figure per instance: P, pc, and pm overlays."""
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    written = 0

    for function, n in INSTANCE_ORDER:
        figure, axes = plt.subplots(3, 1, figsize=(7.4, 9.6), sharex=True)
        for axis, factor in zip(axes, FACTORS):
            grid, values = _median_gap(runs, curves, grids, function, n, BASELINE_NAME)
            axis.plot(grid, values, color="black", linewidth=1.6, label="baseline")
            for level in FACTORS[factor]:
                grid, values = _median_gap(runs, curves, grids, function, n, level)
                axis.plot(
                    grid,
                    values,
                    color=LEVEL_COLORS[level],
                    linewidth=1.2,
                    label=level,
                )
            axis.set_yscale("log")
            axis.set_xlim(0, MAX_EVALS)
            axis.set_ylabel("Best gap to $f^*$")
            axis.set_title(FACTOR_LABELS[factor])
            axis.grid(True, which="both", alpha=0.25)
            axis.legend(fontsize=8, loc="upper right")
        axes[-1].set_xlabel("Objective evaluations")
        figure.suptitle(f"{function}, $n={n}$: OFAT median convergence", y=0.995)
        figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.975))
        figure.savefig(figures_dir / f"partA_ofat_{function}_n{n}.pdf")
        plt.close(figure)
        written += 1
    return written


def plot_effect_by_dimension(effects_by_n, figures_dir: Path) -> int:
    """Median gap ratio versus n for each factor, one panel per factor."""
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 3, figsize=(14.0, 4.2))

    for axis, factor in zip(axes, FACTORS):
        subset = effects_by_n[effects_by_n["factor"] == factor]
        for level in FACTORS[factor]:
            series = subset[subset["level"] == level].sort_values("n")
            ratios = series["median_effect_ratio"].to_numpy(dtype=float)
            ratios = np.where(np.isfinite(ratios), ratios, np.nan)
            axis.plot(
                series["n"].to_numpy(dtype=int),
                ratios,
                marker="o",
                linewidth=1.4,
                color=LEVEL_COLORS[level],
                label=level,
            )
        axis.axhline(1.0, color="gray", linestyle="--", linewidth=1.0)
        axis.set_xscale("log")
        axis.set_xticks([10, 30, 50])
        axis.set_xticklabels(["10", "30", "50"])
        axis.set_xticks([], minor=True)
        axis.set_yscale("log")
        axis.set_xlabel("Dimension $n$")
        axis.set_ylabel("Median gap ratio (level / baseline)")
        axis.set_title(FACTOR_LABELS[factor])
        axis.grid(True, which="both", alpha=0.25)
        axis.legend(fontsize=8)

    figure.suptitle("Median effect across the nine variable functions, by dimension", y=1.02)
    figure.tight_layout()
    figure.savefig(figures_dir / "partA_effect_by_dimension.pdf", bbox_inches="tight")
    plt.close(figure)
    return 1


def plot_all(runs, curves, grids, effects_by_n, figures_dir: Path) -> dict[str, int]:
    baseline = plot_baseline_convergence(runs, curves, grids, figures_dir)
    ofat = plot_ofat(runs, curves, grids, figures_dir)
    effects = plot_effect_by_dimension(effects_by_n, figures_dir)
    return {"baseline": baseline, "ofat": ofat, "effects": effects}
