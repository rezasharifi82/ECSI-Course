"""Convergence and comparison figures for Part B.

Reads results/partB_runs.parquet, results/partB_curves.npz,
and baseline curves from results/partA_curves.npz.
Generates:
  1. Convergence plots comparing Single GA vs Partitioned methods (median + IQR).
  2. Summary bar chart of Win / Tie / Loss counts.
  3. Dimensional scaling trends.
  4. Center vs Offset comparison.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.benchmarks import BENCHMARKS
from src.part_b_stats import (
    CENTER_FUNCTIONS,
    OFF_CENTER_FUNCTIONS,
    PART_B_METHODS,
    PARTITION_SLUGS,
)
from src.stats import FUNCTION_ORDER, INSTANCE_ORDER, MAX_EVALS

GAP_FLOOR = 1e-12

METHOD_COLORS = {
    "baseline": "black",
    "k2a": "tab:blue",
    "k4a": "tab:orange",
    "2x2a": "tab:green",
    "k2b": "tab:cyan",
    "k4b": "tab:olive",
    "k2c": "tab:red",
    "k2d": "tab:purple",
}

METHOD_LABELS = {
    "baseline": "Single GA",
    "k2a": "$k=2$ (a)",
    "k4a": "$k=4$ (a)",
    "2x2a": "$2\\times 2$ (a)",
    "k2b": "$k=2$ (b)",
    "k4b": "$k=4$ (b)",
    "k2c": "$k=2$ (c, 37%)",
    "k2d": "$k=2$ (d, 5% ovlp)",
}


def _get_curve_matrix(
    runs: pd.DataFrame,
    curves: dict,
    function: str,
    n: int,
    method_slug: str,
) -> np.ndarray:
    sub = runs[(runs["function"] == function) & (runs["n"] == n) & (runs["method_slug"] == method_slug)]
    rows = []
    for r in range(len(sub)):
        key = f"{function}_n{n}_{method_slug}_r{r:02d}"
        rows.append(curves[key])
    return np.asarray(rows)


def plot_part_b_convergence(
    runs: pd.DataFrame,
    curves: dict,
    grid: np.ndarray,
    figures_dir: Path,
) -> int:
    """Plot convergence curves for Part B methods vs Single GA baseline."""
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    count = 0

    for function, n in INSTANCE_ORDER:
        f_star = BENCHMARKS[function].f_star(n)
        fig, ax = plt.subplots(figsize=(6.2, 4.2))

        # Baseline with IQR
        base_mat = _get_curve_matrix(runs, curves, function, n, "baseline")
        base_gaps = np.maximum(base_mat - f_star, GAP_FLOOR)
        base_med = np.median(base_gaps, axis=0)
        base_p25 = np.percentile(base_gaps, 25, axis=0)
        base_p75 = np.percentile(base_gaps, 75, axis=0)

        ax.fill_between(grid, base_p25, base_p75, color="black", alpha=0.15, linewidth=0)
        ax.plot(grid, base_med, color="black", linewidth=2.0, linestyle="--", label="Single GA")

        # Partitioned methods medians
        for slug in ("k2a", "k4a", "2x2a", "k2c", "k2d"):
            m_mat = _get_curve_matrix(runs, curves, function, n, slug)
            m_gaps = np.maximum(m_mat - f_star, GAP_FLOOR)
            m_med = np.median(m_gaps, axis=0)
            ax.plot(grid, m_med, color=METHOD_COLORS[slug], linewidth=1.4, label=METHOD_LABELS[slug])

        ax.set_yscale("log")
        ax.set_xlim(0, MAX_EVALS)
        ax.set_xlabel("Objective evaluations", fontsize=10)
        ax.set_ylabel("Best gap to $f^*$", fontsize=10)
        ax.set_title(f"Part B: {function} ($n={n}$)", fontsize=11, fontweight="bold")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(fontsize=7.5, loc="upper right", framealpha=0.9)
        fig.tight_layout()
        fig.savefig(figures_dir / f"partB_convergence_{function}_n{n}.pdf")
        fig.savefig(figures_dir / f"partB_convergence_{function}_n{n}.png", dpi=150)
        plt.close(fig)
        count += 1

    return count


def plot_win_loss_summary(sum_df: pd.DataFrame, figures_dir: Path) -> Path:
    """Stacked horizontal bar chart of Wins, Ties, Losses for Part B methods."""
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    methods = sum_df["method"].tolist()[::-1]
    wins = sum_df["wins"].to_numpy()[::-1]
    ties = sum_df["ties"].to_numpy()[::-1]
    losses = sum_df["losses"].to_numpy()[::-1]

    y = np.arange(len(methods))
    h = 0.55

    ax.barh(y, wins, h, label="Win (significantly better)", color="#2ca02c", edgecolor="none")
    ax.barh(y, ties, h, left=wins, label="Tie (no significant diff)", color="#7f7f7f", alpha=0.6, edgecolor="none")
    ax.barh(y, losses, h, left=wins + ties, label="Loss (significantly worse)", color="#d62728", edgecolor="none")

    ax.set_yticks(y)
    ax.set_yticklabels(methods, fontsize=9.5)
    ax.set_xlabel("Number of Benchmark Instances (Total 28)", fontsize=10)
    ax.set_title("Partitioned GA vs. Single GA Baseline (Wilcoxon-Holm, $\\alpha=0.05$)", fontsize=11, fontweight="bold")
    ax.set_xlim(0, 28)
    ax.legend(loc="lower right", fontsize=8.5, framealpha=0.9)
    ax.grid(axis="x", alpha=0.3)

    for i in range(len(methods)):
        if wins[i] > 0:
            ax.text(wins[i] / 2, i, str(wins[i]), ha="center", va="center", color="white", fontweight="bold", fontsize=9)
        if ties[i] > 0:
            ax.text(wins[i] + ties[i] / 2, i, str(ties[i]), ha="center", va="center", color="white", fontweight="bold", fontsize=9)
        if losses[i] > 0:
            ax.text(wins[i] + ties[i] + losses[i] / 2, i, str(losses[i]), ha="center", va="center", color="white", fontweight="bold", fontsize=9)

    fig.tight_layout()
    pdf_path = figures_dir / "partB_win_loss_summary.pdf"
    fig.savefig(pdf_path)
    fig.savefig(figures_dir / "partB_win_loss_summary.png", dpi=150)
    plt.close(fig)
    return pdf_path


def plot_scaling_by_dimension(scaling_df: pd.DataFrame, figures_dir: Path) -> Path:
    """Plot performance gap ratio vs dimension n for partitioned methods."""
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    dims = [10, 30, 50]

    for slug in ("k2a", "k4a", "2x2a", "k2b", "k4b"):
        sub = scaling_df[scaling_df["method_slug"] == slug]
        ratios = [float(sub[sub["n"] == n]["median_ratio"].iloc[0]) for n in dims]
        ax.plot(dims, ratios, marker="o", label=METHOD_LABELS[slug], color=METHOD_COLORS[slug], linewidth=1.6)

    ax.axhline(1.0, color="black", linestyle="--", alpha=0.7, label="Single GA Baseline")
    ax.set_xlabel("Problem Dimension $n$", fontsize=10)
    ax.set_ylabel("Median Gap Ratio (Method / Baseline)", fontsize=10)
    ax.set_title("Impact of Dimension on Partitioned Search Efficacy", fontsize=11, fontweight="bold")
    ax.set_xticks(dims)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")

    fig.tight_layout()
    pdf_path = figures_dir / "partB_scaling_by_dimension.pdf"
    fig.savefig(pdf_path)
    fig.savefig(figures_dir / "partB_scaling_by_dimension.png", dpi=150)
    plt.close(fig)
    return pdf_path
