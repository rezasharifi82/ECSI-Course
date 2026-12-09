"""Figures for the HW3 report. Reads CSVs/npz in the project root, writes
PDF+PNG into report/. Run after experiments.py."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from benchmarks import BENCHMARKS
from operators import sbx_beta

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "report"
GRID_PANELS = ["F1_n30", "F3_n30", "F8_n50", "F9_n10", "F10_n30", "F16_n2"]


def _save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)
    print(f"wrote report/{name}.pdf")


def convergence_grid():
    data = np.load(ROOT / "curves.npz")
    grid = data["_evals_grid"]
    sig = pd.read_csv(ROOT / "significance.csv").set_index("instance")
    fig, axes = plt.subplots(2, 3, figsize=(9, 5.2), constrained_layout=True)
    for ax, inst in zip(axes.flat, GRID_PANELS):
        fid, n = inst.rsplit("_n", 1)
        f_star = float(sig.loc[inst, "f_star"])
        for algo, color in (("binary", "#c0392b"), ("real", "#2471a3")):
            curves = data[f"{inst}_{algo}"]
            gap = curves - f_star
            med = np.median(gap, axis=0)
            q25, q75 = np.percentile(gap, [25, 75], axis=0)
            ax.plot(grid, med, color=color, lw=1.8, label=algo)
            ax.fill_between(grid, q25, q75, color=color, alpha=0.18)
        ax.set_yscale("log")
        ax.set_title(f"{fid} n={n} ({sig.loc[inst, 'verdict']})", fontsize=10)
        ax.set_xlabel("function evaluations")
        ax.grid(True, which="both", alpha=0.25)
    axes[0, 0].set_ylabel("median gap $f-f^*$")
    axes[1, 0].set_ylabel("median gap $f-f^*$")
    axes[0, 2].legend(loc="upper right", fontsize=9)
    _save(fig, "convergence_grid")


def eta_ablation():
    df = pd.read_csv(ROOT / "eta_ablation.csv")
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.2), constrained_layout=True)
    for ax, inst in zip(axes, ["F9_n10", "F10_n10", "F11_n10"]):
        sub = df[df.instance == inst].sort_values("eta_c")
        ax.plot(sub.eta_c, sub["median"], "o-", color="#2471a3", lw=1.8)
        ax.set_yscale("log")
        ax.set_title(inst.replace("_n", " n="))
        ax.set_xlabel(r"distribution index $\eta_c$")
        ax.grid(True, which="both", alpha=0.25)
    axes[0].set_ylabel("median final value (log scale)")
    _save(fig, "eta_ablation")


def selection_factorial():
    df = pd.read_csv(ROOT / "selection_factorial.csv")
    pivot = df.pivot(index="instance", columns=["representation", "selection"],
                     values="median").reindex(["F9_n10", "F10_n10", "F11_n10"])
    fig, ax = plt.subplots(figsize=(8, 4.3))
    fig.subplots_adjust(top=0.74, bottom=0.16, left=0.10, right=0.97)
    x = np.arange(len(pivot))
    w = 0.18
    cells = [("binary", "tournament", "#c0392b"), ("binary", "uniform", "#e5989b"),
             ("real", "tournament", "#2471a3"), ("real", "uniform", "#85c1e9")]
    for i, (rep, sel, color) in enumerate(cells):
        short = {"binary": "bin", "real": "real", "tournament": "tourn",
                 "uniform": "unif"}[rep] + "/" + {"tournament": "tourn",
                 "uniform": "unif"}[sel]
        ax.bar(x + (i - 1.5) * w, pivot[(rep, sel)].to_numpy(), width=w,
               color=color, label=short)
    ax.set_yscale("log")
    ax.set_xticks(x, [i.split("_")[0] + " n=10" for i in pivot.index])
    ax.set_ylabel("median final value (log scale)")
    ax.set_xlabel("instance")
    ax.set_ylim(0.5, 300)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=9, loc="upper center", ncol=4,
               frameon=False, bbox_to_anchor=(0.5, 1.0))
    ax.grid(True, which="both", axis="y", alpha=0.25)
    _save(fig, "selection_factorial")


def beta_distribution():
    rng = np.random.default_rng(20261120)
    beta = sbx_beta(rng.random(200_000), 5)
    fig, ax = plt.subplots(figsize=(7, 3.4), constrained_layout=True)
    ax.hist(beta, bins=120, range=(0, 3), color="#2471a3", alpha=0.85)
    ax.axvline(1.0, color="#c0392b", ls="--", lw=1.5, label=r"$\beta=1$ (parents copied)")
    ax.set_xlabel(r"spread factor $\beta_q$ ($\eta_c=5$, 200k draws)")
    ax.set_ylabel("count")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.25)
    print(f"beta check: frac<1={float((beta<1).mean()):.4f} "
          f"P>2={float((beta>2).mean()):.5f}")
    _save(fig, "beta_distribution")


if __name__ == "__main__":
    convergence_grid()
    eta_ablation()
    selection_factorial()
    beta_distribution()
