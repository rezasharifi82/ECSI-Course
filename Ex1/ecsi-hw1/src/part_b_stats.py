"""Statistics and LaTeX tables for Part B: Partitioned Parallel Search.

Reads results/partB_runs.parquet and results/partA_runs.parquet (baseline).
Performs Mann-Whitney U tests with Holm correction against the single GA baseline.
Implements the 5 required analyses:
  1. Center-optimum: midpoint vs offset cut (k2a vs k2c)
  2. Off-center / boundary functions (F5, F8, F12, F16)
  3. Scaling with dimension n (10 vs 30 vs 50)
  4. Equal bits vs equal resolution (a vs b)
  5. Detailed autopsy of losing cases
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from src.benchmarks import BENCHMARKS
from src.stats import (
    FUNCTION_ORDER,
    INSTANCE_INDEX,
    INSTANCE_ORDER,
    RUNS,
    holm_adjust,
    latex_number,
    success_threshold,
)

PART_B_METHODS = (
    ("Single GA", "baseline"),
    ("k=2 (a)", "k2a"),
    ("k=4 (a)", "k4a"),
    ("2x2 (a)", "2x2a"),
    ("k=2 (b)", "k2b"),
    ("k=4 (b)", "k4b"),
    ("k=2 (c)", "k2c"),
    ("k=2 (d)", "k2d"),
)
METHOD_NAMES = [name for name, _ in PART_B_METHODS]
METHOD_SLUGS = [slug for _, slug in PART_B_METHODS]
PARTITION_SLUGS = [slug for _, slug in PART_B_METHODS if slug != "baseline"]

CENTER_FUNCTIONS = ("F1", "F3", "F6", "F9", "F10", "F11")
OFF_CENTER_FUNCTIONS = ("F5", "F8", "F12", "F16")


def load_combined_runs(results_dir: Path = Path("results")) -> pd.DataFrame:
    results_dir = Path(results_dir)
    df_b = pd.read_parquet(results_dir / "partB_runs.parquet")
    df_a = pd.read_parquet(results_dir / "partA_runs.parquet")

    # Filter Part A for baseline
    baseline_a = df_a[df_a["config_slug"] == "baseline"].copy()
    baseline_a["method"] = "Single GA"
    baseline_a["method_slug"] = "baseline"
    baseline_a["variant"] = "none"
    baseline_a["k"] = 1
    baseline_a["region_of_best"] = 0

    # Bounds for baseline
    lo_bounds, hi_bounds = [], []
    for row in baseline_a.itertuples():
        b = BENCHMARKS[row.function]
        lo, hi = b.bounds(row.n)
        lo_bounds.append(float(lo[0]))
        hi_bounds.append(float(hi[0]))
    baseline_a["best_region_lo"] = lo_bounds
    baseline_a["best_region_hi"] = hi_bounds

    common_cols = [
        "function", "n", "L", "method", "method_slug", "variant", "k", "run", "seed",
        "final_best", "evals_used", "f_star", "wall_time",
        "region_of_best", "best_region_lo", "best_region_hi",
    ]
    combined = pd.concat([baseline_a[common_cols], df_b[common_cols]], ignore_index=True)
    return combined


def summarize_part_b(runs: pd.DataFrame) -> pd.DataFrame:
    records = []
    for (function, n), group in runs.groupby(["function", "n"], sort=False):
        f_star = float(group["f_star"].iloc[0])
        for name, slug in PART_B_METHODS:
            m_data = group[group["method_slug"] == slug]["final_best"].to_numpy()
            if len(m_data) == 0:
                continue
            records.append({
                "function": function,
                "n": int(n),
                "method": name,
                "method_slug": slug,
                "f_star": f_star,
                "mean": float(np.mean(m_data)),
                "std": float(np.std(m_data, ddof=1)),
                "median": float(np.median(m_data)),
                "best": float(np.min(m_data)),
                "median_gap": float(np.median(m_data) - f_star),
            })
    return pd.DataFrame(records)


def compute_win_tie_loss(runs: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compare each partitioned method vs Single GA using Wilcoxon + Holm adjustment."""
    instance_records = []
    
    for (function, n), group in runs.groupby(["function", "n"], sort=False):
        f_star = float(group["f_star"].iloc[0])
        base_vals = group[group["method_slug"] == "baseline"]["final_best"].to_numpy()
        base_med = float(np.median(base_vals))

        raw_pvals = []
        method_list = []
        for name, slug in PART_B_METHODS:
            if slug == "baseline":
                continue
            m_vals = group[group["method_slug"] == slug]["final_best"].to_numpy()
            # Wilcoxon rank-sum / Mann-Whitney U
            try:
                stat, pval = mannwhitneyu(m_vals, base_vals, alternative="two-sided")
            except ValueError:
                pval = 1.0
            raw_pvals.append(float(pval))
            method_list.append((name, slug, m_vals))

        adj_pvals = holm_adjust(raw_pvals)

        for (name, slug, m_vals), raw_p, adj_p in zip(method_list, raw_pvals, adj_pvals):
            m_med = float(np.median(m_vals))
            tol = 1e-12 * max(1.0, abs(m_med), abs(base_med))
            if adj_p < 0.05:
                if m_med < base_med - tol:
                    outcome = "win"
                elif m_med > base_med + tol:
                    outcome = "loss"
                else:
                    outcome = "tie"
            else:
                outcome = "tie"

            gap_m = max(0.0, m_med - f_star)
            gap_b = max(0.0, base_med - f_star)
            ratio = gap_m / gap_b if gap_b > 1e-12 else (1.0 if gap_m <= 1e-12 else np.inf)

            instance_records.append({
                "function": function,
                "n": int(n),
                "method": name,
                "method_slug": slug,
                "baseline_median": base_med,
                "method_median": m_med,
                "gap_ratio": ratio,
                "raw_p": raw_p,
                "adj_p": adj_p,
                "outcome": outcome,
            })

    inst_df = pd.DataFrame(instance_records)

    # Summary table per method
    summary_records = []
    for name, slug in PART_B_METHODS:
        if slug == "baseline":
            continue
        sub = inst_df[inst_df["method_slug"] == slug]
        wins = int((sub["outcome"] == "win").sum())
        ties = int((sub["outcome"] == "tie").sum())
        losses = int((sub["outcome"] == "loss").sum())
        median_ratio = float(np.median(sub["gap_ratio"].replace([np.inf, -np.inf], np.nan).dropna()))
        summary_records.append({
            "method": name,
            "method_slug": slug,
            "wins": wins,
            "ties": ties,
            "losses": losses,
            "median_gap_ratio": median_ratio,
        })
    sum_df = pd.DataFrame(summary_records)
    return inst_df, sum_df


def analysis_center_vs_offset(runs: pd.DataFrame) -> pd.DataFrame:
    """Analysis 1: Center-optimum functions (midpoint k2a vs 37% offset k2c)."""
    records = []
    for (function, n), group in runs.groupby(["function", "n"], sort=False):
        if function not in CENTER_FUNCTIONS:
            continue
        f_star = float(group["f_star"].iloc[0])
        vals_a = group[group["method_slug"] == "k2a"]["final_best"].to_numpy()
        vals_c = group[group["method_slug"] == "k2c"]["final_best"].to_numpy()
        med_a = float(np.median(vals_a))
        med_c = float(np.median(vals_c))
        try:
            _, pval = mannwhitneyu(vals_a, vals_c, alternative="two-sided")
        except ValueError:
            pval = 1.0

        records.append({
            "function": function,
            "n": int(n),
            "median_k2a": med_a,
            "median_k2c": med_c,
            "gap_k2a": med_a - f_star,
            "gap_k2c": med_c - f_star,
            "p_val": float(pval),
            "winner": "k2a (midpoint)" if (pval < 0.05 and med_a < med_c) else ("k2c (37%)" if (pval < 0.05 and med_c < med_a) else "tie"),
        })
    df = pd.DataFrame(records)
    df["adj_p"] = holm_adjust(df["p_val"])
    return df


def analysis_off_center(runs: pd.DataFrame) -> pd.DataFrame:
    """Analysis 2: Off-center and boundary functions (F5, F8, F12, F16)."""
    records = []
    for (function, n), group in runs.groupby(["function", "n"], sort=False):
        if function not in OFF_CENTER_FUNCTIONS:
            continue
        f_star = float(group["f_star"].iloc[0])
        base_med = float(np.median(group[group["method_slug"] == "baseline"]["final_best"]))
        k2a_med = float(np.median(group[group["method_slug"] == "k2a"]["final_best"]))
        k4a_med = float(np.median(group[group["method_slug"] == "k4a"]["final_best"]))
        c_med = float(np.median(group[group["method_slug"] == "k2c"]["final_best"]))
        d_med = float(np.median(group[group["method_slug"] == "k2d"]["final_best"]))
        records.append({
            "function": function,
            "n": int(n),
            "f_star": f_star,
            "baseline": base_med,
            "k2a": k2a_med,
            "k4a": k4a_med,
            "k2c": c_med,
            "k2d": d_med,
        })
    return pd.DataFrame(records)


def analysis_scaling_n(inst_df: pd.DataFrame) -> pd.DataFrame:
    """Analysis 3: Scaling with dimension n (10 vs 30 vs 50)."""
    records = []
    for n in (10, 30, 50):
        sub = inst_df[inst_df["n"] == n]
        for slug in PARTITION_SLUGS:
            m_sub = sub[sub["method_slug"] == slug]
            records.append({
                "n": n,
                "method_slug": slug,
                "wins": int((m_sub["outcome"] == "win").sum()),
                "ties": int((m_sub["outcome"] == "tie").sum()),
                "losses": int((m_sub["outcome"] == "loss").sum()),
                "median_ratio": float(np.median(m_sub["gap_ratio"].replace([np.inf, -np.inf], np.nan).dropna())),
            })
    return pd.DataFrame(records)


def analysis_equal_bits_vs_resolution(runs: pd.DataFrame) -> pd.DataFrame:
    """Analysis 4: (a) equal bits vs (b) equal resolution."""
    records = []
    for (function, n), group in runs.groupby(["function", "n"], sort=False):
        f_star = float(group["f_star"].iloc[0])
        for k in (2, 4):
            vals_a = group[group["method_slug"] == f"k{k}a"]["final_best"].to_numpy()
            vals_b = group[group["method_slug"] == f"k{k}b"]["final_best"].to_numpy()
            med_a = float(np.median(vals_a))
            med_b = float(np.median(vals_b))
            try:
                _, pval = mannwhitneyu(vals_a, vals_b, alternative="two-sided")
            except ValueError:
                pval = 1.0
            records.append({
                "function": function,
                "n": int(n),
                "k": k,
                "median_a": med_a,
                "median_b": med_b,
                "p_val": float(pval),
                "winner": "(a) finer grid" if (pval < 0.05 and med_a < med_b) else ("(b) equal res" if (pval < 0.05 and med_b < med_a) else "tie"),
            })
    df = pd.DataFrame(records)
    df["adj_p"] = holm_adjust(df["p_val"])
    return df


def analysis_losing_cases(runs: pd.DataFrame, inst_df: pd.DataFrame) -> pd.DataFrame:
    """Analysis 5: Autopsy of cases where partitioned GA significantly loses to Single GA."""
    losing_instances = inst_df[inst_df["outcome"] == "loss"]
    records = []

    for row in losing_instances.itertuples():
        b = BENCHMARKS[row.function]
        lo, hi = b.bounds(row.n)
        optima = b.optima(row.n)
        opt_x1 = float(optima[0][0]) if len(optima) > 0 else 0.0

        sub = runs[(runs["function"] == row.function) & (runs["n"] == row.n) & (runs["method_slug"] == row.method_slug)]
        best_regions = sub["region_of_best"].value_counts().to_dict()

        # Check relation to cuts
        # For k=2 midpoint: cut is at (lo[0]+hi[0])/2
        mid = (lo[0] + hi[0]) / 2.0
        width = hi[0] - lo[0]
        
        # Determine status
        if abs(opt_x1 - mid) < 1e-4:
            relation = "sat on cut"
        elif opt_x1 < lo[0] or opt_x1 > hi[0]:
            relation = "excluded"
        else:
            relation = "interior / budget dilution"

        records.append({
            "function": row.function,
            "n": row.n,
            "method": row.method,
            "baseline_median": row.baseline_median,
            "method_median": row.method_median,
            "adj_p": row.adj_p,
            "opt_x1": opt_x1,
            "region_dist": str(best_regions),
            "relation_to_cut": relation,
        })
    return pd.DataFrame(records)


def _write_table(path: Path, caption: str, label: str, header: str, rows: list[str], column_spec: str, longtable: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if longtable:
        lines = [
            r"\begin{longtable}{" + column_spec + "}",
            r"\caption{" + caption + r"} \label{" + label + r"} \\",
            r"\toprule",
            header + r" \\",
            r"\midrule",
            r"\endfirsthead",
            r"\multicolumn{" + str(len(column_spec)) + r"}{c}{{\bfseries Continued from previous page}} \\",
            r"\toprule",
            header + r" \\",
            r"\midrule",
            r"\endhead",
            r"\midrule",
            r"\multicolumn{" + str(len(column_spec)) + r"}{r}{{Continued on next page}} \\",
            r"\bottomrule",
            r"\endfoot",
            r"\bottomrule",
            r"\endlastfoot",
            *rows,
            r"\end{longtable}",
        ]
    else:
        lines = [
            r"\begin{table}[t]",
            r"\centering",
            r"\caption{" + caption + "}",
            r"\label{" + label + "}",
            r"\begin{tabular}{" + column_spec + "}",
            r"\toprule",
            header + r" \\",
            r"\midrule",
            *rows,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
        ]
    path.write_text("\n".join(lines) + "\n")


def write_part_b_tables(
    summary: pd.DataFrame,
    sum_df: pd.DataFrame,
    center_df: pd.DataFrame,
    res_df: pd.DataFrame,
    lose_df: pd.DataFrame,
    tables_dir: Path = Path("report/tables"),
) -> None:
    tables_dir = Path(tables_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)

    # 1. Per-dimension summaries
    for n in (10, 30, 50):
        sub = summary[summary["n"] == n]
        rows = [
            f"{row.function} & {row.method} & {latex_number(row.mean)} & {latex_number(row.std)} & "
            f"{latex_number(row.median)} & {latex_number(row.best)} \\\\"
            for row in sub.itertuples()
        ]
        _write_table(
            tables_dir / f"partB_summary_n{n}.tex",
            caption=f"Part B comparison at $n={n}$: Mean, standard deviation, median, and best final value over 30 runs.",
            label=f"tab:partB-summary-n{n}",
            header="Function & Method & Mean & Std & Median & Best \\\\",
            rows=rows,
            column_spec="llrrrr",
            longtable=True,
        )

    f16 = summary[summary["function"] == "F16"]
    rows = [
        f"{row.function} & {row.method} & {latex_number(row.mean)} & {latex_number(row.std)} & "
        f"{latex_number(row.median)} & {latex_number(row.best)} \\\\"
        for row in f16.itertuples()
    ]
    _write_table(
        tables_dir / "partB_summary_F16.tex",
        caption="Part B comparison for F16 at $n=2$: Mean, std, median, and best final value over 30 runs.",
        label="tab:partB-summary-F16",
        header="Function & Method & Mean & Std & Median & Best \\\\",
        rows=rows,
        column_spec="llrrrr",
        longtable=False,
    )

    # 2. Overall Win / Tie / Loss Summary
    rows = [
        f"{row.method} & {row.wins} & {row.ties} & {row.losses} & {latex_number(row.median_gap_ratio)} \\\\"
        for row in sum_df.itertuples()
    ]
    _write_table(
        tables_dir / "partB_win_loss.tex",
        caption="Part B overall Win/Tie/Loss summary against Single GA baseline across 28 instances (Wilcoxon rank-sum, Holm-adjusted $\\alpha=0.05$).",
        label="tab:partB-win-loss",
        header="Method & Wins & Ties & Losses & Median Gap Ratio \\\\",
        rows=rows,
        column_spec="lrrrr",
        longtable=False,
    )

    # 3. Center vs Offset
    rows = [
        f"{row.function} & {row.n} & {latex_number(row.median_k2a)} & {latex_number(row.median_k2c)} & "
        f"{latex_number(row.adj_p)} & {row.winner} \\\\"
        for row in center_df.itertuples()
    ]
    _write_table(
        tables_dir / "partB_center_offset.tex",
        caption="Center-optimum functions (F1, F3, F6, F9, F10, F11): Midpoint cut ($k=2$ a) vs 37\\% offset cut ($k=2$ c).",
        label="tab:partB-center-offset",
        header="Function & $n$ & Median $k=2$(a) & Median $k=2$(c) & Adj. $p$ & Significant Advantage \\\\",
        rows=rows,
        column_spec="lrrrrl",
        longtable=True,
    )

    # 4. Equal bits (a) vs Equal resolution (b)
    rows = [
        f"{row.function} & {row.n} & $k={row.k}$ & {latex_number(row.median_a)} & {latex_number(row.median_b)} & "
        f"{latex_number(row.adj_p)} & {row.winner} \\\\"
        for row in res_df.itertuples()
    ]
    _write_table(
        tables_dir / "partB_resolution_ab.tex",
        caption="Equal bits variant (a) vs equal resolution variant (b) across $k=2$ and $k=4$.",
        label="tab:partB-resolution-ab",
        header="Function & $n$ & $k$ & Median (a) & Median (b) & Adj. $p$ & Winner \\\\",
        rows=rows,
        column_spec="llrrrrl",
        longtable=True,
    )

    # 5. Losing cases autopsy
    rows = [
        f"{row.function} & {row.n} & {row.method} & {latex_number(row.baseline_median)} & "
        f"{latex_number(row.method_median)} & {latex_number(row.adj_p)} & {row.relation_to_cut} \\\\"
        for row in lose_df.itertuples()
    ]
    _write_table(
        tables_dir / "partB_losing_cases.tex",
        caption="Autopsy of cases where partitioned GA significantly lost to Single GA (Holm-adjusted $p < 0.05$).",
        label="tab:partB-losing-cases",
        header="Function & $n$ & Method & Baseline Median & Method Median & Adj. $p$ & Primary Cause \\\\",
        rows=rows,
        column_spec="llrrrrr",
        longtable=False if len(rows) < 15 else True,
    )
