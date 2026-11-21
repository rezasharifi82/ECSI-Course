"""Statistics and LaTeX tables for Part A.

Everything here reads `results/partA_runs.parquet` and
`results/partA_curves.npz`. No GA is rerun. The test is a two-sided
Mann-Whitney U test (the Wilcoxon rank-sum test) with the asymptotic normal
approximation, which is valid with ties. Holm correction is applied within the
two levels of one factor for one instance.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

RUNS = 30
MAX_EVALS = 10_000
BASELINE_NAME = "baseline"
SUCCESS_ABSOLUTE = 1e-2
SUCCESS_RELATIVE = 1e-2
SIGNIFICANCE = 0.05

FUNCTION_ORDER = ("F1", "F3", "F5", "F6", "F8", "F9", "F10", "F11", "F12")
INSTANCE_ORDER = tuple(
    (function, n) for n in (10, 30, 50) for function in FUNCTION_ORDER
) + (("F16", 2),)
INSTANCE_INDEX = {instance: index for index, instance in enumerate(INSTANCE_ORDER)}
CONFIG_ORDER = ("baseline", "P=50", "P=200", "pc=0.6", "pc=0.95", "pm=0.1/L", "pm=5/L")
CONFIG_INDEX = {config: index for index, config in enumerate(CONFIG_ORDER)}

FACTORS = {
    "P": ("P=50", "P=200"),
    "pc": ("pc=0.6", "pc=0.95"),
    "pm": ("pm=0.1/L", "pm=5/L"),
}
FACTOR_LABELS = {
    "P": "Population size",
    "pc": "Crossover probability",
    "pm": "Mutation rate",
}
FACTOR_ORDER = {factor: index for index, factor in enumerate(FACTORS)}


def success_threshold(f_star: float) -> float:
    """Absolute gap that counts as success: 1e-2 at f*=0, else 1% of |f*|."""
    if f_star == 0.0:
        return SUCCESS_ABSOLUTE
    return SUCCESS_RELATIVE * abs(f_star)


def comparison_direction(level_gap: float, baseline_gap: float) -> str:
    tolerance = 1e-12 * max(1.0, abs(level_gap), abs(baseline_gap))
    if level_gap < baseline_gap - tolerance:
        return "win"
    if level_gap > baseline_gap + tolerance:
        return "loss"
    return "tie"


def gap_ratio(level_gap: float, baseline_gap: float) -> float:
    """Gap ratio (level / baseline). Below 1 is better; infinite if baseline is exact."""
    tolerance = 1e-12 * max(1.0, abs(level_gap), abs(baseline_gap))
    if baseline_gap <= tolerance:
        return 1.0 if level_gap <= tolerance else np.inf
    return level_gap / baseline_gap


def holm_adjust(pvalues) -> np.ndarray:
    """Holm step-down adjustment, returned in the input order and capped at 1."""
    pvalues = np.asarray(pvalues, dtype=float)
    if pvalues.size == 0:
        return pvalues
    if np.any(~np.isfinite(pvalues)):
        raise ValueError("Holm correction needs finite p-values")
    order = np.argsort(pvalues)
    adjusted = np.empty_like(pvalues)
    running = 0.0
    m = pvalues.size
    for rank, index in enumerate(order):
        running = max(running, (m - rank) * pvalues[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def curve_key_from_row(row) -> str:
    return f"{row.function}_n{int(row.n)}_{row.config_slug}_r{int(row.run):02d}"


def load_part_a(results_dir: Path = Path("results")) -> tuple[pd.DataFrame, dict, dict]:
    results_dir = Path(results_dir)
    runs = pd.read_parquet(results_dir / "partA_runs.parquet")
    with np.load(results_dir / "partA_curves.npz") as data:
        curves = {name: data[name] for name in data.files if not name.startswith("sample_evals_")}
        grids = {name: data[name] for name in data.files if name.startswith("sample_evals_")}

    if len(curves) != len(runs):
        raise ValueError(f"{len(curves)} curves for {len(runs)} runs")
    missing = [key for key in (curve_key_from_row(row) for row in runs.itertuples()) if key not in curves]
    if missing:
        raise ValueError(f"missing curves, first: {missing[:3]}")
    for population in runs["P"].unique():
        if f"sample_evals_P{int(population)}" not in grids:
            raise ValueError(f"missing sampling grid for P={int(population)}")

    runs = runs.copy()
    runs["instance_index"] = [
        INSTANCE_INDEX[(function, int(n))] for function, n in zip(runs["function"], runs["n"])
    ]
    return runs, curves, grids


def curve_matrix(
    runs: pd.DataFrame,
    curves: dict,
    grids: dict,
    function: str,
    n: int,
    config: str,
) -> tuple[np.ndarray, np.ndarray]:
    subset = runs[
        (runs["function"] == function) & (runs["n"] == n) & (runs["config"] == config)
    ].sort_values("run")
    if len(subset) != RUNS:
        raise ValueError(f"{function} n={n} {config}: {len(subset)} runs, expected {RUNS}")
    populations = subset["P"].unique()
    if len(populations) != 1:
        raise ValueError(f"{function} n={n} {config}: mixed population sizes")
    grid = grids[f"sample_evals_P{int(populations[0])}"]
    matrix = np.vstack([curves[curve_key_from_row(row)] for row in subset.itertuples()])
    if matrix.shape != (RUNS, len(grid)):
        raise ValueError(f"{function} n={n} {config}: curve matrix shape {matrix.shape}")
    return grid, matrix


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    grouped = runs.groupby(["function", "n", "config"], as_index=False).agg(
        f_star=("f_star", "first"),
        mean=("final_best", "mean"),
        std=("final_best", "std"),
        median=("final_best", "median"),
        best=("final_best", "min"),
    )
    grouped["threshold"] = [success_threshold(value) for value in grouped["f_star"]]

    with_threshold = runs.copy()
    with_threshold["threshold"] = [success_threshold(value) for value in with_threshold["f_star"]]
    with_threshold["success"] = (
        with_threshold["final_best"] <= with_threshold["f_star"] + with_threshold["threshold"]
    )
    successes = (
        with_threshold.groupby(["function", "n", "config"], as_index=False)["success"]
        .sum()
        .rename(columns={"success": "successes"})
    )
    grouped = grouped.merge(successes, on=["function", "n", "config"], how="left")
    grouped["success_rate"] = grouped["successes"] / RUNS
    grouped["mean_gap"] = grouped["mean"] - grouped["f_star"]
    grouped["median_gap"] = grouped["median"] - grouped["f_star"]
    grouped["best_gap"] = grouped["best"] - grouped["f_star"]
    grouped["instance_index"] = [
        INSTANCE_INDEX[(function, int(n))] for function, n in zip(grouped["function"], grouped["n"])
    ]
    grouped["config_index"] = grouped["config"].map(CONFIG_INDEX)
    return grouped.sort_values(["instance_index", "config_index"]).reset_index(drop=True)


def baseline_table(summary: pd.DataFrame) -> pd.DataFrame:
    return (
        summary[summary["config"] == BASELINE_NAME]
        .sort_values("instance_index")
        .reset_index(drop=True)
    )


def difficulty_table(summary: pd.DataFrame) -> pd.DataFrame:
    baseline = baseline_table(summary)
    columns = [
        "function",
        "n",
        "f_star",
        "threshold",
        "mean",
        "median",
        "best",
        "mean_gap",
        "median_gap",
        "best_gap",
        "successes",
        "success_rate",
    ]
    return baseline[columns].reset_index(drop=True)


def sensitivity_table(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (function, n), instance_runs in runs.groupby(["function", "n"], sort=False):
        n = int(n)
        f_star = float(instance_runs["f_star"].iloc[0])
        baseline_values = instance_runs.loc[
            instance_runs["config"] == BASELINE_NAME, "final_best"
        ].to_numpy()
        if len(baseline_values) != RUNS:
            raise ValueError(f"{function} n={n}: {len(baseline_values)} baseline runs")
        baseline_median = float(np.median(baseline_values))
        baseline_gap = baseline_median - f_star

        for factor, levels in FACTORS.items():
            level_values = {}
            raw_pvalues = []
            for level in levels:
                values = instance_runs.loc[instance_runs["config"] == level, "final_best"].to_numpy()
                if len(values) != RUNS:
                    raise ValueError(f"{function} n={n} {level}: {len(values)} runs")
                level_values[level] = values
                raw_pvalues.append(
                    float(
                        mannwhitneyu(
                            values,
                            baseline_values,
                            alternative="two-sided",
                            method="asymptotic",
                        ).pvalue
                    )
                )
            adjusted_pvalues = holm_adjust(raw_pvalues)
            for level, raw_p, adjusted_p in zip(levels, raw_pvalues, adjusted_pvalues):
                median = float(np.median(level_values[level]))
                level_gap = median - f_star
                rows.append(
                    {
                        "function": function,
                        "n": n,
                        "f_star": f_star,
                        "factor": factor,
                        "factor_label": FACTOR_LABELS[factor],
                        "level": level,
                        "baseline_median": baseline_median,
                        "baseline_gap": baseline_gap,
                        "median": median,
                        "median_gap": level_gap,
                        "effect_ratio": gap_ratio(level_gap, baseline_gap),
                        "direction": comparison_direction(level_gap, baseline_gap),
                        "p_raw": raw_p,
                        "p_holm": float(adjusted_p),
                        "significant": bool(adjusted_p < SIGNIFICANCE),
                        "instance_index": INSTANCE_INDEX[(function, n)],
                        "factor_order": FACTOR_ORDER[factor],
                        "level_order": levels.index(level),
                    }
                )
    return pd.DataFrame(rows).sort_values(
        ["instance_index", "factor_order", "level_order"]
    ).reset_index(drop=True)


def sensitivity_summary(sensitivity: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for factor in FACTORS:
        for level in FACTORS[factor]:
            subset = sensitivity[
                (sensitivity["factor"] == factor) & (sensitivity["level"] == level)
            ]
            ratios = subset["effect_ratio"].to_numpy()
            finite = ratios[np.isfinite(ratios)]
            rows.append(
                {
                    "factor": factor,
                    "factor_label": FACTOR_LABELS[factor],
                    "level": level,
                    "n_instances": len(subset),
                    "wins": int((subset["direction"] == "win").sum()),
                    "ties": int((subset["direction"] == "tie").sum()),
                    "losses": int((subset["direction"] == "loss").sum()),
                    "significant_wins": int(
                        ((subset["direction"] == "win") & subset["significant"]).sum()
                    ),
                    "significant_losses": int(
                        ((subset["direction"] == "loss") & subset["significant"]).sum()
                    ),
                    "median_effect_ratio": float(np.median(finite)) if finite.size else np.inf,
                    "infinite_ratios": int(np.isinf(ratios).sum()),
                    "factor_order": FACTOR_ORDER[factor],
                    "level_order": FACTORS[factor].index(level),
                }
            )
    return pd.DataFrame(rows).sort_values(["factor_order", "level_order"]).reset_index(drop=True)


def effects_by_dimension(sensitivity: pd.DataFrame) -> pd.DataFrame:
    rows = []
    variable = sensitivity[sensitivity["n"].isin((10, 30, 50))]
    for factor in FACTORS:
        for level in FACTORS[factor]:
            for n in (10, 30, 50):
                subset = variable[
                    (variable["factor"] == factor)
                    & (variable["level"] == level)
                    & (variable["n"] == n)
                ]
                ratios = subset["effect_ratio"].to_numpy()
                finite = ratios[np.isfinite(ratios)]
                rows.append(
                    {
                        "factor": factor,
                        "factor_label": FACTOR_LABELS[factor],
                        "level": level,
                        "n": n,
                        "n_functions": len(subset),
                        "wins": int((subset["direction"] == "win").sum()),
                        "ties": int((subset["direction"] == "tie").sum()),
                        "losses": int((subset["direction"] == "loss").sum()),
                        "significant_wins": int(
                            ((subset["direction"] == "win") & subset["significant"]).sum()
                        ),
                        "significant_losses": int(
                            ((subset["direction"] == "loss") & subset["significant"]).sum()
                        ),
                        "median_effect_ratio": float(np.median(finite)) if finite.size else np.inf,
                        "infinite_ratios": int(np.isinf(ratios).sum()),
                        "factor_order": FACTOR_ORDER[factor],
                        "level_order": FACTORS[factor].index(level),
                    }
                )
    return pd.DataFrame(rows).sort_values(
        ["factor_order", "level_order", "n"]
    ).reset_index(drop=True)


def latex_number(value, digits: int = 4) -> str:
    if value is None:
        return "--"
    value = float(value)
    if np.isnan(value):
        return "--"
    if np.isinf(value):
        return r"$\infty$" if value > 0 else r"$-\infty$"
    if value == 0.0:
        return "0"
    magnitude = abs(value)
    if magnitude >= 1e4 or magnitude < 1e-3:
        mantissa, exponent = f"{value:.{digits - 1}e}".split("e")
        return rf"${mantissa}\times 10^{{{int(exponent)}}}$"
    return f"{value:.6g}"


def format_p(p_value: float, significant: bool) -> str:
    if np.isnan(p_value):
        body = "--"
    elif p_value < 1e-4:
        body = r"<10^{-4}"
    else:
        body = f"{p_value:.3f}"
    if significant:
        return f"${{{body}}}^{{*}}$"
    return f"${body}$"


def _write_table(
    path: Path,
    caption: str,
    label: str,
    header: str,
    rows: list[str],
    column_spec: str,
    longtable: bool,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = header.rstrip()
    if header.endswith(r"\\"):
        header = header[:-2].rstrip()
    if longtable:
        lines = [
            r"{\small",
            r"\setlength{\tabcolsep}{4pt}",
            r"\begin{longtable}{" + column_spec + "}",
            rf"\caption{{{caption}}}",
            rf"\label{{{label}}}\\",
            r"\toprule",
            header + r" \\",
            r"\midrule",
            r"\endfirsthead",
            r"\toprule",
            header + r" \\",
            r"\midrule",
            r"\endhead",
            r"\bottomrule",
            r"\endfoot",
            *rows,
            r"\end{longtable}",
            r"}",
        ]
    else:
        lines = [
            r"\begin{table}[htbp]",
            r"\centering",
            r"\small",
            r"\setlength{\tabcolsep}{4pt}",
            rf"\caption{{{caption}}}",
            rf"\label{{{label}}}",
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


def write_tables(
    summary: pd.DataFrame,
    baseline: pd.DataFrame,
    difficulty: pd.DataFrame,
    sensitivity: pd.DataFrame,
    sensitivity_summary_table: pd.DataFrame,
    effects_by_n: pd.DataFrame,
    tables_dir: Path,
) -> None:
    tables_dir = Path(tables_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)

    for n in (10, 30, 50):
        subset = summary[summary["n"] == n]
        rows = [
            f"{row.function} & {row.config} & {latex_number(row.mean)} & {latex_number(row.std)} & "
            f"{latex_number(row.median)} & {latex_number(row.best)} \\\\"
            for row in subset.itertuples()
        ]
        _write_table(
            tables_dir / f"partA_summary_n{n}.tex",
            caption=(
                f"Part A final values at $n={n}$: mean, sample standard deviation, median, "
                "and best (minimum) over 30 runs per configuration. Lower is better."
            ),
            label=f"tab:partA-summary-n{n}",
            header="Function & Config & Mean & Std & Median & Best \\\\",
            rows=rows,
            column_spec="llrrrr",
            longtable=True,
        )

    f16 = summary[summary["function"] == "F16"]
    rows = [
        f"{row.function} & {row.config} & {latex_number(row.mean)} & {latex_number(row.std)} & "
        f"{latex_number(row.median)} & {latex_number(row.best)} \\\\"
        for row in f16.itertuples()
    ]
    _write_table(
        tables_dir / "partA_summary_F16.tex",
        caption=(
            "Part A final values for F16 at $n=2$: mean, sample standard deviation, median, "
            "and best over 30 runs per configuration. Lower is better."
        ),
        label="tab:partA-summary-F16",
        header="Function & Config & Mean & Std & Median & Best \\\\",
        rows=rows,
        column_spec="llrrrr",
        longtable=False,
    )

    rows = [
        f"{row.function} & {int(row.n)} & {latex_number(row.f_star)} & {latex_number(row.mean)} & "
        f"{latex_number(row.std)} & {latex_number(row.median)} & {latex_number(row.best)} & "
        f"{latex_number(row.median_gap)} & {int(row.successes)}/{RUNS} \\\\"
        for row in baseline.itertuples()
    ]
    _write_table(
        tables_dir / "partA_baseline.tex",
        caption=(
            "Baseline configuration (P=100, pc=0.8, pm=1/L) on all 28 instances. "
            "Best is the minimum of 30 final values. Success counts runs within the "
            "threshold defined in the difficulty table."
        ),
        label="tab:partA-baseline",
        header=(
            "Function & $n$ & $f^*$ & Mean & Std & Median & Best & Median gap & Success \\\\"
        ),
        rows=rows,
        column_spec="lrrrrrrrr",
        longtable=True,
    )

    rows = [
        f"{row.function} & {int(row.n)} & {latex_number(row.f_star)} & {latex_number(row.threshold)} & "
        f"{latex_number(row.median_gap)} & {latex_number(row.best_gap)} & {latex_number(row.mean_gap)} & "
        f"{int(row.successes)}/{RUNS} & {row.success_rate:.2f} \\\\"
        for row in difficulty.itertuples()
    ]
    _write_table(
        tables_dir / "partA_difficulty.tex",
        caption=(
            "Baseline difficulty by instance. The success threshold is $10^{-2}$ when "
            "$f^*=0$ and $10^{-2}|f^*|$ otherwise. Gaps are final value minus $f^*$; "
            "success is evaluated only at the end of the budget."
        ),
        label="tab:partA-difficulty",
        header=(
            "Function & $n$ & $f^*$ & Threshold & Median gap & Best gap & Mean gap & "
            "Success & Rate \\\\"
        ),
        rows=rows,
        column_spec="lrrrrrrrr",
        longtable=True,
    )

    for factor in FACTORS:
        subset = sensitivity[sensitivity["factor"] == factor]
        rows = [
            f"{row.function} & {int(row.n)} & {row.level} & {latex_number(row.baseline_median)} & "
            f"{latex_number(row.median)} & {latex_number(row.effect_ratio)} & "
            f"{format_p(row.p_holm, row.significant)} \\\\"
            for row in subset.itertuples()
        ]
        _write_table(
            tables_dir / f"partA_sensitivity_{factor}.tex",
            caption=(
                f"{FACTOR_LABELS[factor]} sensitivity. The test is a two-sided "
                "Mann-Whitney U (Wilcoxon rank-sum) test with the asymptotic normal "
                "approximation. Holm correction is applied to the two levels of this "
                "factor for each instance; $^{*}$ marks adjusted $p<0.05$. The effect "
                "ratio is the level median gap divided by the baseline median gap; "
                "below 1 means a smaller gap."
            ),
            label=f"tab:partA-sensitivity-{factor}",
            header=(
                "Function & $n$ & Level & Baseline median & Level median & Gap ratio & "
                "$p_{\\mathrm{Holm}}$ \\\\"
            ),
            rows=rows,
            column_spec="llrrrrr",
            longtable=True,
        )

    rows = [
        f"{row.factor_label} & {row.level} & {row.wins} & {row.ties} & {row.losses} & "
        f"{row.significant_wins} & {row.significant_losses} & "
        f"{latex_number(row.median_effect_ratio)} & {row.infinite_ratios} \\\\"
        for row in sensitivity_summary_table.itertuples()
    ]
    _write_table(
        tables_dir / "partA_sensitivity_summary.tex",
        caption=(
            "Sensitivity summary across all 28 instances. A win means a lower median "
            "final value than the baseline. Significant counts use Holm-adjusted "
            "$p<0.05$. The median gap ratio uses finite ratios only; the last column "
            "counts infinite ratios, which occur when the baseline median equals $f^*$ "
            "and the level does not."
        ),
        label="tab:partA-sensitivity-summary",
        header=(
            "Factor & Level & Wins & Ties & Losses & Sig. wins & Sig. losses & "
            "Median ratio & Inf. \\\\"
        ),
        rows=rows,
        column_spec="llrrrrrrr",
        longtable=False,
    )

    rows = [
        f"{row.factor_label} & {row.level} & {int(row.n)} & {row.wins} & {row.ties} & "
        f"{row.losses} & {row.significant_wins} & {row.significant_losses} & "
        f"{latex_number(row.median_effect_ratio)} \\\\"
        for row in effects_by_n.itertuples()
    ]
    _write_table(
        tables_dir / "partA_effects_by_n.tex",
        caption=(
            "Effect of each level by dimension, excluding F16 ($n=2$), over the nine "
            "variable functions. Counts compare medians with the baseline; significance "
            "uses Holm-adjusted $p<0.05$. The ratio is the level median gap divided by "
            "the baseline median gap."
        ),
        label="tab:partA-effects-by-n",
        header=(
            "Factor & Level & $n$ & Wins & Ties & Losses & Sig. wins & Sig. losses & "
            "Median ratio \\\\"
        ),
        rows=rows,
        column_spec="llrrrrrrr",
        longtable=True,
    )
