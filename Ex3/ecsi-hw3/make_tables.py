"""LaTeX tables from the HW3 CSVs. Run after experiments.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "report"


def num(v):
    v = float(v)
    if np.isnan(v):
        return "--"
    if v == 0.0:
        return "0"
    a = abs(v)
    if a >= 1e4 or a < 1e-3:
        mant, exp = f"{v:.2e}".split("e")
        return rf"${mant}\times10^{{{int(exp)}}}$"
    return f"{v:.3g}"


def table_main():
    s = pd.read_csv(ROOT / "summary.csv")
    sig = pd.read_csv(ROOT / "significance.csv")
    order = sig["instance"].tolist()
    lines = [
        r"\begin{table}[H]",
        r"\centering\scriptsize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\caption{Binary GA (16 bits/variable) vs.\ real-coded SBX GA. Medians over 30 paired runs at 10{,}000 evaluations; success in parentheses. Lower is better; the smaller median is bold. Verdict: Holm-adjusted Mann--Whitney $U$ (28 tests), $\alpha=0.05$.}",
        r"\label{tab:main}",
        r"\begin{tabular}{lrlrlc}",
        r"\toprule",
        r"Instance & \multicolumn{2}{c}{Binary} & \multicolumn{2}{c}{Real (SBX)} & Verdict \\",
        r" & Median & Success & Median & Success & \\",
        r"\midrule",
    ]
    for inst in order:
        b = s[(s.instance == inst) & (s.algorithm == "binary")].iloc[0]
        r = s[(s.instance == inst) & (s.algorithm == "real")].iloc[0]
        v = sig[sig.instance == inst].iloc[0]["verdict"]
        bm, rm = num(b["median"]), num(r["median"])
        if r["median"] < b["median"]:
            rm = rf"\textbf{{{rm}}}"
        elif b["median"] < r["median"]:
            bm = rf"\textbf{{{bm}}}"
        lines.append(
            f"{inst.replace('_n', ' n=')} & {bm} & {b['success']} & {rm} & {r['success']} & {v} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT / "table_main.tex").write_text("\n".join(lines) + "\n")
    print("wrote report/table_main.tex")


def table_precision():
    df = pd.read_csv(ROOT / "precision_ablation.csv")
    lines = [
        r"\begin{table}[htbp]",
        r"\centering\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\caption{Binary precision: exact grid optimum (ceiling) vs.\ median reached over 30 runs. The ceiling is the best value any string of that length can represent.}",
        r"\label{tab:precision}",
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Instance & Bits & Grid optimum & Median & Best & Median $-$ ceiling \\",
        r"\midrule",
    ]
    def num6(v):
        v = float(v)
        if v == 0.0:
            return "0"
        a = abs(v)
        if a >= 1e4 or a < 1e-3:
            mant, exp = f"{v:.3e}".split("e")
            return rf"${mant}\times10^{{{int(exp)}}}$"
        return f"{v:.5g}"

    for _, r in df.iterrows():
        lines.append(
            f"{r['instance'].replace('_n',' n=')} & {int(r['bits'])} & {num6(r['grid_optimum'])} & "
            f"{num6(r['median'])} & {num6(r['best'])} & {num6(r['median_minus_ceiling'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT / "table_precision.tex").write_text("\n".join(lines) + "\n")
    print("wrote report/table_precision.tex")


def table_eta():
    df = pd.read_csv(ROOT / "eta_ablation.csv")
    piv = df.pivot(index="instance", columns="eta_c", values="median").reindex(
        ["F9_n10", "F10_n10", "F11_n10"])
    lines = [
        r"\begin{table}[htbp]",
        r"\centering\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\caption{SBX distribution index ablation (real GA, $n=10$, 30 runs). Median final value; smaller is better, smallest per row bold.}",
        r"\label{tab:eta}",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Instance & $\eta_c=0$ & $\eta_c=2$ & $\eta_c=5$ & $\eta_c=10$ \\",
        r"\midrule",
    ]
    for inst, row in piv.iterrows():
        vals = [num(row[e]) for e in (0, 2, 5, 10)]
        j = int(np.argmin([row[e] for e in (0, 2, 5, 10)]))
        vals[j] = rf"\textbf{{{vals[j]}}}"
        lines.append(f"{inst.replace('_n',' n=')} & " + " & ".join(vals) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT / "table_eta.tex").write_text("\n".join(lines) + "\n")
    print("wrote report/table_eta.tex")


def table_factorial():
    df = pd.read_csv(ROOT / "selection_factorial.csv")
    lines = [
        r"\begin{table}[htbp]",
        r"\centering\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\caption{Representation $\times$ selection factorial ($n=10$, 30 runs). Median final value; smaller is better.}",
        r"\label{tab:factorial}",
        r"\begin{tabular}{llrr}",
        r"\toprule",
        r"Instance & Representation & Tournament & Uniform \\",
        r"\midrule",
    ]
    for inst in ("F9_n10", "F10_n10", "F11_n10"):
        for rep in ("binary", "real"):
            t = df[(df.instance == inst) & (df.representation == rep) & (df.selection == "tournament")].iloc[0]["median"]
            u = df[(df.instance == inst) & (df.representation == rep) & (df.selection == "uniform")].iloc[0]["median"]
            lines.append(
                f"{inst.replace('_n',' n=')} & {rep} & {num(t)} & {num(u)} \\\\")
        lines.append(r"\midrule")
    lines.pop()
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT / "table_factorial.tex").write_text("\n".join(lines) + "\n")
    print("wrote report/table_factorial.tex")


if __name__ == "__main__":
    table_main()
    table_precision()
    table_eta()
    table_factorial()
