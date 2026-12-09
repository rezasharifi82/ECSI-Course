"""HW3 experiment runner: four studies, fixed seeds, flat outputs.

Protocol (HW1 kept): master seed 20261120, SeedSequence.spawn(28*30) child
seeds indexed i*30+r over the HW1 instance order (n outer, then F16), the
SAME child seed feeds both GAs (paired), MAX_EVALS=10_000 exact, RUNS=30.
Studies 2-4 reuse the same child seeds for their instances (paired cells).

Outputs (project root, flat): summary.csv, significance.csv,
eta_ablation.csv, selection_factorial.csv, precision_ablation.csv,
curves.npz, eta_curves.npz, factorial_curves.npz.
Success (HW1 house rule): gap <= 1e-2 when f*=0, else gap <= 1% of |f*|.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from benchmarks import BENCHMARKS, SIX_HUMP_CAMEL_OPTIMA
from ga import run_binary_ga, run_real_ga

MASTER_SEED = 20261120
MAX_EVALS = 10_000
RUNS = 30
CURVE_EVALS = np.arange(100, MAX_EVALS + 1, 100)  # 100 points
CHECKPOINTS = (1000, 3000, 6000, 10000)

VARIABLE_FUNCTIONS = ("F1", "F3", "F5", "F6", "F8", "F9", "F10", "F11", "F12")
INSTANCES = tuple(
    (fid, n) for n in (10, 30, 50) for fid in VARIABLE_FUNCTIONS
) + (("F16", 2),)
INSTANCE_LABEL = {inst: f"{inst[0]}_n{inst[1]}" for inst in INSTANCES}
INSTANCE_INDEX = {inst: i for i, inst in enumerate(INSTANCES)}

_children = np.random.SeedSequence(MASTER_SEED).spawn(len(INSTANCES) * RUNS)
RUN_SEEDS = [int(c.generate_state(1, dtype=np.uint64)[0]) for c in _children]


def seed_for(inst, r):
    return RUN_SEEDS[INSTANCE_INDEX[inst] * RUNS + r]


def success_threshold(f_star):
    return 1e-2 if f_star == 0.0 else 0.01 * abs(f_star)


def holm_adjust(pvalues):
    pvalues = np.asarray(pvalues, dtype=float)
    order = np.argsort(pvalues)
    adjusted = np.empty_like(pvalues)
    running, m = 0.0, pvalues.size
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvalues[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted


def _stats(finals, f_star):
    threshold = success_threshold(f_star)
    succ = int(np.sum(finals <= f_star + threshold))
    return dict(
        best=float(np.min(finals)), median=float(np.median(finals)),
        mean=float(np.mean(finals)), std=float(np.std(finals, ddof=1)),
        median_gap=float(np.median(finals) - f_star),
        success=f"{succ}/{len(finals)}",
    )


def _run_cells(inst, runner, runs=RUNS, max_evals=MAX_EVALS):
    """Run `runs` paired runs; return finals (runs,), curves_grid (runs,100)."""
    fid, n = inst
    bench = BENCHMARKS[fid]
    lo, hi = bench.bounds(n)
    finals = np.empty(runs)
    curves = np.empty((runs, len(CURVE_EVALS)))
    full_at_check = {}
    for r in range(runs):
        rng = np.random.default_rng(seed_for(inst, r))
        curve, best, _ = runner(bench.evaluate, lo, hi, rng, max_evals=max_evals)
        finals[r] = best
        grid = CURVE_EVALS if max_evals == MAX_EVALS else np.arange(100, max_evals + 1, 100)
        curves[r] = curve[grid - 1]
        for cp in CHECKPOINTS:
            if cp <= max_evals:
                full_at_check.setdefault(cp, []).append(curve[cp - 1])
    return finals, curves, full_at_check


def evals_to_target(curves_full_median_threshold, finals_thresholds_hit):
    vals = [v for v in finals_thresholds_hit if v is not None]
    return float(np.median(vals)) if vals else np.nan


def study1(max_evals=MAX_EVALS, runs=RUNS):
    rows, sig_rows, curves_store = [], [], {}
    raw_p, finals_by_inst = [], {}
    for inst in INSTANCES:
        fid, n = inst
        f_star = BENCHMARKS[fid].f_star(n)
        finals_by_algo, curve_by_algo = {}, {}
        for algo, runner in (("binary", run_binary_ga), ("real", run_real_ga)):
            finals, curves, checks = _run_cells(inst, runner, runs, max_evals)
            finals_by_algo[algo] = finals
            curve_by_algo[algo] = curves
            curves_store[f"{INSTANCE_LABEL[inst]}_{algo}"] = curves
            threshold = f_star + success_threshold(f_star)
            hits = []
            for r in range(runs):
                idx = np.nonzero(curves[r] <= threshold)[0]
                hits.append(float(CURVE_EVALS[idx[0]]) if len(idx) else None)
            row = {"instance": INSTANCE_LABEL[inst], "algorithm": algo}
            row.update(_stats(finals, f_star))
            row["evals_to_target"] = evals_to_target(None, hits)
            for cp in CHECKPOINTS:
                row[f"med_f@{cp}"] = float(np.median(checks[cp])) if cp in checks else np.nan
            rows.append(row)
        finals_by_inst[inst] = finals_by_algo
        raw_p.append(float(mannwhitneyu(
            finals_by_algo["real"], finals_by_algo["binary"],
            alternative="two-sided", method="asymptotic").pvalue))
        tol = 1e-12
        diff = finals_by_algo["real"] - finals_by_algo["binary"]
        sig_rows.append(dict(
            instance=INSTANCE_LABEL[inst], f_star=f_star,
            real_wins=int(np.sum(diff < -tol)), ties=int(np.sum(np.abs(diff) <= tol)),
            binary_wins=int(np.sum(diff > tol)), p_mannwhitney=raw_p[-1],
            real_median=float(np.median(finals_by_algo["real"])),
            binary_median=float(np.median(finals_by_algo["binary"])),
        ))
        print(f"study1 {INSTANCE_LABEL[inst]} done", flush=True)
    adj = holm_adjust(raw_p)
    for doc, p_holm in zip(sig_rows, adj):
        doc["p_holm"] = float(p_holm)
        if p_holm < 0.05:
            doc["verdict"] = ("real wins" if doc["real_median"] < doc["binary_median"]
                              else "binary wins")
        else:
            doc["verdict"] = "n.s."
    summary = pd.DataFrame(rows, columns=[
        "instance", "algorithm", "best", "median", "mean", "std", "median_gap",
        "success", "evals_to_target"] + [f"med_f@{c}" for c in CHECKPOINTS])
    significance = pd.DataFrame(sig_rows, columns=[
        "instance", "real_wins", "ties", "binary_wins", "p_mannwhitney",
        "p_holm", "verdict", "real_median", "binary_median", "f_star"])
    return summary, significance, {"_evals_grid": CURVE_EVALS, **curves_store}


def study2_eta(runs=RUNS):
    rows, store = [], {}
    for fid in ("F9", "F10", "F11"):
        inst = (fid, 10)
        f_star = BENCHMARKS[fid].f_star(10)
        for eta in (0, 2, 5, 10):
            runner = lambda obj, lo, hi, rng, max_evals=MAX_EVALS: run_real_ga(
                obj, lo, hi, rng, eta_c=eta, max_evals=max_evals)
            finals, curves, _ = _run_cells(inst, runner, runs)
            store[f"{INSTANCE_LABEL[inst]}_eta{eta}"] = curves
            row = {"instance": INSTANCE_LABEL[inst], "eta_c": eta}
            row.update(_stats(finals, f_star))
            rows.append(row)
            print(f"study2 {INSTANCE_LABEL[inst]} eta={eta} done", flush=True)
    return pd.DataFrame(rows), {"_evals_grid": CURVE_EVALS, **store}


def study3_factorial(runs=RUNS):
    rows, store = [], {}
    cells = [
        ("binary", "tournament", run_binary_ga),
        ("binary", "uniform", lambda o, lo, hi, rng, max_evals=MAX_EVALS:
            run_binary_ga(o, lo, hi, rng, max_evals=max_evals, selection="uniform")),
        ("real", "tournament", run_real_ga),
        ("real", "uniform", lambda o, lo, hi, rng, max_evals=MAX_EVALS:
            run_real_ga(o, lo, hi, rng, max_evals=max_evals, selection="uniform")),
    ]
    for fid in ("F9", "F10", "F11"):
        inst = (fid, 10)
        f_star = BENCHMARKS[fid].f_star(10)
        for rep, sel, runner in cells:
            finals, curves, _ = _run_cells(inst, runner, runs)
            store[f"{INSTANCE_LABEL[inst]}_{rep}_{sel}"] = curves
            row = {"instance": INSTANCE_LABEL[inst], "representation": rep, "selection": sel}
            row.update(_stats(finals, f_star))
            rows.append(row)
            print(f"study3 {INSTANCE_LABEL[inst]} {rep}/{sel} done", flush=True)
    cols = ["instance", "representation", "selection", "best", "median", "mean",
            "std", "median_gap", "success"]
    return pd.DataFrame(rows, columns=cols), {"_evals_grid": CURVE_EVALS, **store}


def _f1_grid_optimum(n, bits):
    lo, hi = -100.0, 100.0
    denom = 2**bits - 1
    k_star = 100.0 / (hi - lo) * denom  # index of x=0 (non-integer)
    ks = {int(np.floor(k_star)), int(np.ceil(k_star))}
    per_var = min((lo + (hi - lo) * k / denom) ** 2 for k in ks)
    return n * per_var


def _f16_window_optimum(bits, half_window=1):
    lo, hi = -5.0, 5.0
    denom = 2**bits - 1
    step = (hi - lo) / denom
    bench = BENCHMARKS["F16"]
    best = np.inf
    for opt in SIX_HUMP_CAMEL_OPTIMA:
        cand = []
        for coord in opt:
            k0 = int(round((coord - lo) / step))
            cand.append([lo + step * k for k in range(max(0, k0 - half_window),
                                                      min(denom, k0 + half_window) + 1)])
        for x1 in cand[0]:
            for x2 in cand[1]:
                best = min(best, float(bench.evaluate(np.array([x1, x2]))))
    return best


def _f16_full_optimum(bits):
    lo, hi = -5.0, 5.0
    denom = 2**bits - 1
    xs = lo + (hi - lo) * np.arange(denom + 1) / denom
    bench = BENCHMARKS["F16"]
    best = np.inf
    for x1 in xs:
        vals = bench.evaluate(np.column_stack([np.full_like(xs, x1), xs]))
        best = min(best, float(np.min(vals)))
    return best


def study4_precision(runs=RUNS):
    # Validate the window method against full enumeration at 8 bits.
    full8 = _f16_full_optimum(8)
    win8 = _f16_window_optimum(8)
    assert abs(full8 - win8) < 1e-12, (full8, win8)
    print(f"study4 F16 window method validated at 8 bits: {win8:.10f}", flush=True)
    rows = []
    for inst, grid_fn in ((("F1", 10), lambda b: _f1_grid_optimum(10, b)),
                          (("F16", 2), lambda b: _f16_window_optimum(b))):
        fid, n = inst
        f_star = BENCHMARKS[fid].f_star(n)
        for bits in (8, 16, 32):
            runner = lambda o, lo, hi, rng, max_evals=MAX_EVALS, b=bits: \
                run_binary_ga(o, lo, hi, rng, bits_per_variable=b, max_evals=max_evals)
            finals, _, _ = _run_cells(inst, runner, runs)
            row = {"instance": INSTANCE_LABEL[inst], "bits": bits,
                   "grid_optimum": float(grid_fn(bits))}
            row.update(_stats(finals, f_star))
            row["median_minus_ceiling"] = row["median"] - row["grid_optimum"]
            rows.append(row)
            print(f"study4 {INSTANCE_LABEL[inst]} bits={bits} done", flush=True)
    cols = ["instance", "bits", "grid_optimum", "best", "median", "mean", "std",
            "median_gap", "success", "median_minus_ceiling"]
    return pd.DataFrame(rows, columns=cols)


def smoke():
    inst = ("F9", 10)
    bench = BENCHMARKS["F9"]
    lo, hi = bench.bounds(10)
    for name, runner in (("binary", run_binary_ga), ("real", run_real_ga)):
        for r in range(2):
            rng = np.random.default_rng(seed_for(inst, r))
            curve, best, _ = runner(bench.evaluate, lo, hi, rng, max_evals=2000)
            assert len(curve) == 2000 and np.isfinite(best)
            print(f"smoke {name} run{r}: best={best:.4f} evals={len(curve)} OK")
    print("smoke OK")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        smoke()
        return
    t0 = time.time()
    summary, significance, curves = study1()
    summary.to_csv("summary.csv", index=False)
    significance.to_csv("significance.csv", index=False)
    np.savez_compressed("curves.npz", **curves)
    print(f"study1 done {time.time()-t0:.1f}s summary rows={len(summary)}", flush=True)

    eta_df, eta_curves = study2_eta()
    eta_df.to_csv("eta_ablation.csv", index=False)
    np.savez_compressed("eta_curves.npz", **eta_curves)

    fact_df, fact_curves = study3_factorial()
    fact_df.to_csv("selection_factorial.csv", index=False)
    np.savez_compressed("factorial_curves.npz", **fact_curves)

    prec_df = study4_precision()
    prec_df.to_csv("precision_ablation.csv", index=False)
    print(f"ALL DONE {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
