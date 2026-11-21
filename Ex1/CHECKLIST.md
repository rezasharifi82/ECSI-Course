# ECSI HW1 checklist

Last updated: 2026-11-20. Owner: current agent session. Read `ROADMAP.md` for
the step order and `actions.log` for the action history.

Status keys: `[x]` done, `[ ]` not started, `[~]` in progress, `[!]` blocked.

## Environment

- [!] `.venv` contains the required packages. Currently empty.
- [!] `scipy`, `pandas`, `pyarrow`, `matplotlib`, `joblib`, `IPython`,
  `pytest`, `nbformat`, `nbconvert`, `tqdm` import. Currently missing.
- [!] Jupyter kernel `ecsi-hw1` exists. Currently no `jupyter` executable.
- [x] `setup_env.sh` prepared for the user to run. The agent did not run it.
- [ ] User runs `./setup_env.sh` or `./setup_env.sh /path/to/wheels`.
- [x] `latexmk`, `pdflatex`, `xelatex` exist.
- [x] Hello-world English LaTeX document compiles with `latexmk -pdf`.
- [ ] `requirements.lock.txt` generated after the environment is repaired.

## Step 1: summary, environment, layout, ambiguities, compute plan

- [x] Read `docs/ECSI-HW1.pdf` in full.
- [x] Read `docs/whitley1994.pdf` in full.
- [x] English assignment summary written to `docs/ASSIGNMENT_SUMMARY.md`.
- [x] Repository layout confirmed.
- [x] `README.md` with intended reproduction commands.
- [x] `WORKLOG.md` with decisions, failures, and open issues.
- [x] Compute plan: Part A 5,880 runs / 58,800,000 evaluations; Part B
  6,720 runs / 67,200,000 evaluations if the single GA is counted again, or
  5,880 new runs / 58,800,000 evaluations with the baseline reused.
- [x] Ambiguities listed with proposed defaults (Q1-Q20 in `WORKLOG.md`).
- [ ] Gate: user approves the defaults and repairs the environment.

## Step 2: benchmarks

- [x] `src/benchmarks.py` with ten vectorized functions, records, properties.
- [x] `tests/test_benchmarks.py` covering optima, shapes, hand calculations,
  loop-reference equality, F12 penalty, F11 index, F3 cumulative sum.
- [x] `notebooks/01_benchmark_slices.ipynb` prepared for the slice figures.
- [x] Gate: `pytest` passes. 61 passed in 0.22 s.
- [x] 2-D slices of F1, F9, F10, F16 and 1-D F8 shown in IPython.
  Figures in `figures/benchmark_slice_*.pdf` and `.png`.
- Note: the temporary system-Python check was superseded by the real pytest run.

## Step 3: genetic algorithm

- [x] `src/ga.py`: `decode`, `encode`, tournament selection, 1-point crossover,
  bit-flip mutation, generational replacement with one elite, exact budget.
- [x] `tests/test_ga.py` covering endpoints, pc=0/pm=0, crossover bit
  multiset, cut distribution, mutation rate, exact budgets, seed determinism,
  monotone best-so-far, final best equals objective at best x, and GA beats
  random search on Sphere n=10 in at least 18 of 20 seeds.
- [x] Gate: `pytest` passes. 85 tests pass (Steps 2-3).
- [x] Rastrigin n=10 convergence curve shown in IPython.
  `figures/ga_rastrigin_convergence.pdf`.

## Step 4: baseline exploration and timing

- [x] Baseline on ten functions, n=10, 3 runs each.
- [x] Wall time per run; final values vs f*; log-scale curves.
  `results/step4_*`, `figures/step4_baseline_gaps.pdf`.
- [x] Investigate anomalies before moving on. F1/F3 budget trade-off, F6
  plateau, F5/F8 local minima, F16 resolution; all explained in WORKLOG.
- [x] Time one n=50 run for P in {50,100,200}; estimate Part A and Part B.
  Part A 7.45 min, Part B 8.16 min, combined 15.60 min serial.
- [x] Add joblib parallelism only if the serial estimate exceeds about 30 min.
  Not added: estimate is below 30 min. Replay is bit-identical.
- [ ] Gate: no unexplained anomalies; timing estimate shown.

## Step 5: Part A experiments

- [x] `src/experiments.py` with 28 instances, 7 configurations, 30 runs,
  shared per-run seeds, exact 10,000-evaluation budget.
- [x] `results/partA_runs.parquet` and `results/partA_curves.npz`.
- [x] Assertions: exact budget, planned row count, no NaN, final >= f*.
- [x] Resumable per instance; re-run skipped all 28 shards in 5.5 s.
- [x] Gate: files exist and assertions pass. 5880 rows, 5880 curves,
  98 tests pass. No interpretation yet.

## Step 6: statistics and plots
- [x] `src/stats.py` and `src/plots.py`.
- [x] Per-instance/config mean, std, median, best; compact baseline table.
  `report/tables/partA_summary_*.tex`, `partA_baseline.tex`.
- [x] Baseline convergence figures with IQR; OFAT overlays for P, pc, pm.
  29 baseline + 3 grid + 28 OFAT figures in `figures/`.
- [x] Sensitivity: medians, Wilcoxon vs baseline, Holm within instance/factor,
  p<0.05 marks, wins, effect sizes, n trend, OFAT interaction caveat.
  `report/tables/partA_sensitivity_*.tex`, `partA_sensitivity_summary.tex`,
  `partA_effects_by_n.tex`, `figures/partA_effect_by_dimension.pdf`.
- [x] Difficulty table with documented threshold.
  `report/tables/partA_difficulty.tex`, `results/partA_difficulty.csv`.
- [x] Gate: all tables and figures regenerate from one command.
  `.venv/bin/python -m src.part_a_outputs`; 113 tests pass.

## Step 7: partitioned search

- [x] `src/partition.py` with k=2, k=4, 2x2, variants a/b/c/d, exact total
  budget and total individuals.
- [x] `tests/test_partition.py` covering coverage, containment, exact budget,
  k=1 equals single GA, variant (b) resolution (subject to Q2), monotone
  combined curve, final minimum.
- [x] Gate: `pytest` passes; boundary handling documented.

## Step 8: Part B comparison

- [x] Run single GA (reused) and seven variants on 28 instances, 30 runs each.
- [x] `results/partB_runs.parquet`, `results/partB_curves.npz`.
- [x] Per-instance tables; win/tie/loss with Holm correction; summary counts.
- [x] Convergence plots; center vs offset; off-center/boundary; n trend;
  (a) vs (b); losing cases with region and optimum location.
- [x] Gate: results saved; tables and figures regenerate. Data interpretation documented.

## Step 9: report and audit

- [x] `report/main.tex` with sections 1-7 and appendix.
- [x] Generated tables and figures only; `refs.bib` with Whitley 1994.
- [x] Compile with `latexmk`, no unexplained warnings.
- [x] Audit: clean re-run, pytest, number check against results, banned-phrase
  grep, assignment checklist, deviations and open issues.
- [x] Gate: PDF builds from scratch; pass/fail audit reported.

## Assignment deliverables

Part A:

- [x] A1: binary GA with 1-point crossover and bit-flip mutation; justified
  selection, replacement, minimization mapping, and bit-to-real mapping.
- [x] A2: ten functions, exact formulas/domains, n in {10,30,50}, F16 at 2.
- [x] A3: at least 10 independent runs per configuration (30 completed), 10,000 evaluations
  including initialization, best-so-far recorded.
- [x] A4: sensitivity of P, pc, pm, including 1/L and low/typical/high; OFAT.
- [x] A5: mean, std, median, best, convergence plots; discussion of dimension,
  modality, separability, encoding precision, parameter settings.

Part B:

- [x] B1: partition method, region formation, boundary handling, final answer.
- [x] B2: at least five functions compared with a single GA at equal total
  budget (all ten functions / 28 instances completed).
- [x] B3: advantages and failure modes, including excluded optimum, artificial
  boundaries, dimension scaling.

Paper questions:

- [x] Q1: map Whitley's canonical GA components to the implementation.
- [x] Q2: use paper ideas to explain sensitivity; state what the paper does not
  explain.

Cross-cutting:

- [x] Report in English (and Persian), every number from a results file.
- [x] `README.md` reproduction commands verified from a clean state.
- [x] `WORKLOG.md` honest and current.
- [x] No banned phrases; no hand-typed numbers.
- [x] No unrun experiment reported as run.
