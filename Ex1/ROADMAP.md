# ECSI HW1 roadmap

Last updated: 2026-11-20. This is the shared plan for any agent continuing the
work. The detailed checklist is `CHECKLIST.md`; the action history is
`actions.log`; the narrative record is `ecsi-hw1/WORKLOG.md`.

## Source of truth

- Assignment: `ecsi-hw1/docs/ECSI-HW1.pdf` (Persian, 2 pages).
- Paper: `ecsi-hw1/docs/whitley1994.pdf` (21 pages).
- English summary: `ecsi-hw1/docs/ASSIGNMENT_SUMMARY.md`.
- Master prompt: the text supplied with the task. It is stricter than the PDF
  where they differ (30 runs instead of at least 10, all ten functions in
  Part B instead of at least five).
- Steps and gates: `Ex1/steps.txt`.

## Current position

Step 1 is approved: Q2 Option A and the remaining defaults were accepted on
2026-11-20. The environment was repaired on 2026-11-21; all required packages
and the `ecsi-hw1` kernel are installed. Steps 2-6 are complete: 113 tests
pass, Part A statistics and plots are generated from the saved results (11 tables,
61 figures), and the data-first observations are in WORKLOG. Step 7 (partitioned
parallel search) data is saved (5880 Part B rows); Step 9 (report) is next.

## Phase plan

### Phase 0: environment repair (blocking)

Goal: a working `.venv` with numpy, scipy, pandas, pyarrow, matplotlib, joblib,
jinja2, IPython, ipykernel, jupyter, nbconvert, nbformat, pytest, tqdm, plus the
`ecsi-hw1` kernel.

Exit: the import check in `README.md` prints `ok`; `python -m pytest -q`
collects tests; `jupyter kernelspec list` shows `ecsi-hw1`.

Owner note: this is not an algorithm task. It is a prerequisite. Record the
installed versions in `requirements.lock.txt`. The user runs
`ecsi-hw1/setup_env.sh`; the agent must not install packages.

### Phase 1: foundations (Steps 2-3)

Step 2: `src/benchmarks.py` and `tests/test_benchmarks.py`. Gate: pytest passes
and the 2-D/1-D slices look correct.

Step 3: `src/ga.py` and `tests/test_ga.py`. Gate: pytest passes and a Rastrigin
n=10 curve is shown.

Dependencies: Phase 0. Benchmarks before GA. The GA tests use Sphere and
Rastrigin from the benchmark module.

### Phase 2: exploration and timing (Step 4)

Baseline on all ten functions at n=10, three runs each. Investigate anomalies.
Time n=50 runs for P in {50,100,200}. Estimate Part A and Part B. Add joblib
only if needed.

Gate: no unexplained anomalies; timing estimate shown.

### Phase 3: Part A (Steps 5-6)

Step 5: `src/experiments.py`; run 28 instances x 7 configurations x 30 runs;
save parquet and curves; assert exact budget, row count, no NaN, final >= f*;
resumable per instance.

Step 6: `src/stats.py` and `src/plots.py`; tables, convergence figures,
sensitivity with Wilcoxon/Holm, difficulty table; regenerate from one command.

Gate 5: files exist and assertions pass. No interpretation.
Gate 6: all tables and figures regenerate.

### Phase 4: Part B (Steps 7-8)

Step 7: `src/partition.py` and `tests/test_partition.py`; k=2, k=4, 2x2,
variants a/b/c/d; exact total budget and individuals; k=1 equals single GA.

Step 8: run the single GA (reused) plus seven variants on 28 instances, 30 runs
each; save results; tables, win/tie/loss with Holm, convergence plots, five
analyses.

Gate 7: pytest passes; boundary handling documented.
Gate 8: results saved; tables and figures regenerate. No interpretation.

### Phase 5: report and audit (Step 9)

Write `report/main.tex` in English, sections 1-7 plus appendix. Use only
generated tables and figures. Cite Whitley 1994. Compile with `latexmk`. Then
audit: clean re-run, pytest, number check, banned-phrase grep, assignment
checklist, deviations and open issues.

Gate: PDF builds from scratch; pass/fail audit reported.

## Dependency graph

```
Phase 0 environment
   |
   v
Step 2 benchmarks ---> Step 3 GA ---> Step 4 baseline/timing
                                      |
                                      v
                               Step 5 Part A ---> Step 6 stats/plots
                                      |
                                      v
                               Step 7 partition ---> Step 8 Part B
                                                            |
                                                            v
                                                    Step 9 report/audit
```

Step 6 and Step 7 can overlap only after Step 5 results exist; Step 7 needs the
GA but not the Part A tables. Step 8 needs both Step 5 (baseline rows) and
Step 7.

## Hard constraints to carry forward

- Offline. No downloads, no pip install, no new frameworks.
- One master seed; per-run seeds from `SeedSequence.spawn`; seeds stored.
- Exactly 10,000 objective evaluations per run, initialization included.
- Baseline P=100, pc=0.8, pm=1/L; 30 runs per configuration.
- Configurations of the same instance and run share a seed.
- Every report number comes from a results file; unrun experiments are reported
  as unrun.
- Plain functions, vectorized over the population, specific names, no dead
  code, no broad try/except.
- English report; no Persian packages.

## Decisions waiting at the Step 1 gate

The full table is in `ecsi-hw1/WORKLOG.md` (Q1-Q20). The blocking decisions:

1. Q1: repair the Python environment. Without this, no step can pass.
2. Q2: variant (b) strict-subset test is mathematically inconsistent with the
   fixed `(2^b-1)` decode. Proposed: test "within one single-GA grid step" and
   document it, or approve a special global-grid decoder.
3. Q5, Q6, Q8, Q9, Q14: statistical definitions. Proposed defaults are in the
   WORKLOG. They affect the report's tables, so approve before Step 6.

## How to resume

1. Read `CHECKLIST.md` and the last 50 lines of `actions.log`.
2. Read `ecsi-hw1/WORKLOG.md` for the current step's decisions and failures.
3. Check the environment with the import command in `README.md`.
4. Continue at the first unchecked gate. Do not skip a gate.
5. Append every action to `actions.log` and update `WORKLOG.md` after each step.
