# WORKLOG

Honest record of what was done, decided, what failed, and what is still open.
The shared checklist and roadmap are `../CHECKLIST.md` and `../ROADMAP.md`;
the append-only action log is `../actions.log`.

## Step 1: assignment summary, environment check, layout, ambiguities, compute plan

Status: completed. The user approved Q2 Option A and the remaining defaults on
2026-11-20. The Python environment is still blocked.

### What was done

- Read `docs/ECSI-HW1.pdf` (2 pages, Persian) in full. The text was extracted
  with `pdftotext -layout` because the read tool cannot display PDFs for this
  model.
- Read `docs/whitley1994.pdf` (21 pages) in full, also via `pdftotext -layout`.
  Sections used later: canonical GA (Section 2), ranking and tournament
  selection (Section 2 and 10.1), 1-point crossover and defining length
  (Section 3.1), schema theorem (Section 4), mutation and premature convergence
  (Section 4.1), binary alphabets and N/2^o sampling (Section 5), criticism and
  one-generation lower bound (Section 6), executable model (Section 7),
  Genitor and CHC (Sections 8.1-8.2), hill-climbing versus hyperplane sampling
  (Section 9), island and cellular models (Section 10).
- Wrote the English assignment summary in `docs/ASSIGNMENT_SUMMARY.md`.
- Confirmed the repository layout exists: `docs/`, `src/`, `tests/`,
  `notebooks/`, `results/`, `figures/`, `report/`.
- Wrote `README.md` with the intended reproduction commands and the compute
  plan.
- Computed the experiment plan:
  - Part A: 28 instances x 7 configurations x 30 runs = 5,880 runs;
    58,800,000 objective evaluations.
  - Part B: 8 methods x 28 instances x 30 runs = 6,720 runs if the single GA is
    counted again; 67,200,000 evaluations. The single GA rows are reused from
    Part A, so incremental work is 5,880 runs and 58,800,000 evaluations.
  - Part A plus Part B with the baseline shared: 117,600,000 evaluations.
- Verified the LaTeX toolchain with a hello-world English article:
  `latexmk -pdf` exits 0 and produces a PDF. `pdflatex`, `latexmk`, and
  `xelatex` are present.

### What failed

The Python environment is not usable.

- `ecsi-hw1/.venv` has an empty `site-packages` directory. None of the required
  packages import from the venv.
- The system Python has only `numpy 2.3.5` and `jinja2 3.1.6`.
- Missing on the system Python: `scipy`, `pandas`, `pyarrow`, `matplotlib`,
  `joblib`, `IPython`, `pytest`, `nbformat`, `nbconvert`, `tqdm`.
- `jupyter` is not on `PATH`, and there is no Jupyter kernel named
  `ecsi-hw1`.
- `wheels/` is empty, the pip cache has no wheels, and there is no other
  virtual environment on the machine with the packages.
- The project is offline and the assignment forbids downloads and
  `pip install`. Per the hard rule, work stops here instead of substituting
  packages or changing the toolchain.

This blocks `pytest`, notebooks, pandas/pyarrow result files, matplotlib
figures, scipy statistical tests, joblib parallelism, and the reported library
versions.

### Decisions made

1. Repository root is `ecsi-hw1/`, not its parent `Ex1/`. The PDFs and the
   existing layout are there. The shared agent files stay in `Ex1/` as
   requested.
2. The ten functions and 28 instances are exactly the master prompt's list.
   F16 is n = 2.
3. The baseline is P = 100, pc = 0.8, pm = 1/L with L = 16n.
4. The seven Part A configurations are baseline, P = 50, P = 200, pc = 0.6,
   pc = 0.95, pm = 0.1/L, pm = 5/L.
5. Part B uses only P = 100, because P = 50 with k = 4 does not divide evenly.
6. The report is English, so no xepersian or Vazirmatn is needed. The empty
   `fonts/` directory is not a blocker.
7. The exact F8 optimum value is `-418.9828872724338 * n`; the prompt's
   `-418.9829 n` is a rounded display value.
8. The exact F16 optimum value is `-1.031628453489877` at
   `(0.0898420131, -0.7126564030)` and its mirror.

### Open questions and proposed defaults

These need approval at the Step 1 gate. Defaults are what the code will do if
approved without changes.

| ID | Question | Proposed default | Why |
|---|---|---|---|
| Q1 | The Python environment is incomplete. How should it be repaired? | Provide the missing packages in `.venv` or in `wheels/` for offline installation. Do not silently substitute tools. | Hard rule 1. The assignment explicitly requires offline work. |
| Q2 | Variant (b) says 16 - log2(k) bits on the split variable so that every decoded point is a single-GA grid point. With the fixed decode `lo + (hi-lo)*int/(2^b-1)`, the exact half-range 15-bit grid is `j/32767`, while the single 16-bit grid is `i/65535`. The two sets are not a subset; only the endpoints coincide. The same holds for quarters with 14 bits. | See "Q2 detail" below. Recommended: Option A, keep exact equal intervals and replace the strict-subset test with a one-grid-step test. | It keeps one decoder and does not hide the arithmetic. The strict-subset test in Step 7 is mathematically impossible with exact continuous halves and the fixed decode. |
| Q3 | If `max_evals < P`, how large is the initial population? | Initialize `min(P, max_evals)` individuals, evaluate them, and stop. No generation is run. | The budget must be exact and no individual may be evaluated twice. |
| Q4 | P-1 is often odd. How are surplus offspring handled? | Select `2 * ceil((P-1)/2)` parents with replacement, form `ceil((P-1)/2)` pairs, produce two offspring per pair, and discard the last offspring before evaluation. | Matches the Step 3 wording and keeps exactly P-1 evaluated offspring. |
| Q5 | What is the success threshold for the per-function difficulty table? | For f* = 0, success means `final_best <= 1e-2`. For nonzero f* (F8, F16), success means `final_best <= f* + 0.01 * max(1, abs(f*))`. | Absolute 1e-2 on F8 would be far below the function's scale; a 1% relative threshold is comparable and is documented. |
| Q6 | What is the Holm family for Part B win/tie/loss? | One family per instance, containing the seven partitioned methods versus the single GA. Win if the method median is lower and adjusted p < 0.05; loss if higher and adjusted p < 0.05; otherwise tie. | It controls the family of comparisons made on the same 30 paired runs. |
| Q7 | What master seed and instance order? | Master seed `20261120`. Canonical order: F1, F3, F5, F6, F8, F9, F10, F11, F12 at n = 10, 30, 50, then F16 at n = 2. Spawn 28 x 30 = 840 seeds once; configuration and method use the same seed for the same instance and run index. | One master seed, `SeedSequence.spawn`, and paired comparisons. |
| Q8 | Which Wilcoxon variant? | `scipy.stats.mannwhitneyu(..., alternative="two-sided", method="asymptotic")` with continuity correction. Report it as the Wilcoxon rank-sum / Mann-Whitney U test. | It handles ties and 30 versus 30 samples without exact combinatorial cost. |
| Q9 | What modality labels? | Unimodal: F1, F3, F5, F6. Multimodal: F8, F9, F10, F11, F12, F16. | Standard reading of the formulas. The prompt gives separability and optimum location but not modality. |
| Q10 | How are region boundaries handled? | Closed intervals share the cut point. The cut point belongs to both adjacent regions; the duplicate is harmless because the final answer is the minimum. No gap. | Simple, testable, and matches the Step 7 coverage test. |
| Q11 | How are variant (c) population and budget rounded? | Widths 37% and 63% give populations 37 and 63 and budgets 3,700 and 6,300. Totals are exact. | P = 100 and 10,000 divide exactly at these percentages. |
| Q12 | How are variant (d) populations and budgets set? | Both regions get 50 individuals and 5,000 evaluations; overlap is 2.5% of the full x1 range on each side of the midpoint. | The two regions have equal width (55% each), so equal shares are natural. |
| Q13 | Which standard deviation? | Sample standard deviation, `ddof=1`. | It is the usual estimate over 30 independent runs. |
| Q14 | How is the sensitivity effect size defined when the baseline median is zero? | Gap ratio `(median_level - f*) / (median_baseline - f*)` when the denominator is positive; otherwise report the absolute difference and say the ratio is undefined. | A raw median ratio is undefined or misleading near f*. |
| Q15 | How are curves sampled? | Store `best_so_far[k-1]` for k = P, 200, 300, ..., 10000, plus the last evaluation. If P = 200, the first point is 200 and is not duplicated. If P = 50, the first point is 50. | Matches Step 5 and keeps 100 samples per run. |
| Q16 | How is the final Part B answer chosen on ties? | Minimum over all region final values; on an exact tie choose the lowest region index and record it. | Deterministic and auditable. |
| Q17 | What does the 2x2 split mean? | Split x1 and x2 into two equal intervals each, giving four regions. All other variables keep their full domain. | The natural reading of "2x2 split over x1 and x2". |
| Q18 | Is variant (b) required for the 2x2 split? | No. Run (b) only for k = 2 and k = 4, as Step 8 lists. | Avoids an unrequested method. |
| Q19 | Are the slides available? | The slides are not in the repository. Use the formulas and domains in the master prompt, which is the authoritative transcription. | The PDF only refers to slides 37-39; it does not contain the formulas. |
| Q20 | Should the single GA baseline be rerun for Part B? | Reuse the Part A baseline rows and curves with the same seeds. | Step 8 explicitly says to reuse them, and it saves 840 runs. |

### Q2 detail: variant (b) cannot satisfy both the exact half interval and the strict subset

A 16-bit single GA has grid values `lo + R*i/65535` for `i = 0..65535`.
An exact half interval with 15 bits has values `lo + (R/2)*j/32767` for
`j = 0..32767`, which is `lo + R*j/65534`. The equation `j/65534 = i/65535`
has no interior integer solutions because `gcd(65535, 65534) = 1`; only the
endpoints coincide. A quarter interval with 14 bits has the same problem:
`j/65532 = i/65535` has only endpoint solutions. Therefore the Step 7 test
"the set of decoded values on the split variable is a subset of the single GA's
grid" is false for the straightforward implementation.

Two consistent options:

- Option A (recommended): keep exact equal continuous intervals and `(2^b-1)`
  decoding. The region grid is the single-GA grid scaled by
  `65535/65534` (k=2) or `65535/65532` (k=4). Every region grid point is within
  one single-GA grid step of a single-GA grid point. Replace the strict-subset
  test with that one-grid-step test and document the arithmetic in the report.
  This preserves "regions cover the full domain with no gap" exactly.
- Option B: snap each region boundary to the nearest single-GA grid point.
  For k=2, region 0 is global indices 0..32767 and region 1 is 32768..65535;
  both use 15 bits and are exact subsets. For k=4, the ranges are 0..16383,
  16384..32767, 32768..49151, 49152..65535 with 14 bits. This satisfies the
  strict-subset test, but the continuous intervals leave a gap of one grid step
  between regions. Coverage would be tested on the decoded grid, not on the
  continuous interval, and the report must say so.

Option A is simpler and keeps the partition geometry exact. Option B satisfies
the literal subset test but changes the boundary convention. The choice changes
the Step 7 tests and the interpretation of variant (b).

Decision (2026-11-20): the user approved Option A. Variant (b) will use exact
equal intervals, 15/14 bits, and the `(2^b-1)` decoder. The Step 7 test will
check that every region grid point is within one single-GA grid step of a
single-GA grid point, and the report will state the arithmetic.

### Environment repair

The user moved the project from `~/ecsi-hw1`, but the move did not bring the
packages: `.venv` still has an empty `site-packages` and `wheels/` still has
zero files. A search of `/home/mreza`, `/tmp`, `/mnt`, and `/media` found no
Python package wheels and no populated venv with scipy.

`setup_env.sh` was written for the user to run. The agent did not run it and
did not install anything. It bootstraps pip inside `.venv` with `ensurepip`,
installs `requirements.txt` from a supplied wheel directory if wheels exist,
falls back to the package index otherwise, registers the `ecsi-hw1` kernel,
runs the import check, and writes `requirements.lock.txt`.

### Open issues

- The environment blocker (Q1) prevents the Step 2 gate. Until it is fixed,
  pytest and the slice notebook cannot run.
- Q2 is resolved: Option A is approved.
- Q5, Q6, Q8, Q9, and Q14 define statistics that will appear in the report.
  The user approved the proposed defaults with "you know the rest"; they remain
  recorded here for the report.
- The wall-clock estimate for Part A and Part B is not known yet. It will be
  measured in Step 4. The compute plan above is only a count of evaluations.

### Next action

The user runs `setup_env.sh`. Then run pytest and the slice notebook for the
Step 2 gate, and implement Step 3.

## Step 2: benchmark functions

Status: complete. Gate passed: 61 tests, all slice figures generated.

### What was done

- Wrote `src/benchmarks.py`:
  - Ten fully vectorized functions F1, F3, F5, F6, F8, F9, F10, F11, F12, F16.
  - A frozen `Benchmark` record with id, name, per-variable domain, fixed or
    variable dimension, exact f*, known optimum point(s), modality,
    separability, and optimum location.
  - `dimensions()`, `bounds(n)`, `f_star(n)`, `optima(n)`, and `evaluate(x)`.
    A single point returns a float; a batch returns shape (pop,).
  - `penalty_term` for the F12 piecewise penalty, so the zero-inside and
    positive-outside property can be tested directly.
- Wrote `tests/test_benchmarks.py`:
  - Optimum values with the required tolerances (F8 per n, F16 1e-4).
  - Single-point and batch shapes, and rejection of 3-D input.
  - 25 hand-computed values with the arithmetic in comments.
  - Vectorized versus a scalar Python-loop reference on 100 random points for
    every function and n in {2, 10}; F16 at n=2.
  - F12 penalty zero for |x| <= 10 and 100 at x = +/-11.
  - F11 sqrt(i) starting at 1; F3 cumulative-sum form; F6 plateau at
    0, 0.49, -0.5 and value 10 at 0.5.
  - F16 has two optima and rejects n != 2.
  - F8 and F9 are separable, F3 is not; F1 is centered, F5 is not; F16 is
    near-center; dimension rules.
- Wrote `notebooks/01_benchmark_slices.ipynb`: contour slices of F1, F9, F10,
  F16 and the n=1 F8 curve. It writes `figures/benchmark_slice_*.pdf`.
- Ran a temporary syntax and formula check with the system Python because the
  venv is empty. `py_compile` passed; all optimum checks, the 100-point naive
  comparison for every function and n, the F12 penalty, F3, F6, and F11 checks
  passed. This is not the Step 2 gate; it is only a sanity check.

### Gate result

- `.venv/bin/python -m pytest -q`: 61 passed in 0.22 s.
- `nbconvert --execute` ran the notebook top to bottom. It writes
  `figures/benchmark_slice_F1.pdf`, `F9`, `F10`, `F16`, `F16_zoom`, and
  `F8_n1.pdf`, plus PNG previews.
- Visual check: F1 has concentric level sets around 0; F9 shows the Rastrigin
  lattice; F10 is a bowl with minimum 0 at the center; F16 shows six wells and
  both global optima marked in the zoom; F8 n=1 has its global minimum at the
  red line x = 420.9687.

### What failed and was fixed

- The first `nbconvert` run failed with `ModuleNotFoundError: No module named
  'src'` because the kernel working directory is `notebooks/`. The notebook now
  checks cwd and its parent for `src/` and uses that as the repo root.
- The first F16 slice used the full [-5, 5] domain, which compresses the six
  central wells against the x1^6 term. A zoom over [-2, 2] with the two global
  optima marked was added.

### Open issues

None for Step 2.

### Next action

Implement `src/ga.py` and `tests/test_ga.py` (Step 3).

## Step 3: binary GA

Status: complete. Gate passed.

### What was done

- Wrote `src/ga.py`:
  - `decode` uses `x = lo + (hi - lo) * int / (2^b - 1)` per variable, with a
    per-variable `bits_per_var` array so Part B can use 15/14-bit chromosomes.
  - `encode` is the inverse rounding to the nearest grid point.
  - `tournament_select` draws two parents with replacement, takes the smaller
    objective, and breaks ties by a fair coin. It is comparison-based, so
    minimization needs no fitness transformation; a size-2 tournament is
    linear ranking with bias 2.0 in expectation (Whitley 1994, Section 10.1).
  - `crossover_cuts`, `swap_tails`, and `one_point_crossover`: shuffle the
    selected pool, pair consecutive rows, draw one cut in 1..L-1 per pair, and
    swap tails with probability `pc`.
  - `bit_flip_mutation`: independent flips with probability `pm` per bit.
  - `run_ga`: initialization counts toward the budget, P-1 offspring per
    generation, surplus crossover output discarded before evaluation when P-1
    is odd, one elite copied without re-evaluation, and a final partial
    generation when the remaining budget is smaller than P-1. It returns
    `best_so_far` of length `max_evals`, the final best value, the best point,
    and the number of evaluations actually performed.
- Wrote `tests/test_ga.py` with 24 tests:
  - decode endpoints equal lo and hi; mixed-width decode matches the formula.
  - encode/decode round trip on every grid point of a 9-bit chromosome and
    within one resolution step for random reals.
  - tournament prefers the better of two values (empirical 0.75 for two
    contestants) and breaks ties about half the time.
  - pc=0 and pm=0 copy exactly the tournament winners (multiset equality).
  - swap tails preserves the two-bit multiset per column; bits before the cut
    stay and bits after the cut swap.
  - cut points are uniform in 1..L-1 (chi-square, p > 1e-3).
  - empirical mutation rate over 1e6 bits is within 2% of pm.
  - exact budget for P in {50,100,200} at 10000 evaluations; odd and truncated
    cases (30,100), (7,50), (10,5), (100,1).
  - population size 1 is rejected.
  - same seed gives identical curves; a different seed gives a different curve.
  - best_so_far is non-increasing, its last value equals the final best, and
    re-evaluating best_x reproduces best_value.
  - the GA beats uniform random search on Sphere n=10 in at least 18 of 20
    seeds.

### Gate result

- `.venv/bin/python -m pytest -q`: 85 passed in 1.65 s (all tests, Steps 2-3).
- `notebooks/02_ga_rastrigin.ipynb` ran with nbconvert. One baseline run on
  Rastrigin n=10 (P=100, pc=0.8, pm=1/160, 10000 evaluations, seed 20261120)
  finished in 0.042 s, used exactly 10000 evaluations, and reached 3.3424.
  The curve is monotone and falls from about 200 to 3.34 with staircase
  improvements. The best point leaves two variables near +1 and -1, a known
  local minimum of Rastrigin, which is expected at this budget; it is not an
  implementation anomaly.
- Figure: `figures/ga_rastrigin_convergence.pdf` and `.png`.

### What failed and was fixed

- The first pytest run failed one budget case with `pop_size=1`, which the
  implementation correctly rejects. The test case was replaced by (100, 1),
  which still covers `max_evals < P`.

### Open issues

None for Step 3.

### Next action

Step 4: baseline on all ten functions at n=10 with three runs each, wall-time
measurement, anomaly investigation, and the n=50 timing estimate for Part A and
Part B.

## Step 4: baseline exploration and timing

Status: complete. Gate passed; serial execution is fast enough.

### What was done

- Wrote `src/experiments.py` with the fixed plan and a single-run driver:
  - `MASTER_SEED = 20261120`, `MAX_EVALS = 10000`, `RUNS = 30`, 16 bits per
    variable.
  - 28 instances: F1, F3, F5, F6, F8, F9, F10, F11, F12 at n = 10, 30, 50,
    then F16 at n = 2.
  - Seven Part A configurations: baseline P=100/pc=0.8/pm=1/L, P=50,
    P=200, pc=0.6, pc=0.95, pm=0.1/L, pm=5/L, with the other factors at the
    baseline.
  - `SeedSequence(20261120).spawn(28*30)`, one child per (instance, run). The
    stored seed is the first 64-bit word of that child. The seed depends only
    on the instance and run index, never on the configuration, so the seven
    configurations are paired by seed.
  - `run_one` returns the scalar record and the full best-so-far curve, and
    `sample_evaluations` defines the stored sampling grid.
- Wrote and executed `notebooks/03_baseline_timing.ipynb`:
  - Timing grid at n = 2, 10, 30, 50 for P = 50, 100, 200.
  - Baseline on all ten functions at n=10 (F16 at n=2), three runs each.
  - Anomaly checks, summary table, 10-panel gap plot, cost estimate, and a
    bit-identical replay.
- Outputs:
  - `results/step4_timing.csv`
  - `results/step4_baseline.csv`
  - `results/step4_baseline_curves.npz`
  - `results/step4_baseline_summary.csv`
  - `results/step4_timing_estimate.csv`
  - `figures/step4_baseline_gaps.pdf` and `.png`

### Gate result

- 30 baseline runs; every run used exactly 10000 evaluations.
- All final values and curves are finite; every curve is non-increasing; the
  last curve value equals the reported final best.
- No value lies below `f*` beyond the tolerance (1e-6, and 1e-3*n for F8).
- All 30 curves improve after the first population.
- All ten functions have three distinct curves across the three seeds.
- Replaying F9 n=10 run 0 from its stored seed reproduced the curve exactly.
- Baseline medians at n=10: F1 0.505, F3 492.7, F5 46.03, F6 1.0,
  F8 -4000.3, F9 5.45, F10 0.905, F11 0.639, F12 0.854; F16 is
  -1.031628 (gap about 1e-7).
- Measured wall time: 0.02-0.04 s per n=10 run and 0.09-0.18 s per n=50 run,
  depending on P. The full serial estimate is Part A 447.0 s (7.45 min),
  Part B 489.3 s (8.16 min), combined 936.3 s (15.60 min).
- Decision: serial. The estimate is below 30 minutes, so no joblib layer is
  added and the seed-to-result mapping stays direct. The parallel-versus-serial
  identity check is therefore not applicable; the replay check above covers
  determinism.

### Anomalies investigated

- **F1 and F3 plateau far from `f*` at n=10.** This is the fixed-budget
  trade-off, not a defect. F1 baseline improves from 0.37-1.24 at 10000
  evaluations to 0.00034-0.00012 at 50000 and 2.33e-5 for all three seeds at
  200000. P=50 at 10000 reaches 0.0037-0.040, while P=200 reaches 10.5-33.8:
  the smaller population gets four times as many generations under the same
  budget. Turning mutation off is much worse (746-1023), and pm=5/L is worse
  (123-409), so the baseline mutation rate is doing useful work. F3 is harder
  because the cumulative-sum form couples the variables; two of three seeds
  improve to 27.4 and 2.17e-4 at 200000 evaluations, while one remains at
  78.4. The high variance is real, not a coding error.
- **F6 ends at 1, 1, 3 instead of 0.** This is the step-function plateau. The
  baseline at 50000 evaluations reaches 0 for all three seeds, and P=50 (more
  generations) reaches 0 at 10000. P=200 at 10000 reaches 6-23. The plateau
  gives no gradient within an integer cell, so convergence to 0 needs enough
  generations to cross the 0.5 boundary in every variable. No exact zero is
  expected at the baseline budget.
- **F5 has one run at 1583 and two near 46.** Rosenbrock's curved valley
  produces seed-dependent local optima at this budget. The curve for the
  1583 run is still monotone and improves, so it is a genuine basin, not a
  stalled or NaN run.
- **F8 has one run near `f*` (gap 1.09) and two near gap 190.** Schwefel 2.26
  has many local minima; this spread is expected and is useful sensitivity
  information later.
- **F16 reaches a gap of about 1e-7 in all three runs.** The 16-bit grid over
  [-5, 5] has resolution 1.526e-4 per variable, so a gap of 1e-7 near a smooth
  optimum is consistent with the encoding; it is not below the true optimum
  beyond tolerance.
- No NaN, no infinity, no value below `f*`, no identical curves across seeds,
  and no curve that never moves.

### Open issues

None for Step 4.

### Next action

Step 5: implement the resumable Part A production runner, save
`results/partA_runs.parquet` and `results/partA_curves.npz`, and run all 5880
serial runs.

## Step 5: Part A production runs

Status: complete. Gate passed; no results interpreted yet.

### What was done

- Extended `src/experiments.py` from the Step 4 single-run driver to the Part A
  production runner:
  - The same 28-instance, 7-configuration, 30-run plan and the same
    configuration-independent seeds.
  - `sample_evaluations(P)` stores the first full population, every 100
    evaluations from 200, and the final evaluation. For P=50 and P=100 this is
    100 points; for P=200 the first point is 200, which is already on the
    every-100 grid, so it is 99 points.
  - One shard per instance under `results/partA_shards/`, written atomically
    after the instance validates. A later invocation skips a shard only if its
    row count, plan columns, seeds, evaluation count, values, curve shape,
    monotonicity, and final-curve value all validate. A corrupt shard is
    recomputed.
  - The final parquet and npz are assembled from the shards in instance order.
  - Validation inside the runner: 5880 rows, unique (function, n, config, run),
    every run exactly 10000 evaluations, no NaN or infinity, and
    `final_best >= f_star - tolerance` (1e-3*n for F8, 1e-6 otherwise).
- Wrote `tests/test_experiments.py` (13 tests): plan shape and order, seven
  configurations, 840 unique spawn seeds and config independence, the sampling
  grid for P=50/100/200, `run_one` record fields and reproducibility, synthetic
  instance validation, rejection of wrong evaluation counts, below-optimum
  values, off-plan seeds, duplicate runs, and an atomic shard round trip with
  corruption rejection.
- Ran Part A: `.venv/bin/python -m src.experiments`. All 28 instances ran in
  7 min 54 s, in line with the 7.45 min estimate. Re-running the command skipped
  all 28 valid shards and reassembled the outputs in 5.5 s.

### Gate result

- `.venv/bin/python -m pytest -q`: 98 passed in 2.34 s.
- `results/partA_runs.parquet`: 5880 rows, 14 columns, 840 rows per
  configuration, 210 rows per instance, 123607 bytes.
- `results/partA_curves.npz`: 5880 curves plus three sample grids, 3930788
  bytes.
- Independent audit: no duplicates, no NaN, all 10000 evaluations, all values
  at or above `f*` within tolerance, every curve finite, non-increasing, and
  ending at the stored final best. The seeds are uint64 and match the plan
  exactly. The 30 Step 4 baseline rows are reproduced bit-for-bit in Part A,
  which confirms that the production runner and the exploratory notebook share
  the same seed-to-run mapping.

### How to read the curve file

- `sample_evals_P50`, `sample_evals_P100`, `sample_evals_P200` are the
  evaluation counts for each population size.
- A curve key is `<function>_n<n>_<config_slug>_r<run:02d>`, for example
  `F9_n10_baseline_r00`. Its array has the same length as the grid for its P.
- The scalar rows in the parquet carry `config_slug` and `P`, so joining a row
  to its curve needs no name parsing beyond the documented key format.

### Open issues

None for Step 5. Step 6 will use `results/` only and must not rerun the GA.

### Next action

Step 6: implement `src/stats.py` and `src/plots.py`, generate all Part A tables
and figures from the saved files, and write the data-first observations in the
WORKLOG.


## Part B: Step 8 Analysis and Outputs

Status: complete. Gate passed.

### What was done

- Implemented `src/part_b_experiments.py`: 7 partitioned methods (k=2/4 a,
  2x2 a, k=2/4 b, k=2 c at 37% cut, k=2 d with 5% overlap), 28 instances,
  30 runs each, exactly 10,000 evaluations. Saved `results/partB_runs.parquet` (5,880 rows).
- Generated sampled curves for all 5,880 runs at standard evaluation grid
  `{100, 200, ..., 10000}`: saved `results/partB_curves.npz` (4.16 MB).
- Implemented `src/part_b_stats.py`:
  - `load_combined_runs`: joined Part B with Part A Single GA baseline (6,720 rows).
  - `summarize_part_b`: mean, std, median, best, median gap.
  - `compute_win_tie_loss`: two-sided Mann-Whitney U test vs Single GA with Holm-Bonferroni correction (alpha = 0.05).
  - 5 Core Analyses implemented:
    1. Center-optimum functions (F1, F3, F6, F9, F10, F11): midpoint (k=2 a) vs 37% offset (k=2 c).
    2. Off-center / boundary functions (F5, F8, F12, F16).
    3. Dimensional scaling trends across n in {10, 30, 50}.
    4. Equal bits (a) vs Equal resolution (b).
    5. Losing cases autopsy: logs optimum coordinate relative to cuts, region distribution, and primary cause.
  - Exported 7 LaTeX tables to `report/tables/`: `partB_summary_n10.tex`, `partB_summary_n30.tex`,
    `partB_summary_n50.tex`, `partB_summary_F16.tex`, `partB_win_loss.tex`, `partB_center_offset.tex`,
    `partB_resolution_ab.tex`, `partB_losing_cases.tex`.
- Implemented `src/part_b_plots.py` and `src/part_b_outputs.py`:
  - Generated 28 convergence plots with median and IQR overlays (`figures/partB_convergence_*.pdf`).
  - Generated summary bar chart `figures/partB_win_loss_summary.pdf`.
  - Generated dimension scaling trend `figures/partB_scaling_by_dimension.pdf`.
- Added `tests/test_part_b_stats.py` (6 unit tests, all passing).

### Key Empirical Findings from Data

1. **Overall Performance**: Across all 28 instances, partitioned GA achieves 0 statistically significant wins against the Single GA baseline.
   - k=2 (a): 0 wins, 8 ties, 20 losses (median gap ratio 1.378)
   - k=4 (a): 0 wins, 4 ties, 24 losses (median gap ratio 2.340)
   - 2x2 (a): 0 wins, 6 ties, 22 losses (median gap ratio 1.985)
   - k=2 (b): 0 wins, 8 ties, 20 losses (median gap ratio 1.327)
   - k=4 (b): 0 wins, 2 ties, 26 losses (median gap ratio 2.242)
   - k=2 (c): 0 wins, 4 ties, 24 losses (median gap ratio 1.461)
   - k=2 (d): 0 wins, 8 ties, 20 losses (median gap ratio 1.384)
2. **Why Partitioning Loses Under Equal Total Budget**:
   - **Budget & Population Dilution**: Splitting budget and population ($P/k$, $\text{evals}/k$) starves each island. A population of 25 or 50 individuals runs for only 25 or 50 generations, suffering severe premature convergence and genetic drift.
   - **Asymmetric Search Space Pruning**: Splitting along $x_1$ only reduces the domain volume by a factor of $k$ (e.g. $1/2$ or $1/4$). In $n=30$ or $n=50$ dimensions, the remaining 29 or 49 variables span the full unmodified domain, but the population is now too small to explore them effectively.
   - **Boundary / Cut Point Dynamics**: On center-optimum functions, the midpoint cut splits the optimum exactly on the boundary between regions. However, the 37% offset cut (k=2 c) did not rescue the partitioned GA; in fact, the smaller region ($P=37$) suffered even worse genetic drift.
3. **Resolution vs Equal Bits**: Variant (a) and variant (b) perform similarly; the slight discretization difference is dwarfed by the massive impact of population dilution.

### Next Action

Step 9: Complete English academic paper (`report/paper_en.tex`), Persian academic paper (`report/paper_fa.tex`), comprehensive study guide (`docs/STUDY_GUIDE_AND_CORE_CONCEPTS.md`), and visual architectural diagrams.
