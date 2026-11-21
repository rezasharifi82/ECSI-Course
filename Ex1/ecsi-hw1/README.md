# ECSI HW1: binary GA benchmark and partitioned search

Repository root: `ecsi-hw1/`. The assignment PDFs are in `docs/`. The English
summary of the assignment is in `docs/ASSIGNMENT_SUMMARY.md`.

## Current status

Step 1 is complete except for the Python environment check. The virtual
environment is incomplete, so the code, tests, notebooks, and report cannot run
yet. See `WORKLOG.md` for the exact missing packages. Do not treat the commands
below as verified until that is fixed.

## Layout

```
docs/          assignment PDFs and the English assignment summary
src/           benchmarks.py, ga.py, partition.py, experiments.py, stats.py, plots.py
tests/         test_benchmarks.py, test_ga.py, test_partition.py
notebooks/     thin exploration notebooks; they run top to bottom on a clean kernel
results/       raw run tables, curves, seed map
figures/       vector PDF figures generated from results/
report/        main.tex, generated tables, refs.bib
README.md      this file
WORKLOG.md     decisions, failures, open issues, step-by-step history
```

The shared checklist and roadmap live one level above this directory, next to
`actions.log`, because they are used across agent sessions:

- `../CHECKLIST.md`
- `../ROADMAP.md`
- `../actions.log`

## Environment

Expected interpreter: `ecsi-hw1/.venv/bin/python` (Python 3.14).

Required packages: numpy, scipy, pandas, pyarrow, matplotlib, joblib, jinja2,
IPython, ipykernel, jupyter, nbconvert, nbformat, pytest, tqdm.

The project is offline. Packages must be installed from the local `wheels/`
directory or already present in the virtual environment. No downloads.

```bash
cd /home/mreza/Desktop/Sources/Swarm-FUM/ECSI-Course/Ex1/ecsi-hw1
source .venv/bin/activate
python -c "import numpy, scipy, pandas, pyarrow, matplotlib, joblib, jinja2, IPython, pytest; print('ok')"
```

Run `./setup_env.sh` to repair the virtual environment. The script is for the
user, not for the coding agent. It bootstraps pip in `.venv`, installs
`requirements.txt`, registers the kernel, runs the import check, and writes
`requirements.lock.txt`.

```bash
# Offline, if a directory of wheels is available:
./setup_env.sh /path/to/wheels

# Otherwise, using the configured package index:
./setup_env.sh
```

The kernel name is `ecsi-hw1`.

## Reproduce everything

All commands run from the repository root with the virtual environment active.

```bash
cd /home/mreza/Desktop/Sources/Swarm-FUM/ECSI-Course/Ex1/ecsi-hw1
source .venv/bin/activate

# 1. Tests
python -m pytest -q

# 2. Part A: 28 instances x 7 configurations x 30 runs, 10000 evaluations each.
#    Resumable per instance. Writes results/partA_runs.parquet,
#    results/partA_curves.npz, and results/seeds.json.
python -m src.experiments --part A

# 3. Part B: single GA baseline (reused from Part A) plus seven partitioned
#    variants, 28 instances x 30 runs. Writes results/partB_runs.parquet and
#    results/partB_curves.npz.
python -m src.experiments --part B

# 4. Tables and statistics from results/ only.
python -m src.stats

# 5. Figures from results/ only.
python -m src.plots

# 6. Notebooks, if used, execute on a clean kernel.
jupyter nbconvert --to notebook --execute --inplace notebooks/01_explore.ipynb

# 7. Report
latexmk -pdf -interaction=nonstopmode -halt-on-error report/main.tex

# 8. Audit: check every quoted number against results/ and grep banned phrases.
python -m src.audit_report
```

The final commands are the contract for the modules. They will be implemented in
Steps 5-9. The README will be updated if a command changes.

## Reproducibility rules

- One master seed: `20261120` (proposed in Step 1; pending approval).
- Per-run seeds are produced once with `numpy.random.SeedSequence(master).spawn`.
- Seeds are stored in `results/seeds.json` and in every result row.
- Configurations of the same instance and run index share a seed, so paired
  comparisons are possible. Runs are independent within a configuration.
- Same seed and same code must reproduce the same curve exactly.
- Wall-clock times are recorded but are not part of the scientific result.

## Compute plan

Part A:

- Instances: 28 (9 variable-dimension functions x 3 dimensions + F16 at n = 2).
- Configurations: 7 per instance (baseline, P = 50, P = 200, pc = 0.6,
  pc = 0.95, pm = 0.1/L, pm = 5/L).
- Runs: 30 per configuration.
- Runs total: 28 x 7 x 30 = 5,880.
- Objective evaluations: 5,880 x 10,000 = 58,800,000.

Part B:

- Methods: 8 (single GA baseline plus k=2(a), k=4(a), 2x2(a), k=2(b), k=4(b),
  k=2(c) at 37%, k=2(d) with overlap).
- Runs: 28 x 8 x 30 = 6,720 if the single GA is counted again.
- Objective evaluations: 6,720 x 10,000 = 67,200,000 if counted again.
- The single GA rows are reused from Part A. Incremental work is
  28 x 7 x 30 = 5,880 runs and 58,800,000 evaluations.
- Part A plus Part B with the baseline shared: 117,600,000 evaluations.

Wall-clock time is measured in Step 4. Parallelism with joblib is added only if
the measured serial estimate is over about 30 minutes.
