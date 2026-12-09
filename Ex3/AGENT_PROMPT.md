# AGENT PROMPT — ECSI HW3: finish / extend / re-verify the whole package

Copy everything below the line into your agent's task prompt. It is
self-contained: the agent needs no other context.

---

## Role and goal

You are completing **Homework 3** of the course *Evolutionary Computing and
Swarm Intelligence (ECSI)* at Ferdowsi University of Mashhad. The student is
**Mohammadreza Sharifi, ID 4051342253**. The assignment (ECSI-HW3.pdf, in
Persian) is summarized below; the starting codebase already exists and is
nearly complete. Your job is to bring the whole package to a submittable,
verifiable state: code runs, numbers are real, the PDF report compiles and is
clean, the notebook executes, the README is accurate, and the two ZIPs are
assembled. Do not invent results — every number in every document must come
from `results/*.csv` produced by the code in this repo.

## The assignment (translation of ECSI-HW3.pdf)

1. Implement a **real-coded GA** for the *same functions, ranges and dimensions
   as HW1*, with **tournament selection** and the operators of the attached
   paper: **simulated binary crossover (SBX)** (Deb & Agrawal 1995) and
   **polynomial mutation** (as in NSGA-II). Respect HW1's fixed-dimension
   condition (F16 is defined only for n=2).
2. At most **10,000 function evaluations** per run; at least **10 independent
   runs** per configuration.
3. Compare against the HW1 binary-coded GA (16 bits/variable) at the same
   budget and analyze **convergence speed**.
4. Discuss how **binary precision**, the **genotype→phenotype mapping**, and
   switching to **real coding** affect search behavior.
5. For at least **3 functions**, analyze the **representation effects vs
   selection effects**.
6. Answer two questions from the SBX paper:
   **Q1** — why was SBX designed / what is the motivation? (child-distribution
   argument: β spread factor, eqs. 19–20, Hamming cliffs, fixed precision,
   fixed mapping.)
   **Q2** — give **one limitation of binary coding** and support it with
   **your own experiments**.

Reference: K. Deb & R. B. Agrawal, "Simulated Binary Crossover for Continuous
Search Space", Complex Systems 9(2):115–148, 1995. Also useful: Whitley (1994)
"A Genetic Algorithm Tutorial".

## Facts you must not re-derive or "fix"

- The HW1 repo is public: `https://github.com/rezasharifi82/ECSI-Course`
  (branch `main`). The authoritative benchmark definitions and HW1's published
  baseline results live in `Ex1/ecsi-hw1/` there (`src/benchmarks.py`,
  `src/ga.py`, `results/partA_baseline_summary.csv`). The suite:
  F1 Sphere, F3 Schwefel 1.2, F5 Rosenbrock, F6 Step, F8 Schwefel 2.26,
  F9 Rastrigin, F10 Ackley, F11 Griewank, F12 Penalized 1 — all at
  n ∈ {10,30,50} — plus F16 six-hump camel at fixed n=2 (28 instances).
- HW1 protocol conventions, kept here: budget exactly 10,000 evaluations per
  run (initialization counts), 30 runs per configuration, master seed
  20261120, seeds spawned per (instance, run) and **paired across
  configurations**, success = gap to f* ≤ 1% of |f*|, binary baseline config
  P=100, pc=0.8, pm=1/L, binary tournament k=2, 1-elitism.
- Real GA settings: SBX pc=0.9, η_c=5, per-variable crossover prob 0.5,
  bounded sampler; polynomial mutation p_m=1/n, η_m=20.
- Statistical comparison: two-sided Mann–Whitney U on final gaps per instance,
  Holm–Bonferroni at α=0.05 (house style from HW1).

## Repository layout (this working tree)

```
ecsi-hw3/
├── README.md               complete theory→results walkthrough (keep accurate)
├── AGENT_PROMPT.md         this file
├── requirements.txt        numpy, scipy, pandas, matplotlib, jupyter
├── src/
│   ├── benchmarks.py       exact HW1 suite + thresholds + optima
│   ├── operators.py        tournament/uniform, bounded SBX, polynomial mutation,
│   │                       1-point bit crossover, bit decode (vectorized)
│   ├── ga.py               run_real_ga() / run_binary_ga(), exact budget
│   ├── experiments.py      4 studies -> results/*.csv  (~80 s full run)
│   └── plots.py            3 report figures
├── notebooks/
│   └── MohammadrezaSharifi.ipynb   executed walkthrough (0 errors required)
├── report/
│   ├── main.tex            5-page report; tables are INLINED between
│   │                       %%MAIN_ROWS%% / %%PRECISION_ROWS%% markers
│   │                       (\input inside tabular breaks tectonic/XeTeX)
│   ├── figures/            convergence_grid.png, eta_ablation.png,
│   │                       selection_factorial.png
│   └── main.pdf            compiled output
└── results/
    ├── summary.csv             per-instance per-algorithm stats (28×2 rows)
    ├── significance.csv        Mann–Whitney + Holm verdicts
    ├── eta_ablation.csv        η_c ∈ {0,2,5,10} on F9/F10/F11 n=10
    ├── selection_factorial.csv {binary,real}×{tournament,uniform}
    ├── precision_ablation.csv  binary 8/16/32 bits vs exact grid optimum
    └── curves.npz, eta_curves.npz, factorial_curves.npz
```

## How to run everything

```bash
cd ecsi-hw3
python -m src.experiments            # full protocol, ~80 s, writes results/
python -m src.plots                  # regenerates report/figures/*.png
python -m src.experiments --smoke    # 5-second sanity run -> results_smoke/
cd report && tectonic main.tex       # or pdflatex main.tex twice
cd ../notebooks
jupyter nbconvert --to notebook --execute --inplace MohammadrezaSharifi.ipynb
```

## Key results (from the actual run; re-verify, don't re-invent)

- Significance (Holm α=0.05): real GA better on **22/28**, binary better on
  **5** (F1, F6, F10, F11 at n=10 and F16), 1 n.s. (F3 n=50). At n=10 it is a
  5–5 split; from n=30 the real GA wins every decided instance.
- Largest gaps: Rosenbrock n=50 21× (1.93e5 vs 4.15e6); Penalized-1 n=50
  ~5,400× (102 vs 5.48e5); F8 n=30 success 27/30 vs 6/30.
- Real GA ahead at 3,000 evaluations on 24/28.
- η_c monotone better within budget on F9/F10/F11 (η_c=0 worst everywhere).
- Selection factorial: uniform selection costs 7–18×; binary's n=10 advantage
  disappears under uniform selection (interaction effect).
- Precision: at 8 bits the binary median equals the exact grid optimum on F16
  (−1.0301); at 16 bits the ceiling is ~4 orders below what the GA reaches on
  F1, so the n≥30 losses are structural, not precision effects.
- Validation: our binary medians match HW1's published baseline medians within
  noise on 25/28 instances.

## Your task list (do all; verify each)

1. **Environment**: `pip install -r requirements.txt`; `python -m
   src.experiments --smoke` must pass before anything else.
2. **Full run**: `python -m src.experiments`; confirm `results/summary.csv`
   has 56 rows and `significance.csv` 28 rows. If any runtime error appears,
   fix the code, never the data.
3. **Figures**: `python -m src.plots`; open the three PNGs and confirm they
   are non-blank and legends/labels render.
4. **Report**: regenerate tables by running the injection step (rows live
   between the `%%MAIN_ROWS%%`/`%%END_MAIN_ROWS%%` and
   `%%PRECISION_ROWS%%`/`%%END_PRECISION_ROWS%%` markers in `report/main.tex`;
   a small script can rewrite them from the CSVs — if you edit numbers by
   hand you are doing it wrong). Compile with tectonic or pdflatex. Then
   render the PDF to images (`pdftoppm -r 60 -jpeg main.pdf page`) and LOOK at
   every page. Fix and recompile if you see: duplicate content, broken tables,
   empty pages, leftover markers (`%%`), placeholder text (TODO, XXX, 【…】,
   NaN, undefined), or numbers that disagree with `results/*.csv`.
5. **Notebook**: run the nbconvert command above; the notebook must execute
   with **0 errors** and show 3 inline figures.
6. **README**: check every number quoted in README.md against the CSVs after
   any rerun (seeds are fixed, so a clean rerun reproduces them exactly).
7. **Writing style**: short declarative sentences, concrete numbers, findings
   first, limitations admitted plainly. Ban filler: "moreover", "delve",
   "leverage", "comprehensive", "plays a crucial role", rule-of-three padding,
   em-dash spam, closing "in conclusion, it is evident…" paragraphs. The
   report must read like a student wrote it for a professor, not like a chatbot.
8. **Assemble the deliverables**:
   - **Inner (submission) zip** named `MohammadrezaSharifi-HW3.zip` containing
     ONLY: `src/` (6 files), `notebooks/MohammadrezaSharifi.ipynb`,
     `report/` (main.tex, main.pdf, figures/*.png), `results/` (CSVs + npz),
     `README.md`, `requirements.txt`. No logs, no caches, no smoke dirs.
   - **Outer (everything) zip** named `ECSI-HW3-complete.zip` containing the
     inner zip PLUS the full working tree (README, AGENT_PROMPT.md, src/,
     notebooks/, report/, results/) so nothing is lost.
9. **Final self-check** (all must be true):
   - [ ] `python -m src.experiments` runs clean and reproduces the same CSVs
         (fixed seeds ⇒ deterministic).
   - [ ] report/main.pdf compiles and every rendered page was visually
         inspected.
   - [ ] notebook executes with 0 errors.
   - [ ] no number appears in README/report/notebook that is not in results/.
   - [ ] both zips exist, unzip cleanly, and contain no junk files
         (__pycache__, .ipynb_checkpoints, logs, results_smoke).

## Constraints and honesty rules

- Never fabricate, round, or "improve" a result. If a rerun changes a number,
  update every document that quotes it.
- If something genuinely cannot be run in your environment (e.g. no LaTeX),
  say so explicitly in your final answer and deliver everything else.
- Keep the benchmark definitions identical to HW1's `benchmarks.py`; the
  fixed-dimension condition (F16 at n=2) is part of the assignment.
- Total runtime of the full protocol is ~80 seconds on a normal laptop; if it
  takes minutes, you have probably un-vectorized something.

## Deliverables of your run

1. `ECSI-HW3-complete.zip` (outer, everything) — the single artifact the
   student needs.
2. A short summary: what you ran, what you changed, what you verified, and any
   discrepancy found between documents and data.
