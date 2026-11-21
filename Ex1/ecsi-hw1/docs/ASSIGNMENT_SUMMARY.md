# ECSI HW1: assignment summary (English)

Source: `docs/ECSI-HW1.pdf` (Persian, 2 pages). Course: population-based and
evolutionary computing, Exercise 1, Dr. Rouhani, due 2 Azar. Paper to read:
D. Whitley, "A Genetic Algorithm Tutorial", Statistics and Computing 4(2),
65-85, 1994.

## Goal

Implement a standard genetic algorithm with binary coding for single-objective
minimization, measure its sensitivity to the main parameters, and test whether
partitioning the search space and running separate GAs improves performance.

## Part A: standard GA and benchmark study (55 points)

1. Implement a GA with binary coding, 1-point crossover, and bit-flip mutation.
   Specify and justify selection, replacement policy, fitness transformation for
   minimization, and the mapping from bit strings to real decision variables.
   Use at least 16 bits per decision variable.
2. Use ten benchmark functions introduced in lecture slides 37-39, with the
   formulas and search domains exactly as given in the slides. For
   variable-dimension functions use n in {10, 30, 50}. For a fixed-dimension
   function use its standard dimension and explain why.
3. Run at least 10 independent runs per configuration. Each run has a budget of
   at most 10,000 objective evaluations, including initialization. Record the
   best objective value found so far.
4. Study the effect of population size P in {50, 100, 200}, crossover
   probability pc in {0.6, 0.8, 0.95}, and mutation probability pm with at least
   three rates (low, typical, high), including pm = 1/L where L is the
   chromosome length. A one-factor-at-a-time (OFAT) study around a documented
   baseline is acceptable.
5. Report mean, standard deviation, median, and best objective value, with
   convergence plots. Explain how dimension, modality, separability, encoding
   precision, and parameter settings affect the results.

## Part B: parallel search-space partition (35 points)

1. Design a method that divides the search domain into two or more regions and
   runs a separate GA in each region, either in parallel or as subpopulations
   with independent evaluation budgets. Explain how regions are formed, how
   boundary points are handled, and how the final answer is selected.
2. Test the method on at least five benchmark functions and compare it with a
   single GA using the same total number of objective evaluations. Do not give
   each sub-GA a full single-GA budget.
3. Discuss advantages and failure modes. In particular, explain how
   partitioning can exclude the global optimum, create artificial boundary
   effects, or become ineffective as dimension grows.

## Paper questions (10 points)

1. Identify the main components of the standard GA described in Whitley and
   relate each one to your implementation.
2. Which assumptions or observations in the paper help explain your results on
   sensitivity to parameters? Which of your experimental results are not
   explained by them?

## Fixed decisions from the master prompt

These are stricter than the PDF where the PDF gives a minimum.

- Ten functions: F1 Sphere, F3 Schwefel 1.2, F5 Rosenbrock, F6 Step,
  F8 Schwefel 2.26, F9 Rastrigin, F10 Ackley, F11 Griewank, F12 Penalized 1,
  F16 Six-hump camel.
- Nine variable-dimension functions at n in {10, 30, 50}; F16 fixed at n = 2.
  Total 28 instances.
- 16 bits per variable, plain binary, decoded by
  x = lo + (hi - lo) * int / (2^16 - 1).
- Binary tournament selection, size 2, with replacement, comparison-based.
  This equals linear ranking with bias 2.0 (Whitley section 10.1), so no
  fitness transformation is needed for minimization.
- Generational replacement with one elite. The elite is copied unchanged and is
  not re-evaluated.
- 1-point crossover with probability pc per pair; bit-flip mutation with
  probability pm per bit.
- Budget: exactly 10,000 objective evaluations per run, initialization
  included.
- Baseline: P = 100, pc = 0.8, pm = 1/L, where L = 16n.
- 30 independent runs per configuration.
- Part A OFAT: P in {50, 200}, pc in {0.6, 0.95}, pm in {0.1/L, 5/L}; all other
  factors at baseline. Seven configurations per instance.
- Part B: split x1 into k = 2 or 4 equal intervals, and a 2x2 split over x1 and
  x2. Each region runs the same GA with population P/k and a share of the
  10,000-evaluation budget. Total individuals P = 100. Variants: (a) equal
  16 bits per variable in every region; (b) equal resolution, 16 - log2(k) bits
  on the split variable; (c) k = 2 only, cut at 37% of the x1 range, with
  budget and population proportional to region width; (d) k = 2 only, midpoint
  cut with 5% overlap on each side.
- Evaluation lenses: final value at a fixed budget, consistency across runs,
  robustness across functions, and convergence dynamics.

## Functions and properties

`S` is the per-variable domain. All problems are minimization.

| ID | Name | Formula | S | n | f* | Optimum |
|---|---|---|---|---|---|---|
| F1 | Sphere | sum x_i^2 | [-100, 100] | 10, 30, 50 | 0 | 0 |
| F3 | Schwefel 1.2 | sum_i (sum_{j<=i} x_j)^2 | [-100, 100] | 10, 30, 50 | 0 | 0 |
| F5 | Rosenbrock | sum_{i=1}^{n-1} [100 (x_{i+1} - x_i^2)^2 + (x_i - 1)^2] | [-30, 30] | 10, 30, 50 | 0 | 1 |
| F6 | Step | sum (floor(x_i + 0.5))^2 | [-100, 100] | 10, 30, 50 | 0 | x_i in [-0.5, 0.5) |
| F8 | Schwefel 2.26 | sum -x_i sin(sqrt(abs(x_i))) | [-500, 500] | 10, 30, 50 | -418.9829 n | x_i = 420.9687 |
| F9 | Rastrigin | sum [x_i^2 - 10 cos(2 pi x_i) + 10] | [-5.12, 5.12] | 10, 30, 50 | 0 | 0 |
| F10 | Ackley | -20 exp(-0.2 sqrt(mean x_i^2)) - exp(mean cos(2 pi x_i)) + 20 + e | [-32, 32] | 10, 30, 50 | 0 | 0 |
| F11 | Griewank | (1/4000) sum x_i^2 - prod cos(x_i / sqrt(i)) + 1 | [-600, 600] | 10, 30, 50 | 0 | 0 |
| F12 | Penalized 1 | (pi/n){10 sin^2(pi y_1) + sum_{i=1}^{n-1} (y_i - 1)^2 [1 + 10 sin^2(pi y_{i+1})] + (y_n - 1)^2} + sum_i u(x_i, 10, 100, 4), y_i = 1 + (x_i + 1)/4 | [-50, 50] | 10, 30, 50 | 0 | -1 |
| F16 | Six-hump camel | 4 x_1^2 - 2.1 x_1^4 + x_1^6/3 + x_1 x_2 - 4 x_2^2 + 4 x_2^4 | [-5, 5] | 2 only | -1.0316285 | (0.08984, -0.71266) and (-0.08984, 0.71266) |

`u(x, a, k, m) = k (x - a)^m` if x > a; 0 if -a <= x <= a;
`k (-x - a)^m` if x < -a.

Properties used in the report, derived from the formulas:

- Separable: F1, F6, F8, F9.
- Non-separable: F3, F5, F10, F11, F12, F16.
- Optimum at the domain center: F1, F3, F6, F9, F10, F11.
- Off-center optimum: F5, F8, F12; F16 is near the center.
- The lecture slides label F8 and F9 as non-separable. The formulas are
  separable; the report will state this correction.

F16 is fixed at n = 2 because its formula has exactly two variables. F7 (noisy)
and functions that need constant tables (F14, F15, F19-F23) are excluded.

## Deliverables

- Working code in `src/`, tests in `tests/`, thin notebooks in `notebooks/`.
- Raw results in `results/`, generated figures in `figures/`, generated tables
  and the PDF in `report/`.
- `README.md` with exact reproduction commands.
- `WORKLOG.md` with decisions, failures, and open issues.
- A report in English, compiled with `latexmk`, that uses only generated tables
  and figures and cites Whitley (1994).
