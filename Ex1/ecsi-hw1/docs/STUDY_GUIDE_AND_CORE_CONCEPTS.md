# Comprehensive Study Guide: Evolutionary Computing & Genetic Algorithms
## ECSI Course: Core Concepts, Mathematical Foundations, and Empirical Insights

> **Author**: Antigravity Assistant & Course Research Team  
> **Institution**: Department of Computer Engineering, Ferdowsi University of Mashhad (FUM)  
> **Course**: Evolutionary Computing and Swarm Intelligence (ECSI)  
> **Scope**: Genetic Algorithms, Schema Theory, Spatial Partitioning, Parameter Sensitivity, and Statistical Testing.

---

## Table of Contents
1. [Foundations of Evolutionary Computation](#1-foundations-of-evolutionary-computation)
2. [Canonical Genetic Algorithm & Binary Representation](#2-canonical-genetic-algorithm--binary-representation)
3. [Selection Operators and Selection Pressure](#3-selection-operators-and-selection-pressure)
4. [Recombination / Crossover Operators](#4-recombination--crossover-operators)
5. [Mutation Operators and Background Search](#5-mutation-operators-and-background-search)
6. [Replacement Strategies, Elitism, and Budget Accounting](#6-replacement-strategies-elitism-and-budget-accounting)
7. [Theoretical Foundations: Schema Theorem and Whitley (1994)](#7-theoretical-foundations-schema-theorem-and-whitley-1994)
8. [Parameter Sensitivity and Empirical Dynamics](#8-parameter-sensitivity-and-empirical-dynamics)
9. [Spatial Partitioning and Domain Decomposition](#9-spatial-partitioning-and-domain-decomposition)
10. [Statistical Rigor in Stochastic Optimization](#10-statistical-rigor-in-stochastic-optimization)
11. [Benchmark Suite Taxonomy & Landscape Properties](#11-benchmark-suite-taxonomy--landscape-properties)
12. [Quick Reference Cheatsheet & Exam Review](#12-quick-reference-cheatsheet--exam-review)
13. [Persian Summary & Key Vocabulary (خلاصه مفاهیم کلیدی به زبان فارسی)](#13-persian-summary--key-vocabulary)

---

## 1. Foundations of Evolutionary Computation

### 1.1 The Evolutionary Metaphor
Evolutionary Algorithms (EAs) are population-based stochastic metaheuristics inspired by Darwinian natural selection:
- **Individual / Chromosome**: A candidate solution $x$ in the search space $\mathcal{S}$.
- **Population**: A multiset $\mathcal{P} = \{x_1, x_2, \dots, x_P\}$ of candidate solutions maintained concurrently.
- **Fitness / Evaluation**: The objective function value $f(x)$ indicating solution quality.
- **Natural Selection**: Biasing reproduction towards higher-quality solutions ("survival of the fittest").
- **Variation Operators**: Mutation and recombination generating novel genetic diversity.

### 1.2 Exploration vs. Exploitation
Every metaheuristic navigates the fundamental trade-off:
- **Exploration (Divergence / Global Search)**: The capacity to visit widely dispersed, unvisited regions of the search space. Promoted by large population size $P$, high mutation rate $p_m$, uniform crossover, and low selection pressure.
- **Exploitation (Convergence / Local Intensification)**: The capacity to concentrate search in the neighborhood of discovered high-fitness solutions. Promoted by high selection pressure (e.g., large tournament size $k$), elitism, low mutation rate, and multi-generation local refinement.
- **Premature Convergence**: When the population loses diversity and collapses into a sub-optimal local attractor before the global optimum is located.
- **Stagnation**: When the algorithm wanders randomly without improving fitness because variation is purely destructive or selection is too weak.

---

## 2. Canonical Genetic Algorithm & Binary Representation

### 2.1 Binary Chromosome Encoding
Continuous domain bounds for variable $j \in \{1, \dots, n\}$ are given by $[lo_j, hi_j]$.
Using $b$ bits per variable, the variable is discretized into $2^b$ uniform levels.
Total chromosome length:
$$L = \sum_{j=1}^n b_j = n \cdot b$$

### 2.2 Decoding Formula
Given a binary substring $\mathbf{u} = \langle u_0, u_1, \dots, u_{b-1} \rangle \in \{0, 1\}^b$, the decoded real value is:
$$x_j = lo_j + (hi_j - lo_j) \cdot \frac{\sum_{i=0}^{b-1} u_i \cdot 2^{b-1-i}}{2^b - 1}$$
- **Discretization Step (Grid Resolution)**:
  $$\Delta x_j = \frac{hi_j - lo_j}{2^b - 1}$$
- For $b = 16$ bits, $2^{16} - 1 = 65,535$. On $[-5.12, 5.12]$, $\Delta x = \frac{10.24}{65535} \approx 1.56 \times 10^{-4}$.
- **Consequence**: The GA searches a finite discrete grid embedded within the continuous space. If $x^*$ does not lie exactly on the grid, the theoretical minimum attainable gap is bounded by $\frac{\Delta x}{2} \cdot \|\nabla f\|$.

### 2.3 Standard Binary vs. Gray Code & Hamming Cliffs
- **Hamming Distance**: Number of differing bit positions between two binary strings.
- **Hamming Cliff**: Adjacent integers whose binary encodings differ in many bits.
  - *Example*: Integer 7 (`0111`) and integer 8 (`1000`) differ in 4 bit positions! A standard mutation operator flipping 1 bit at a time cannot transit from 7 to 8 without visiting severely degraded intermediate states.
- **Gray Code**: An encoding where any two consecutive integers differ by exactly 1 bit.

---

## 3. Selection Operators and Selection Pressure

### 3.1 Fitness-Proportional Selection (Roulette Wheel)
The probability of selecting individual $i$ is proportional to its fitness:
$$p_i = \frac{f(x_i)}{\sum_{j=1}^P f(x_j)}$$
**Fatal Flaws in Practical Optimization**:
1. Requires strictly positive fitness ($f(x) > 0$).
2. Minimization requires an artificial, arbitrary inversion (e.g., $1/(1+f)$ or $f_{\max} - f$), which drastically distorts relative selection pressure.
3. **Scale Sensitivity**: Early in search, a "super-individual" dominates the population, causing premature collapse. Late in search, when all individuals have similar fitness, selection probabilities become nearly uniform, degenerating into a random walk.

### 3.2 Linear Ranking Selection
Individuals are sorted by fitness: $\text{rank} \in \{1, \dots, P\}$ (rank 1 = worst, rank $P$ = best).
Selection probability is assigned as a linear function of rank:
$$P(\text{rank}) = \frac{1}{P} \left( \eta^- + (\eta^+ - \eta^-) \frac{\text{rank}-1}{P-1} \right)$$
where $\eta^+ + \eta^- = 2$ and $1 \le \eta^+ \le 2$.

### 3.3 Tournament Selection (Size $k=2$)
- **Algorithm**: Draw 2 individuals uniformly at random with replacement. The one with lower objective value wins. Ties are broken uniformly at random.
- **Mathematical Equivalence**: Whitley (1994, Section 10.1) proved that tournament selection of size $k=2$ is mathematically identical to linear ranking with maximum selective bias $\eta^+ = 2.0$.
- **Major Theoretical and Practical Advantages**:
  1. **Strictly Comparison-Based**: Operates solely on ordinal relations ($f(a) < f(b)$). Absolutely invariant under any strictly monotonic transformation of the objective function.
  2. **Zero Inversion Required**: Seamlessly handles minimization without fitness scaling, offsets, or inversions.
  3. **Computational Efficiency**: $O(1)$ per selection, no population-wide sorting ($O(P \log P)$) or sum normalization required.
  4. **Robust Selection Pressure**: Constant selective bias regardless of whether objective differences are $10^6$ or $10^{-6}$.

---

## 4. Recombination / Crossover Operators

### 4.1 1-Point Crossover
- Given two parent chromosomes $A = \langle a_1, \dots, a_L \rangle$ and $B = \langle b_1, \dots, b_L \rangle$:
- With probability $p_c$, choose cut point $c \in \{1, 2, \dots, L-1\}$ uniformly at random.
- Offspring 1: $\langle a_1, \dots, a_c, b_{c+1}, \dots, b_L \rangle$.
- Offspring 2: $\langle b_1, \dots, b_c, a_{c+1}, \dots, a_L \rangle$.
- With probability $1 - p_c$, both parents are copied unchanged.

### 4.2 Positional Bias
- 1-Point crossover has severe **positional bias**: bits located at opposite ends of the chromosome ($x_1$ and $x_L$) have a probability of $(L-1)/(L-1) = 1.0$ of being separated if a cut occurs, whereas adjacent bits have a probability of only $1/(L-1)$ of separation.
- In multi-dimensional problems where variables are concatenated $[x_1 \mid x_2 \mid \dots \mid x_n]$, bits belonging to the same variable remain tightly linked, while variables at opposite ends of the chromosome are frequently separated.

---

## 5. Mutation Operators and Background Search

### 5.1 Bit-Flip Mutation
Each bit in an offspring chromosome is inverted independently with probability $p_m$:
$$b_k \leftarrow 1 - b_k \quad \text{with probability } p_m$$
- **Standard Heuristic**: Set $p_m = 1/L$.
- Under $p_m = 1/L$, the expected number of mutated bits per individual is:
  $$\mathbb{E}[\text{flips}] = L \cdot \left(\frac{1}{L}\right) = 1.0$$
- The probability that an individual undergoes *zero* mutations is:
  $$(1 - 1/L)^L \xrightarrow{L \to \infty} \frac{1}{e} \approx 36.8\%$$

### 5.2 The Role of Mutation
- **Allele Restoration**: If selection eliminates bit value `1` at locus $k$ across all individuals in the population, crossover *cannot* reintroduce it. Mutation is the sole operator capable of restoring lost genetic material.
- **Mutation as Background Operator vs. Search Driver**:
  - In Classical GA (Holland/Goldberg): Crossover is the primary exploratory engine; mutation is a background safety operator.
  - In Modern Continuous Optimization: Mutation performs local perturbation (exploration of neighboring hypercubes). If $p_m$ is too high ($5/L$), it destroys building blocks and devolves into random search. If $p_m$ is too low ($0.1/L$), alleles freeze and the algorithm gets stuck.

---

## 6. Replacement Strategies, Elitism, and Budget Accounting

### 6.1 Generational Replacement with 1-Elite
- **Elitism**: The single best individual found so far is preserved into the next generation without modification.
- **Critical Evaluation Rule**: The elite individual is **NOT** re-evaluated. Re-evaluating the elite wastes valuable evaluations without providing new information.
- In each generation, exactly $P - 1$ offspring are produced via selection, crossover, and mutation, and only these $P - 1$ offspring are evaluated.

### 6.2 Exact Evaluation Budget Accounting
In benchmark competitions and course assignments, algorithms must be compared under an **exact global evaluation budget** (e.g., $B = 10,000$ evaluations):
1. Generation 0 (Initialization): Evaluates exactly $P$ individuals. Remaining budget: $B - P$.
2. Generations $1, \dots, G-1$: Evaluates exactly $P - 1$ offspring per generation.
3. Final Generation $G$: If the remaining budget $R < P - 1$, only $R$ offspring are evaluated before terminating immediately.
$$\text{Total Evaluations} = P + (G-1)(P-1) + R = B$$

---

## 7. Theoretical Foundations: Schema Theorem and Whitley (1994)

### 7.1 Schema Definitions
A **schema** $H$ is a template describing a subset of chromosomes matching at fixed positions:
$$H \in \{0, 1, *\}^L$$
where $*$ is a wildcard ("don't care").
- **Order $o(H)$**: The number of fixed (non-wildcard) positions in $H$.
  - *Example*: $H = *10**1*$ has $o(H) = 3$.
- **Defining Length $\delta(H)$**: The distance between the first and last fixed positions.
  - *Example*: For $H = *10**1*$, first fixed is pos 2, last is pos 6: $\delta(H) = 6 - 2 = 4$.

### 7.2 Holland's Schema Theorem
Under fitness-proportional selection, 1-point crossover, and bit-flip mutation:
$$m(H, t+1) \ge m(H, t) \cdot \frac{f(H)}{\bar{f}} \cdot \left[ 1 - p_c \frac{\delta(H)}{L-1} \right] \cdot (1 - p_m)^{o(H)}$$
where:
- $m(H, t)$ is the number of chromosomes representing schema $H$ at generation $t$.
- $f(H)$ is the average fitness of chromosomes containing $H$.
- $\bar{f}$ is the average fitness of the entire population.
- $p_c \frac{\delta(H)}{L-1}$ is the upper bound on crossover disruption.
- $(1 - p_m)^{o(H)} \approx 1 - o(H) p_m$ is the probability that no fixed bit in $H$ is flipped by mutation.

### 7.3 The Building Block Hypothesis
Holland hypothesized that GAs work by identifying short, low-order, above-average schemata ("building blocks") and juxtaposing them via crossover to assemble higher-order, optimal solutions.

### 7.4 Whitley's (1994) Critique and Theoretical Reality
Whitley provided a rigorous reappraisal of Schema Theory:
1. **One-Generation Lower Bound**: The Schema Theorem is *not* a predictive trajectory or convergence proof. It only provides a lower bound on expected schema count for a single time step ($t \to t+1$).
2. **Sampling Variance in Finite Populations**: A population of size $P$ can only sample a microscopic fraction of all $2^L$ strings and $3^L$ schemata. The sample average $\hat{f}(H)$ has large variance, especially for higher-order schemata where $P / 2^{o(H)} \ll 1$.
3. **Epistasis and Non-Linearity**: On non-separable or deceptive functions (e.g., Rosenbrock F5, Schwefel F8), low-order schemata that appear favorable independently lead *away* from the global optimum.
4. **What Schema Theory Does NOT Explain**:
   - The trade-off between population size $P$ and generation count under a fixed evaluation budget.
   - The dynamics of tournament selection combined with elitism.
   - The interaction between crossover and mutation rates.
   - Performance on specific multimodal, continuous landscapes.

---

## 8. Parameter Sensitivity and Empirical Dynamics

### 8.1 Population Size ($P$) Trade-Off
Under a fixed budget of $B = 10,000$ evaluations:
$$G_{\text{total}} \approx \frac{B}{P}$$
- **$P = 200$**: Only $10000 / 200 = 50$ generations! The algorithm has high diversity but starves for time. It cannot iteratively climb narrow ridges or descend deep basins.
- **$P = 50$**: $10000 / 50 = 200$ generations! Quadruple the iterations. Enables continuous local refinement. In our experiments, $P=50$ statistically defeated the baseline on 22 out of 28 benchmark instances!
- **Caveat**: On extremely multimodal functions with massive numbers of deceptive local attractors, $P=50$ risks premature convergence if mutation is insufficient.

### 8.2 Crossover Probability ($p_c$)
- $p_c = 0.95$: Modest improvement over baseline $0.8$ on separable functions, allowing faster exchange of independent variable alleles.
- $p_c = 0.6$: Substantially worse (median gap ratio 1.20). Too many offspring are uncombined clones of parents, reducing search velocity.

### 8.3 Mutation Probability ($p_m$)
- $p_m = 1/L$: Empirically verified as the optimal balance point.
- $p_m = 0.1/L$: Severe penalty (median gap ratio 3.12). Population loses diversity, alleles fixate permanently, and search stalls.
- $p_m = 5/L$: Severe degradation (median gap ratio 2.28). An average of 5 bits are flipped per individual every generation, violently disrupting discovered schemata and degrading the GA into random walk.

### 8.4 Limitation of OFAT (One-Factor-At-A-Time)
OFAT modifies one parameter while holding all others fixed.
- **Fundamental Flaw**: OFAT is mathematically incapable of detecting **parameter interactions** (epistatic coupling between parameters). For instance, a high mutation rate might be beneficial *if and only if* population size is large or selection pressure is high, but OFAT cannot observe this diagonal synergy.

---

## 9. Spatial Partitioning and Domain Decomposition

### 9.1 Concept and Partitioning Protocol
Spatial domain partitioning divides the search space into $k$ sub-regions:
- $k=2$: Bisect $x_1$ into two equal sub-intervals.
- $k=4$: Divide $x_1$ into four equal sub-intervals.
- $2 \times 2$: Bisect both $x_1$ and $x_2$, forming 4 spatial quadrants.
Each region runs an independent GA instance with population $P/k$ and budget $B/k$.

### 9.2 The Seven Part B Variants
1. **$k=2$ (a)**: Equal bits (16 bits per variable inside region; finer grid).
2. **$k=4$ (a)**: Equal bits (4 regions along $x_1$).
3. **$2 \times 2$ (a)**: Equal bits across 4 quadrants.
4. **$k=2$ (b)**: Equal resolution (15 bits on split variable, keeping single-GA grid spacing).
5. **$k=4$ (b)**: Equal resolution (14 bits on split variable).
6. **$k=2$ (c)**: Cut at 37% of range (asymmetric split, proportional budget/pop).
7. **$k=2$ (d)**: Midpoint cut with 5% boundary overlap margin.

### 9.3 Why Partitioning Fails Under Fixed Global Budgets (Empirical Reality)
Our exhaustive experiments across 28 instances (5,880 runs) revealed that partitioned GA achieved **0 statistically significant wins** against the Single GA:
1. **The Budget Dilution Penalty**: Dividing budget and population by $k$ leaves each region with insufficient population ($P=50$ or $P=25$) and too few generations (50 or 25).
2. **Asymmetric Search Space Pruning (The Curse of Dimensionality)**:
   - In an $n=30$ or $n=50$ dimensional space, partitioning $x_1$ reduces the domain volume by a factor of $k$ along only 1 dimension!
   - The remaining $n-1$ dimensions are completely unreduced, yet the population is crippled from $P=100$ down to $P=25$ or $50$. The crippled population suffers rapid genetic drift and cannot optimize the remaining dimensions.
3. **Boundary Traps**: When the global optimum lies on the cut (e.g., $x_1^* = 0$ for F1, F3, F6, F9, F10, F11), it sits on the extreme boundary of both regions, where binary representation and variation operators suffer edge artifacts.

---

## 10. Statistical Rigor in Stochastic Optimization

### 10.1 Why Single Runs Are Scientifically Meaningless
Because EAs rely on pseudo-random number generators (PRNG), a single run could be exceptionally lucky or unlucky. Valid empirical benchmarking requires:
- Multiple independent runs ($N \ge 30$) initialized with distinct seeds spawned from a disciplined `SeedSequence`.
- Identical seeds across competing configurations to enable paired variance reduction.

### 10.2 Non-Parametric Statistics: Median and IQR
- Optimization outcomes are frequently non-normal, skewed, and span orders of magnitude (e.g., Rastrigin or Ackley values).
- Therefore, **Median** and **Interquartile Range (IQR = $Q_3 - Q_1$)** must be reported alongside or in preference to Mean and Standard Deviation.

### 10.3 Mann-Whitney U Test (Wilcoxon Rank-Sum)
A non-parametric test comparing the rank sums of two independent samples:
$$U = n_1 n_2 + \frac{n_1(n_1+1)}{2} - R_1$$
- Null hypothesis $H_0$: The probability of an observation from population $A$ exceeding one from $B$ equals 0.5.

### 10.4 The Multiple Comparison Problem & Holm-Bonferroni Correction
When testing $m$ hypotheses simultaneously at significance $\alpha = 0.05$, the probability of at least one false positive (Family-Wise Error Rate, FWER) is:
$$\text{FWER} \le 1 - (1 - \alpha)^m \approx 1 - (0.95)^7 \approx 30.2\%!$$
- **Holm-Bonferroni Step-Down Procedure**:
  1. Sort unadjusted p-values: $p_{(1)} \le p_{(2)} \le \dots \le p_{(m)}$.
  2. For rank $i \in \{1, \dots, m\}$, compare $p_{(i)}$ to $\frac{\alpha}{m - i + 1}$.
  3. If $p_{(i)} \le \frac{\alpha}{m - i + 1}$, reject $H_{0,(i)}$ and proceed to $i+1$.
  4. The moment $p_{(i)} > \frac{\alpha}{m - i + 1}$, stop and accept all remaining null hypotheses.
- Strictly controls FWER at $\alpha = 0.05$ while offering significantly greater statistical power than the conservative Bonferroni correction.

---

## 11. Benchmark Suite Taxonomy & Landscape Properties

| ID | Name | Domain | $x^*$ | $f^*$ | Modality | Separability | Landscape Characteristic |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---|
| **F1** | Sphere | $[-5.12, 5.12]^n$ | $[0]^n$ | 0.0 | Unimodal | Separable | Smooth, isotropic parabolic bowl; baseline benchmark for convergence rate. |
| **F3** | Schwefel 1.2 | $[-100, 100]^n$ | $[0]^n$ | 0.0 | Unimodal | Non-separable | Cumulative sum quadratic form $\sum (\sum x_j)^2$; strong epistatic interaction. |
| **F5** | Rosenbrock | $[-30, 30]^n$ | $[1]^n$ | 0.0 | Unimodal / Multimodal | Non-separable | Parabolic valley along $x_{i+1} \approx x_i^2$; notorious banana valley. |
| **F6** | Step | $[-100, 100]^n$ | $[-0.5, 0.5)^n$ | 0.0 | Unimodal | Separable | Discontinuous step plateaus $\sum \lfloor x_i + 0.5 \rfloor^2$; zero gradient almost everywhere. |
| **F8** | Schwefel 2.26 | $[-500, 500]^n$ | $[420.9687]^n$ | $-418.9829n$ | Multimodal | Separable | Distant global optimum near domain boundary; deceptive secondary optima. |
| **F9** | Rastrigin | $[-5.12, 5.12]^n$ | $[0]^n$ | 0.0 | Highly Multimodal | Separable | Cosine modulation producing regular grid of local minima; tests global jump. |
| **F10**| Ackley | $[-32, 32]^n$ | $[0]^n$ | 0.0 | Highly Multimodal | Non-separable | Exponential envelope over cosine waves; nearly flat outer region, steep hole. |
| **F11**| Griewank | $[-600, 600]^n$ | $[0]^n$ | 0.0 | Multimodal | Non-separable | Product term $\prod \cos(x_i/\sqrt{i})$ couples dimensions; becomes easier at high $n$. |
| **F12**| Generalized Penalized 1 | $[-50, 50]^n$ | $[-1]^n$ | 0.0 | Multimodal | Non-separable | Periodic sine terms with heavy boundary penalty $u(x_i, 10, 100, 4)$. |
| **F16**| Six-Hump Camel | $[-5, 5]^2$ | $(\pm 0.0898, \mp 0.7126)$ | $-1.0316$ | Multimodal (6 wells) | Non-separable | 2D landscape with 6 local minima and 2 symmetric global minima. |

---

## 12. Quick Reference Cheatsheet & Exam Review

### Essential Formulas to Memorize
1. **Bit Resolution**: $\Delta x = \frac{hi - lo}{2^b - 1}$.
2. **Chromosome Length**: $L = n \cdot b$.
3. **Mutation Rate**: $p_m = \frac{1}{L} \implies \mathbb{E}[\text{flips}] = 1$.
4. **Zero-Mutation Probability**: $P(\text{no flip}) = (1 - p_m)^L \approx e^{-1} \approx 0.368$.
5. **Schema Order $o(H)$**: Count of fixed bits ($0$ or $1$).
6. **Schema Defining Length $\delta(H)$**: Index of last fixed bit minus index of first fixed bit.
7. **Schema Disruption Bound**: $p_{\text{disrupt}} \le p_c \frac{\delta(H)}{L-1} + o(H) p_m$.
8. **Tournament Size 2 Equivalence**: Mathematically equivalent to Linear Ranking with maximum bias $\eta^+ = 2.0$.

### Top 5 Empirical Takeaways from ECSI HW1
1. **Under Fixed Evaluation Budgets, Smaller Population Often Wins**: $P=50$ gives $4\times$ more generations than $P=200$, dominating on 22 of 28 benchmarks.
2. **Canonical Mutation ($1/L$) is a Sweet Spot**: Deviating to $0.1/L$ freezes alleles; deviating to $5/L$ destroys building blocks.
3. **Spatial Partitioning Fails Without Full Dimensional Scaling**: Splitting 1 variable divides search space by only $k$, but reduces regional population by $k$, leading to fatal genetic drift in the other $n-1$ dimensions.
4. **Boundary Traps**: Centered optima lie directly on partition cut lines, creating severe boundary artifacts for regional GAs.
5. **Statistical Correction is Non-Negotiable**: Comparing 7 variants requires Holm-Bonferroni correction to prevent spurious claims of significance.

---

## 13. Persian Summary & Key Vocabulary (خلاصه مفاهیم کلیدی به زبان فارسی)

### واژه‌نامه تخصصی (Glossary of Key Terms)
- **الگوریتم ژنتیک باینری (Binary Genetic Algorithm - BGA)**: الگوریتم بهینه‌سازی مبتنی بر جمعیت که راه‌حل‌ها را به صورت رشته‌های صفر و یک کدگذاری می‌کند.
- **انتخاب تورنمنتی (Tournament Selection)**: عملگر انتخابی که در آن $k$ فرد به صورت تصادفی انتخاب شده و فرد با برازش برتر برنده می‌شود (معادل رتبه‌بندی خطی با ضریب ۲ در $k=2$).
- **تقاطع تک‌نقطه‌ای (One-Point Crossover)**: عملگر بازترکیب که یک نقطه برش مشترک تعیین کرده و دنباله‌های والد را جابجا می‌کند.
- **جهش وارونگی بیت (Bit-Flip Mutation)**: تغییر تصادفی هر بیت با احتمال مستقل $p_m = 1/L$.
- **نخبه‌گرایی (Elitism)**: انتقال مستقیم بهترین فرد نسل فعلی به نسل بعد بدون ارزیابی مجدد.
- **قضیه اسکیمای ویتلی و هالند (Schema Theorem)**: نامساوی حد پایین برای افزایش حضور اسکیمای مرتبه پایین، طول تعریف کوتاه و برازش بالاتر از میانگین در نسل بعد.
- **افرازبندی فضا (Spatial Partitioning)**: تقسیم دامنه متغیرها به زیرناحیه‌ها و اجرای موازی الگوریتم ژنتیک با تقسیم بودجه و جمعیت.
- **تعدیل هولم-بونفرونی (Holm-Bonferroni Adjustment)**: آزمون آماری ناپارامتری چندگانه برای کنترل خطای کلی نوع اول در مقایسه روش‌های مختلف.

### جمع‌بندی درس برای مرور امتحانی
۱. کدگذاری باینری دارای خطای گسسته‌سازی $\Delta x = \frac{hi-lo}{2^b-1}$ است؛ اگر نقطه بهینه پیوسته روی گره‌های شبکه نیفتد، الگوریتم به خطای صفر مطلق نمی‌رسد.  
۲. انتخاب تورنمنتی ۲تایی نیازی به وارون‌سازی تابع برازش برای مسائل کمینه‌سازی ندارد و نسبت به تبدیلات یکنوای تابع کاملاً پایدار است.  
۳. در بودجه محاسباتی ثابت (۱۰،۰۰۰ ارزیابی)، جمعیت کوچک‌تر ($P=50$) به دلیل داشتن تعداد نسل‌های بیشتر (۲۰۰ نسل در برابر ۵۰ نسل) عملکرد بسیار بهتری نشان می‌دهد.  
۴. نرخ جهش بهینه $1/L$ است؛ مقادیر کمتر موجب همگرایی زودرس و مقادیر بیشتر موجب تخریب بلوک‌های سازنده و تبدیل به جستجوی تصادفی کور می‌شوند.  
۵. افرازبندی مکانی در ابعاد بالا ($n=30, 50$) شکست می‌خورد، زیرا تنها متغیر $x_1$ افراز شده و متغیرهای دیگر دست‌نخورده باقی می‌مانند، در حالی که جمعیت هر ناحیه به $P/k$ کاهش یافته و دچار رانش ژنتیکی شدید می‌شود.
