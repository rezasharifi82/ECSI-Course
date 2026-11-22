# Comprehensive Study Guide: Evolutionary Computing & Genetic Algorithms
## ECSI Course: Core Concepts, Mathematical Foundations, and Empirical Insights

> **Author**: Reza Sharifi & Antigravity Research Assistant  
> **Institution**: Department of Computer Engineering, Faculty of Engineering, Ferdowsi University of Mashhad (FUM)  
> **Course**: Evolutionary Computing and Swarm Intelligence (ECSI) --- Project 1  
> **Audience**: Designed for everyone—from absolute beginners with **zero prior knowledge of Genetic Algorithms** to advanced researchers reviewing Schema Theory and statistical rigor.

---

## Table of Contents
1. [Prologue: Genetic Algorithms for Absolute Beginners (Zero-to-Hero Primer)](#1-prologue-genetic-algorithms-for-absolute-beginners-zero-to-hero-primer)
   - 1.1 What is an "Optimization Problem"? (The Foggy Mountain Analogy)
   - 1.2 Why Not Just Check Every Possibility? (Combinatorial Explosion)
   - 1.3 Nature's Solution: Darwinian Natural Selection
   - 1.4 The Genetic Vocabulary Bridge (Biology vs. Computer Science)
   - 1.5 How Does a Binary String Turn into Real Numbers? (Step-by-Step Numerical Example)
   - 1.6 Walkthrough of ONE Complete Generation (A Toy Example with 4 Individuals)
2. [The Big Story of Project 1: What Did We Do and Why?](#2-the-big-story-of-project-1-what-did-we-do-and-why)
   - 2.1 The Laboratory Setup & Strict Budget Accounting (10,000 Evaluations)
   - 2.2 Part A: The Three Knobs We Turned (OFAT Parameter Sensitivity)
   - 2.3 Part B: The Spatial Domain Partitioning Experiment (Dividing the Map)
   - 2.4 The Top Surprises and Empirical Takeaways
3. [Deep Dive into GA Mechanics & Design Choices](#3-deep-dive-into-ga-mechanics--design-choices)
   - 3.1 Binary Chromosome Representation and Discretization Grids
   - 3.2 Hamming Cliffs: Why Gray Code Matters
   - 3.3 Selection: Why Tournament Selection Beats Roulette Wheel
   - 3.4 Crossover: 1-Point Cut and Positional Bias
   - 3.5 Mutation: The Critical $1/L$ Sweet Spot
   - 3.6 Elitism and Generational Replacement Without Wasting Evaluations
4. [Theoretical Foundations: Schema Theorem & Whitley (1994)](#4-theoretical-foundations-schema-theorem--whitley-1994)
   - 4.1 What on Earth is a "Schema"? (The Cookie-Cutter Analogy)
   - 4.2 Schema Order $o(H)$ and Defining Length $\delta(H)$
   - 4.3 Holland's Schema Theorem Deconstructed Term-by-Term
   - 4.4 The Building Block Hypothesis
   - 4.5 What Whitley (1994) Explains vs. What Schema Theory Fails to Explain
5. [Why Spatial Domain Partitioning Failed (Part B Autopsy)](#5-why-spatial-domain-partitioning-failed-part-b-autopsy)
   - 5.1 The Intuition Behind Partitioning
   - 5.2 Autopsy Reason 1: The Budget Dilution Penalty
   - 5.3 Autopsy Reason 2: The Curse of Dimensionality & Genetic Drift
   - 5.4 Autopsy Reason 3: The Midpoint Boundary Trap
   - 5.5 Autopsy Reason 4: Grid Resolution vs. Population Starvation
6. [Statistical Rigor: Separating Scientific Signal from Stochastic Noise](#6-statistical-rigor-separating-scientific-signal-from-stochastic-noise)
   - 6.1 Why a Single Run is Scientifically Meaningless
   - 6.2 Why We Report Median and IQR Instead of Mean and Std
   - 6.3 Mann-Whitney U Test (Wilcoxon Rank-Sum)
   - 6.4 The Multiple Comparison Fallacy & Holm-Bonferroni Correction
7. [Visual Benchmark Landscape Taxonomy](#7-visual-benchmark-landscape-taxonomy)
   - 7.1 The 10 Test Functions: Modality, Separability, and Pitfalls
   - 7.2 Benchmark Comparison Table
8. [Master Oral Exam & Defense Cheatsheet (15 High-Yield Q&As)](#8-master-oral-exam--defense-cheatsheet-15-high-yield-qas)
9. [Persian Comprehensive Summary (خلاصه جامع و راهنمای مفاهیم به زبان فارسی)](#9-persian-comprehensive-summary-خلاصه-جامع-و-راهنمای-مفاهیم-به-زبان-فارسی)
   - 9.1 مفاهیم پایه به زبان ساده
   - 9.2 یافته‌های اصلی پروژه در یک نگاه
   - 9.3 واژه‌نامه تخصصی انگلیسی به فارسی

---

## 1. Prologue: Genetic Algorithms for Absolute Beginners (Zero-to-Hero Primer)

If you have never studied Genetic Algorithms (GAs) before, this section will build your intuition from the ground up without using dense mathematical jargon.

### 1.1 What is an "Optimization Problem"? (The Foggy Mountain Analogy)
Imagine you are blindfolded and dropped by parachute onto an enormous, unfamiliar mountain range at night in thick fog.
- The mountain range has peaks, cliffs, smooth bowls, and thousands of deep valleys.
- Your objective is to find the **absolute lowest valley in the entire terrain** (the global minimum).
- You cannot see the landscape. You can only feel the ground right under your feet and check your altimeter (this is called **evaluating the objective function**).
- If you simply take steps downhill, you will quickly reach the bottom of the nearest tiny ditch. But that ditch might be 2,000 meters above the true sea-level valley! This trap is called a **local minimum**.

An **Optimization Algorithm** is an intelligent search strategy designed to navigate this vast, blind landscape and discover the optimal coordinates $(x_1, x_2, \dots, x_n)$ that minimize (or maximize) the altitude $f(x)$.

```
   Altitude (Cost)
       ^            Local Minimum                     Global Minimum
       |              (Trap!)                       (True Best Goal)
       |               \  /                             \  /
       |       /\       \/        /\                     \/
       |      /  \               /  \                   /  \
       +-----+----+-------------+----+-----------------+----+-----> Location (x)
```

### 1.2 Why Not Just Check Every Possibility? (Combinatorial Explosion)
Why not lay down a fine grid over the map and check every single point?
Suppose our problem has $n = 50$ variables (dimensions), and each variable is tested at just 1,000 points.
The total number of points to evaluate is:
$$1000^{50} = (10^3)^{50} = 10^{150}$$
To put this number in perspective: there are only about $10^{80}$ atoms in the entire observable universe! If a supercomputer evaluated one billion points every microsecond since the Big Bang, it would have explored essentially $0.0000000000000000001\%$ of the search space.

Brute-force grid search is mathematically impossible. We need an intelligent, heuristic method that samples promising areas while constantly exploring new territories.

### 1.3 Nature's Solution: Darwinian Natural Selection
Over 3.8 billion years, biological evolution on Earth solved an immensely difficult optimization problem: how to design organisms capable of surviving and thriving in complex, ever-changing environments.
Charles Darwin recognized three universal principles:
1. **Variation**: Individuals in a population have different traits (different genes).
2. **Heredity**: Offspring inherit traits from their parents.
3. **Differential Survival (Selection)**: Individuals with traits better suited to their environment are more likely to survive, mate, and pass their genes to the next generation ("Survival of the Fittest").

A **Genetic Algorithm (GA)** is simply a computer program that simulates this biological process inside computer memory to solve mathematical and engineering problems!

### 1.4 The Genetic Vocabulary Bridge (Biology vs. Computer Science)
Computer scientists borrowed biological terms. Here is the exact translation:

| Biological Term | Genetic Algorithm Meaning | Concrete Example in Our Project |
|:---|:---|:---|
| **Individual / Organism** | One single candidate solution to the problem | A coordinate point in 10-dimensional space |
| **Population** | A collection/team of candidate solutions maintained concurrently | A group of $P = 100$ candidate points |
| **Chromosome / Genotype** | The internal digital encoding of the solution | A binary string of zeros and ones: `01101011...` |
| **Gene / Locus** | One specific bit position in the chromosome | Position #4 in the bitstring |
| **Allele** | The specific value stored at that gene | A `0` or a `1` |
| **Phenotype** | The decoded, real-world value of the parameters | Real numbers: $(x_1 = 1.25, x_2 = -3.40, \dots)$ |
| **Fitness / Cost** | How good or bad the solution is | The value of $f(x)$ (lower is better for minimization) |
| **Generation** | One iterative step/cycle of the algorithm | Cycle $t \to t+1$ |
| **Selection** | Choosing better individuals to act as parents | Binary Tournament Selection |
| **Crossover (Recombination)**| Mating: cutting and swapping parts of two parent bitstrings | 1-Point Crossover |
| **Mutation** | Random copying error: accidentally flipping a bit | Flipping `0` to `1` with probability $p_m$ |
| **Elitism** | Preserving the all-time best individual untouched | Copying the best champion directly to next generation |

### 1.5 How Does a Binary String Turn into Real Numbers? (Step-by-Step Numerical Example)
In our project, we use **Binary Encoding**. But benchmark functions like Sphere or Rastrigin take real continuous numbers (like $x_1 = -2.35, x_2 = 4.12$). How do we convert a string of `0`s and `1`s into real numbers?

#### The Recipe:
1. Divide the chromosome into chunks of $b$ bits for each variable. In our project, $b = 16$ bits per variable.
2. Read the $b$ bits as a standard binary unsigned integer $u \in \{0, 1, \dots, 2^b - 1\}$.
3. Map $u$ linearly onto the desired continuous range $[lo, hi]$ using the decoding formula:
$$x = lo + (hi - lo) \cdot \frac{u}{2^b - 1}$$

#### Concrete Toy Example:
Suppose a variable $x$ lies in the range $[-5.0, +5.0]$, and we use $b = 4$ bits.
- Minimum possible integer: `0000` $\implies u = 0$.
- Maximum possible integer: `1111` $\implies u = 2^4 - 1 = 15$.
- Suppose an individual has the chromosome chunk `1100`:
  1. Convert binary `1100` to base-10 integer:
     $$u = (1 \times 2^3) + (1 \times 2^2) + (0 \times 2^1) + (0 \times 2^0) = 8 + 4 + 0 + 0 = 12$$
  2. Map to the continuous range $[-5.0, +5.0]$:
     $$x = -5.0 + (5.0 - (-5.0)) \cdot \frac{12}{15} = -5.0 + 10.0 \times 0.8 = -5.0 + 8.0 = +3.0$$
- Result: The binary string `1100` decoded to the real number $+3.0$!

#### What is "Grid Resolution"?
Because 4 bits can only represent 16 distinct numbers, the step size between any two adjacent values is:
$$\Delta x = \frac{hi - lo}{2^b - 1} = \frac{10.0}{15} \approx 0.667$$
With $b = 16$ bits (used in our project):
$$2^{16} - 1 = 65,535 \implies \Delta x = \frac{10.24}{65535} \approx 0.000156$$
This means our binary GA can pinpoint coordinates with an accuracy of roughly $1.5 \times 10^{-4}$.

### 1.6 Walkthrough of ONE Complete Generation (A Toy Example with 4 Individuals)
Let's see exactly how a Genetic Algorithm works from start to finish across one full generation.
We want to **minimize** $f(x) = x^2$ on the range $[-5, 5]$ with $b = 4$ bits. (The true global minimum is at $x^* = 0$, where $f(x^*) = 0$).

#### Step 0: Initial Population (Random Generation 0)
Suppose our population has $P = 4$ individuals:

| Individual | Binary Chromosome | Integer $u$ | Real Value $x$ | Cost $f(x) = x^2$ | Status |
|:---|:---:|:---:|:---:|:---:|:---|
| **Ind 1** | `1100` | 12 | $+3.0$ | $9.0$ | Mediocre |
| **Ind 2** | `1001` | 9 | $+1.0$ | $1.0$ | **Current Champion!** |
| **Ind 3** | `0011` | 3 | $-3.0$ | $9.0$ | Mediocre |
| **Ind 4** | `1111` | 15 | $+5.0$ | $25.0$ | Terrible |

#### Step 1: Elitism (Protect the King!)
Ind 2 is the best solution found so far ($f = 1.0$).
With **1-Elitism**, we take Ind 2 (`1001`) and place it directly into the next generation. It is **NOT** re-evaluated, saving budget!

#### Step 2: Selection (Binary Tournament, Size $k=2$)
To create the remaining $P - 1 = 3$ individuals, we need to pick parents.
We run a "tournament": randomly pick 2 individuals from the population; whichever has a lower cost wins!
- **Match 1**: Ind 1 ($f=9.0$) vs. Ind 4 ($f=25.0$) $\implies$ **Ind 1 wins!** (Parent A = `1100`)
- **Match 2**: Ind 2 ($f=1.0$) vs. Ind 3 ($f=9.0$) $\implies$ **Ind 2 wins!** (Parent B = `1001`)
Notice how the terrible Ind 4 had zero chance of winning. Better solutions are favored automatically!

#### Step 3: Crossover (1-Point Recombination)
We take Parent A (`1100`) and Parent B (`1001`).
With crossover probability $p_c$ (say, 80%), we pick a random cut point, say after bit 2:
```
Parent A:  1 1 | 0 0
Parent B:  1 0 | 0 1
               ^ Cut Point
```
We swap the tails:
- **Child 1**: `1 1` (from A) + `0 1` (from B) = `1101` (Integer 13, $x = +3.67$)
- **Child 2**: `1 0` (from B) + `0 0` (from A) = `1000` (Integer 8, $x = +0.33$)

#### Step 4: Mutation (Independent Bit-Flip)
Each bit has a tiny chance $p_m$ of flipping.
Suppose during copying of Child 2 (`1000`), the first bit flips from `1` to `0`:
- Mutated Child 2 becomes `0000` (Integer 0, $x = -5.0$).
Suppose Child 1 (`1101`) has no mutations $\implies$ `1101`.
Now generate one more child via tournament to fill the 4th spot: suppose it produces `1000` (Integer 8, $x = +0.33$).

#### Step 5: Evaluate the New Generation (Generation 1)
Now evaluate our new generation:
- **Elite (Ind 2 preserved)**: `1001` $\implies x = +1.0$, $f(x) = 1.0$
- **New Offspring 1**: `1101` $\implies x = +3.67$, $f(x) = 13.47$
- **New Offspring 2**: `0000` $\implies x = -5.0$, $f(x) = 25.0$
- **New Offspring 3**: `1000` $\implies x = +0.33$, $f(x) = 0.11$ $\longleftarrow$ **NEW RECORD!**

Look at what happened: in just one generation, the algorithm combined parts of parents, explored the space, and found $x = +0.33$ with $f(x) = 0.11$, nearly ten times closer to the true optimum than the initial generation!
Repeat this cycle for 100 or 200 generations, and the population concentrates tightly around the optimal solution.

---

## 2. The Big Story of Project 1: What Did We Do and Why?

### 2.1 The Laboratory Setup & Strict Budget Accounting (10,000 Evaluations)
In academic research and fair benchmarking, you cannot let an algorithm run forever until it gets lucky. You must give every competing method the **exact same computational budget**.
- **Budget Rule**: Exactly **10,000 objective function evaluations** per run.
- **Why this matters**:
  - In Generation 0, the algorithm evaluates $P$ individuals.
  - In each subsequent generation, 1 elite is carried over without evaluation, so exactly $P - 1$ offspring are evaluated.
  - The run terminates the instant the 10,000th evaluation is performed (the final generation is truncated if needed).
- **The Suite**: 10 classical benchmark functions, evaluated at dimensions $n = 10, 30, 50$ (plus F16 in 2D), giving **28 distinct problem instances**.
- **Repetitions**: Every configuration is run **30 independent times** using distinct random seeds derived from a master seed.
- **Scale**: Part A = 5,880 runs; Part B = 5,880 runs; **Total = 11,760 runs**.

### 2.2 Part A: The Three Knobs We Turned (OFAT Parameter Sensitivity)
We wanted to know: *How sensitive is the Genetic Algorithm to its hyperparameters?*
We used the **One-Factor-At-A-Time (OFAT)** protocol. Starting from a standard baseline ($P=100, p_c=0.8, p_m=1/L$), we varied one parameter while holding the others fixed:

1. **Population Size ($P$)**:
   - Tested: $P = 50$ (small team) vs. $P = 100$ (baseline) vs. $P = 200$ (large crowd).
2. **Crossover Probability ($p_c$)**:
   - Tested: $p_c = 0.60$ (low mating) vs. $p_c = 0.80$ (baseline) vs. $p_c = 0.95$ (high mating).
3. **Mutation Rate ($p_m$)**:
   - Tested: $p_m = 0.1/L$ (very low) vs. $p_m = 1/L$ (baseline: 1 flip per string) vs. $p_m = 5/L$ (aggressive: 5 flips per string).

### 2.3 Part B: The Spatial Domain Partitioning Experiment (Dividing the Map)
In Part B, we tested a common engineering intuition:
*"If a search space is too big, why not cut the domain into smaller boxes, run an independent GA in each box, and take the best result at the end?"*
- We tested 7 partitioned variants:
  - $k=2$ (a): Split dimension $x_1$ into 2 halves; each gets $P=50$ and 5,000 evaluations. 16 bits per variable inside the box (finer grid).
  - $k=4$ (a): Split $x_1$ into 4 slices; each gets $P=25$ and 2,500 evaluations.
  - $2 \times 2$ (a): Split both $x_1$ and $x_2$ into 4 quadrants ($P=25$, 2,500 evals each).
  - $k=2$ (b) & $k=4$ (b): Same slices, but with reduced bits so grid resolution matches the single GA.
  - $k=2$ (c): Asymmetric 37% cut (moving the cut away from the center).
  - $k=2$ (d): 5% overlapping boundary to prevent points near the cut from being missed.

### 2.4 The Top Surprises and Empirical Takeaways
1. **$P=50$ Crushed $P=200$ (The Generation Count Rule)**:
   - Under a fixed budget of 10,000 evaluations, $P=50$ decisively beat the baseline on **22 out of 28 benchmark instances**! Meanwhile, $P=200$ lost on 25 out of 28 instances.
   - **Why?** $P=50$ buys **200 generations** of iterative selection and improvement. $P=200$ buys only **50 generations**. The extra iterations allow the algorithm to climb down deep valleys, whereas $P=200$ starves for time.
2. **Mutation Has a Razor-Sharp Optimum at $p_m = 1/L$**:
   - If you lower mutation to $0.1/L$, performance collapses (median error is **3.1 times worse**). Alleles freeze and the algorithm gets permanently stuck.
   - If you raise mutation to $5/L$, performance also collapses (median error is **2.3 times worse**). Flipping 5 bits every generation shreds discovered solutions like putting them in a blender.
3. **Spatial Domain Partitioning Scored ZERO Wins (0 / 28)**:
   - Not a single partitioned variant managed to beat the standard single GA on even one benchmark instance!
   - Why? Splitting $x_1$ in half does *not* simplify the problem when there are 30 or 50 dimensions. The other 29 or 49 dimensions are still full-sized. But now your population is shrunken to a pathetic 25 individuals with only 2,500 evaluations. The shrunken population suffers fatal genetic drift and loses all diversity.

---

## 3. Deep Dive into GA Mechanics & Design Choices

### 3.1 Binary Chromosome Representation and Discretization Grids
When we encode a continuous variable using $b$ bits, we are discretizing continuous space into a grid of $2^b$ points:
$$L = n \cdot b$$
For $n = 50$ dimensions and $b = 16$ bits, the total chromosome length is:
$$L = 50 \times 16 = 800 \text{ bits}$$
The total number of possible bit combinations is $2^{800} \approx 6.6 \times 10^{240}$.

The resolution (distance between adjacent grid points) for variable $j$ bounded in $[lo_j, hi_j]$ is:
$$\Delta x_j = \frac{hi_j - lo_j}{2^b - 1}$$
- On Sphere ($[-5.12, 5.12]$): $\Delta x = 10.24 / 65535 \approx 1.56 \times 10^{-4}$.
- On Griewank ($[-600, 600]$): $\Delta x = 1200 / 65535 \approx 1.83 \times 10^{-2}$.

> **Key Exam Insight**: If the true mathematical optimum $x^*$ does not coincide exactly with a grid point, a binary GA can never achieve a mathematical error of zero. It will hit a "discretization floor."

### 3.2 Hamming Cliffs: Why Gray Code Matters
In standard binary encoding, adjacent integers can have drastically different bit representations:
- Integer 7 = `0 1 1 1`
- Integer 8 = `1 0 0 0`
Notice that moving from 7 to 8 requires flipping **all 4 bits simultaneously**! This is called a **Hamming Cliff**.
If an algorithm is at 7 and needs to reach 8, a single bit mutation will change it to 6, 5, 3, or 15, but can never reach 8 in one step.
- **Gray Code** is an alternative binary representation where any two consecutive integers differ by exactly 1 bit. In our canonical baseline, standard binary was used to faithfully test Whitley's benchmark framework.

### 3.3 Selection: Why Tournament Selection Beats Roulette Wheel
Historically, John Holland's original 1975 GA used **Fitness-Proportional Selection (Roulette Wheel)**, where selection probability is:
$$p_i = \frac{f(x_i)}{\sum_{j=1}^P f(x_j)}$$

In our project, we chose **Binary Tournament Selection (Size $k=2$)**. Why?
1. **Minimization Without Inversion**: Roulette wheel requires positive fitness where bigger is better. For minimization, you have to invent artificial transformations like $1/(1+f)$ or $f_{\max} - f$. These arbitrary transformations severely distort selection pressure.
2. **Invariance to Monotonic Transformations**: Tournament selection only compares who is smaller: $f(A) < f(B)$. If you add $10^6$ to all fitness values or take the logarithm, the winner is completely unchanged.
3. **Whitley's Equivalence Theorem**: Darrell Whitley (1994, Section 10.1) proved that binary tournament selection ($k=2$) with replacement is **mathematically identical in expectation to Linear Ranking Selection with maximum selective bias $\eta^+ = 2.0$**.
4. **Computational Speed**: Tournament selection takes $O(1)$ time per pick, whereas roulette wheel requires a population-wide sum and prefix search ($O(P)$ or $O(P \log P)$).

### 3.4 Crossover: 1-Point Cut and Positional Bias
In 1-Point Crossover, a cut position $c \in \{1, \dots, L-1\}$ is chosen uniformly at random.
- **Positional Bias**: The probability that two bits at positions $i$ and $j$ are separated by the cut is:
$$P(\text{separation}) = \frac{|i - j|}{L - 1}$$
- If two bits are adjacent ($|i - j| = 1$), they are separated with probability only $1/(L-1) \approx 0.1\%$.
- If two bits are at opposite ends of the chromosome ($|i - j| = L-1$), they are separated with probability $100\%$!
- **Impact on Benchmarks**: In our encoding, all 16 bits of variable $x_1$ are stored together, followed by $x_2$, etc. Because bits of the same variable are adjacent, 1-point crossover rarely disrupts an individual variable. However, it easily disrupts relationships between $x_1$ and $x_{50}$. This explains why the GA handles separable functions (like Sphere and Rastrigin) much better than strongly coupled functions (like Schwefel 1.2).

### 3.5 Mutation: The Critical $1/L$ Sweet Spot
Mutation tests each bit independently and flips it with probability $p_m$.
- When $p_m = 1/L$:
  $$\mathbb{E}[\text{number of bit flips per chromosome}] = L \times \frac{1}{L} = 1.0$$
- The probability that a chromosome experiences **zero bit flips** is:
  $$(1 - p_m)^L = \left(1 - \frac{1}{L}\right)^L \xrightarrow{L \to \infty} \frac{1}{e} \approx 36.8\%$$
  Roughly 37% of offspring are copied with pure crossover and zero mutation, while the remaining 63% explore small local bit neighborhoods.

### 3.6 Elitism and Generational Replacement Without Wasting Evaluations
- **1-Elite Strategy**: The single best individual from the current generation is guaranteed a slot in the next generation.
- **Evaluation Rule**: The elite individual is **NEVER re-evaluated**. Its fitness value is carried forward directly.
- **Why Elitism is Crucial**: Without elitism, pure crossover and mutation can accidentally destroy your best solution. Elitism guarantees that the "Best-So-Far" curve is strictly monotonic non-increasing (it never gets worse).

---

## 4. Theoretical Foundations: Schema Theorem & Whitley (1994)

### 4.1 What on Earth is a "Schema"? (The Cookie-Cutter Analogy)
A **Schema** (plural: *schemata*) is a template or pattern that describes a subset of chromosomes matching at specific bit positions.
We use a three-letter alphabet $\{0, 1, *\}$, where $*$ means "don't care" (a wildcard).

#### Example:
Suppose chromosome length $L = 6$.
Consider the schema:
$$H = * 1 0 * * 1$$
Any chromosome that has a `1` at position 2, a `0` at position 3, and a `1` at position 6 belongs to this schema, regardless of what is in positions 1, 4, and 5:
- `0 1 0 0 0 1` matches $H$!
- `1 1 0 1 1 1` matches $H$!
- `0 0 0 0 0 1` does NOT match $H$ (position 2 is `0`, not `1`).

A schema is like a **cookie-cutter**: it groups together all solutions that share a specific set of building block features.

### 4.2 Schema Order $o(H)$ and Defining Length $\delta(H)$
Two numbers define how fragile or robust a schema is:

1. **Order $o(H)$**: The count of fixed bits (`0` or `1`).
   - For $H = * 1 0 * * 1$, the fixed bits are at positions 2, 3, 6 $\implies o(H) = 3$.
   - **Order measures vulnerability to mutation**: More fixed bits means more chances for mutation to accidentally flip one of them!
2. **Defining Length $\delta(H)$**: The distance between the *first* fixed bit and the *last* fixed bit.
   - For $H = * 1 0 * * 1$, first fixed is pos 2, last fixed is pos 6:
     $$\delta(H) = 6 - 2 = 4$$
   - **Defining length measures vulnerability to crossover**: A longer distance between outer bits means a higher chance that a random crossover cut falls between them and breaks them apart!

### 4.3 Holland's Schema Theorem Deconstructed Term-by-Term
John Holland (1975) formulated the foundational theorem of Genetic Algorithms:

$$m(H, t+1) \ge m(H, t) \cdot \frac{f(H)}{\bar{f}} \cdot \left[ 1 - p_c \frac{\delta(H)}{L-1} \right] \cdot (1 - p_m)^{o(H)}$$

Let's break down this famous equation piece by piece:

```
    m(H, t+1)     >=   m(H, t)   *   [ f(H) / f_bar ]   *   [ 1 - p_c * delta(H)/(L-1) ]   *   (1 - p_m)^o(H)
   -----------        ---------     ------------------     ------------------------------     ----------------
     Count in          Count in         SELECTION                 CROSSOVER SURVIVAL              MUTATION
    Next Gen           Curr Gen          FACTOR                   PROBABILITY                     SURVIVAL
                                     (Better than avg?           (Short defining length?          (Low order?
                                       Grows!)                    Survives cut!)                  Survives flips!)
```

1. **Selection Term $\frac{f(H)}{\bar{f}}$**: If the chromosomes matching schema $H$ have above-average fitness ($f(H) > \bar{f}$), selection allocates exponentially more copies to $H$.
2. **Crossover Survival $\left[1 - p_c \frac{\delta(H)}{L-1}\right]$**: A cut disrupts the schema only if it falls between the first and last fixed bits. Schemata with short defining length $\delta(H)$ easily survive crossover.
3. **Mutation Survival $(1 - p_m)^{o(H)}$**: For the schema to survive, none of its $o(H)$ fixed bits must be flipped by mutation. If $p_m = 5/L$ and $o(H) = 32$, $(1 - 5/160)^{32} \approx 0.36$. That means **64% of such building blocks are destroyed every generation!**

### 4.4 The Building Block Hypothesis
Holland proposed that GAs work by:
1. Evaluating small, short, low-order schemata ("building blocks").
2. Multiplying above-average building blocks via selection.
3. Gluing building blocks together via crossover to assemble higher-order, globally optimal chromosomes.

### 4.5 What Whitley (1994) Explains vs. What Schema Theory Fails to Explain
In his landmark 1994 tutorial, Darrell Whitley provided a critical, modern assessment of Schema Theory. Understanding this distinction is essential:

#### What Whitley & Schema Theory DO Explain:
- Why aggressive mutation ($p_m = 5/L$) destroys performance: the term $(1 - p_m)^{o(H)}$ shows building blocks are obliterated faster than selection can multiply them.
- Why 1-point crossover has positional bias: $\delta(H) / (L-1)$ directly proves adjacent bits survive while distant bits get split.
- Why tournament selection with elitism acts like a parallel hill-climber.

#### What Schema Theory CANNOT Explain (The Theoretical Blindspots):
1. **One-Generation Lower Bound**: The theorem is only a 1-step lower bound ($t \to t+1$). It does **not** prove convergence to the global optimum over multiple generations.
2. **Finite Population Sampling Noise**: The theorem assumes an infinite population. In a real population of $P = 100$, high-order schemata are sampled by only 1 or 2 individuals, creating massive sampling error (genetic drift).
3. **Epistasis & Deception**: On complex continuous landscapes (like Rosenbrock F5), low-order building blocks that look good independently actually lead *away* from the true global valley (deception).
4. **Population vs. Generation Trade-Off Under a Budget**: The schema theorem has no concept of a "total budget of 10,000 evaluations." It cannot predict why $P=50$ beats $P=200$.

---

## 5. Why Spatial Domain Partitioning Failed (Part B Autopsy)

In Part B, seven partitioned variants were tested across all 28 instances (5,880 runs). The result was unequivocal: **Partitioning won 0 times against the Single GA!**

```
   Part B Performance Summary:
   ------------------------------------------------------
   Single GA Baseline:         Wins: 20-26 instances
   Partitioned GA Variants:    Wins:  0 instances
   Ties (statistically equal): 2 - 8 instances
   ------------------------------------------------------
```

Why did this intuitive idea fail so completely?

### 5.1 Autopsy Reason 1: The Budget Dilution Penalty
To make the comparison fair, the total budget of 10,000 evaluations and total population of 100 individuals were divided equally among the $k$ regions:
- For $k = 2$: Each region gets only **$P = 50$** and **5,000 evaluations** (100 generations).
- For $k = 4$: Each region gets only **$P = 25$** and **2,500 evaluations** (100 generations).

A population of 25 individuals is simply too small to sustain genetic diversity. Within 15–20 generations, all 25 individuals clone the same bit patterns, allele diversity collapses to zero, and the regional GA stagnates.

### 5.2 Autopsy Reason 2: The Curse of Dimensionality & Genetic Drift
This is the most critical geometric insight:
When you split dimension $x_1$ in half in a 50-dimensional problem, you have reduced the search volume by $1/2$ along **only one axis**.
The remaining **49 dimensions ($x_2, x_3, \dots, x_{50}$) are completely unpartitioned**!
- In the single GA, you have $P = 100$ individuals exploring those 49 dimensions.
- In the $k=4$ partitioned GA, you have only $P = 25$ individuals trying to search across $49 \times 16 = 784$ unpartitioned bits.
The tiny regional population is overwhelmed by the dimensionality of the remaining variables and suffers fatal genetic drift.

### 5.3 Autopsy Reason 3: The Midpoint Boundary Trap
Most classical benchmark functions (Sphere F1, Schwefel 1.2 F3, Step F6, Rastrigin F9, Ackley F10, Griewank F11) have their global optimum at the origin:
$$x_1^* = 0, \quad x_2^* = 0, \quad \dots, \quad x_n^* = 0$$
When you split the domain $[-lo, hi]$ with a midpoint cut at $x_1 = 0$:
- The optimum lies **directly on the knife-edge boundary** between the left region $[-lo, 0]$ and the right region $[0, hi]$.
- In binary encoding, a boundary point corresponds to all zeros (`000...000`) or all ones (`111...111`).
- Offspring produced near the boundary frequently mutate or cross over outside the valid sub-interval, wasting effort or getting clamped.

Even when we tested the asymmetric 37% cut ($k=2$ c) to move the optimum into the interior of the right box, the small population size in the smaller box ($P=37$) cancelled any theoretical benefit.

### 5.4 Autopsy Reason 4: Grid Resolution vs. Population Starvation
Variant (a) used 16 bits inside each sub-region (which gives a grid resolution twice as fine as the single GA).
Variant (b) used 15 bits inside each sub-region (matching the single GA's resolution).
When we statistically compared Variant (a) vs. Variant (b):
Across all 56 comparisons, **not a single difference was statistically significant** (all $p > 0.65$).
This proves that the failure of partitioning was caused by **population starvation and budget dilution**, not by grid resolution!

---

## 6. Statistical Rigor: Separating Scientific Signal from Stochastic Noise

### 6.1 Why a Single Run is Scientifically Meaningless
Because Genetic Algorithms make heavy use of pseudo-random numbers (random initial population, random tournament pairings, random crossover cuts, random bit flips):
- A single run could get extraordinarily lucky and land near the optimum in 500 evaluations.
- Another run with the exact same settings might get stuck in an unfortunate ditch.
Claiming that "Algorithm A is better than Algorithm B" based on 1 or 2 runs is scientifically invalid. In our project, every experiment was repeated **$N = 30$ independent times**.

### 6.2 Why We Report Median and IQR Instead of Mean and Std
In optimization, final costs are frequently **heavily skewed** and non-normally distributed:
- 28 runs might reach a cost of $0.001$.
- 2 runs might get trapped in a high local peak with cost $5,000.0$.
If you calculate the Mean, it will be around $333.3$, which completely misrepresents the typical behavior of the algorithm!
- **Median ($Q_2$, 50th percentile)**: The true middle value; completely immune to extreme outliers.
- **Interquartile Range ($\text{IQR} = Q_3 - Q_1$)**: The spread of the middle 50% of runs; measures reliability without distortion from flukes.

### 6.3 Mann-Whitney U Test (Wilcoxon Rank-Sum)
To prove whether Algorithm A is genuinely superior to Algorithm B, we use the non-parametric **Mann-Whitney U Test**:
1. Pool all 30 runs of A and 30 runs of B together (60 runs total).
2. Rank all 60 runs from 1 (best) to 60 (worst).
3. Sum the ranks for Algorithm A ($R_1$) and Algorithm B ($R_2$).
4. If the ranks of A are consistently lower than B, the test calculates a $p$-value.
5. If $p < 0.05$, we reject the null hypothesis and declare a statistically significant difference.

### 6.4 The Multiple Comparison Fallacy & Holm-Bonferroni Correction
In Part A, we tested 6 parameter variations against the baseline across 28 instances. That is $6 \times 28 = 168$ statistical hypothesis tests!
If you run 168 tests at confidence level $\alpha = 0.05$, you are virtually guaranteed to get several false positives purely by chance ($1 - (0.95)^{168} \approx 99.98\%$).
To prevent false claims of discovery, we applied the **Holm-Bonferroni Step-Down Correction**:
1. Sort all $m$ unadjusted $p$-values from smallest to largest: $p_{(1)} \le p_{(2)} \le \dots \le p_{(m)}$.
2. Compare each $p_{(i)}$ to the stricter threshold:
$$\alpha_i = \frac{\alpha}{m - i + 1}$$
3. As soon as a $p$-value fails this test, stop: that test and all remaining tests are declared non-significant.
This ensures that the overall family-wise error rate across the entire study is strictly controlled below $5\%$.

---

## 7. Visual Benchmark Landscape Taxonomy

### 7.1 The 10 Test Functions: Modality, Separability, and Pitfalls

```
   Sphere (F1): Smooth Bowl          Rastrigin (F9): Egg-Crate          Ackley (F10): Flat Rim + Hole
         \       /                         \/\/\/\/\/\                         -----------------
          \     /                          | | | | | |                         \               /
           \___/                           \/\/\/\/\/\                          \______o______/
```

1. **Sphere (F1)**: Unimodal and separable. A perfectly smooth parabolic bowl. Used as the gold standard to measure raw convergence speed.
2. **Schwefel 1.2 (F3)**: Unimodal but non-separable. Uses cumulative sums $\sum_{i=1}^k x_i$. Changing $x_1$ shifts the entire landscape for all subsequent variables. Strong epistasis.
3. **Rosenbrock (F5)**: The infamous "banana valley." Has a very flat, curved parabolic trough. Finding the valley is easy; navigating along the curved floor to the minimum at $(1, 1, \dots, 1)$ is notoriously difficult for GAs.
4. **Step (F6)**: Made of flat staircases with round-down brackets $\lfloor x_i + 0.5 \rfloor$. The gradient is zero almost everywhere. Tests whether an algorithm can traverse flat plateaus.
5. **Schwefel 2.26 (F8)**: Highly multimodal with its global optimum located far out near the domain corner at $x_i^* \approx 420.97$. Contains deceptive secondary peaks that lure algorithms away from the boundary.
6. **Rastrigin (F9)**: Highly multimodal and separable. Formed by adding a cosine wave to a parabola. Creates a regular grid of thousands of local minima. Tests whether crossover can jump across ridges.
7. **Ackley (F10)**: Non-separable and multimodal. Characterized by a nearly flat outer plain surrounding a steep central funnel. GAs wander on the outer plain until they stumble into the funnel.
8. **Griewank (F11)**: Has a product of cosines $\prod \cos(x_i / \sqrt{i})$. Counter-intuitively, Griewank becomes *easier* in high dimensions because the product term attenuates rapidly.
9. **Generalized Penalized 1 (F12)**: Multimodal with steep penalty functions outside the $[-10, 10]$ box. Tests boundary compliance.
10. **Six-Hump Camel (F16)**: Evaluated exclusively in $n = 2$ dimensions. Contains 6 local valleys, 2 of which are symmetric global minima ($f^* = -1.0316$). Our GA solved this with 100% success rate.

### 7.2 Benchmark Comparison Table

| ID | Function Name | Domain | Type | Modality | Separability | $x^*$ (Location) | $f^*$ (Minimum) |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **F1** | Sphere | $[-5.12, 5.12]^n$ | Continuous | Unimodal | Separable | $[0, \dots, 0]$ | $0.0$ |
| **F3** | Schwefel 1.2 | $[-100, 100]^n$ | Continuous | Unimodal | Non-separable | $[0, \dots, 0]$ | $0.0$ |
| **F5** | Rosenbrock | $[-30, 30]^n$ | Continuous | Valley | Non-separable | $[1, \dots, 1]$ | $0.0$ |
| **F6** | Step | $[-100, 100]^n$ | Discontinuous | Plateaus | Separable | $[-0.5, 0.5)^n$ | $0.0$ |
| **F8** | Schwefel 2.26 | $[-500, 500]^n$ | Continuous | Multimodal | Separable | $[420.97]^n$ | $-418.9829n$ |
| **F9** | Rastrigin | $[-5.12, 5.12]^n$ | Continuous | Multimodal | Separable | $[0, \dots, 0]$ | $0.0$ |
| **F10**| Ackley | $[-32, 32]^n$ | Continuous | Multimodal | Non-separable | $[0, \dots, 0]$ | $0.0$ |
| **F11**| Griewank | $[-600, 600]^n$ | Continuous | Multimodal | Non-separable | $[0, \dots, 0]$ | $0.0$ |
| **F12**| Penalized 1 | $[-50, 50]^n$ | Continuous | Multimodal | Non-separable | $[-1, \dots, -1]$ | $0.0$ |
| **F16**| Six-Hump Camel | $[-5, 5]^2$ | Continuous | Multimodal | Non-separable | $(\pm 0.0898, \mp 0.7126)$ | $-1.0316$ |

---

## 8. Master Oral Exam & Defense Cheatsheet (15 High-Yield Q&As)

These 15 questions cover the most common concepts tested in course exams and project defenses:

#### Q1: Why did $P=50$ perform better than $P=200$ under a fixed budget?
**Answer**: Because the total budget was capped at 10,000 evaluations. With 1-elitism, $P=50$ performs 49 evaluations per generation, yielding $\approx 200$ generations of iterative refinement. In contrast, $P=200$ performs 199 evaluations per generation, yielding only $\approx 50$ generations. Optimization on continuous landscapes requires sequential generational steps to descend basins; $P=200$ starved for generations.

#### Q2: What is the optimal mutation rate and why?
**Answer**: $p_m = 1/L$, where $L$ is total chromosome length. This guarantees an expected value of exactly 1 bit flip per chromosome per generation ($\mathbb{E} = 1.0$). At $0.1/L$, alleles freeze and diversity dies. At $5/L$, on average 5 bits flip every generation, destroying good building blocks and reducing the GA to a random walk.

#### Q3: Why is tournament selection preferred over roulette wheel selection?
**Answer**: Tournament selection only compares relative ranks ($f(a) < f(b)$). It requires zero fitness scaling or inversion for minimization problems, is invariant to monotonic transformations, avoids premature convergence caused by "super-individuals," and runs in $O(1)$ time.

#### Q4: What does tournament size $k=2$ correspond to in linear ranking?
**Answer**: Darrell Whitley (1994, Section 10.1) proved that tournament selection of size $k=2$ with replacement is mathematically identical in expectation to Linear Ranking Selection with maximum selective bias $\eta^+ = 2.0$.

#### Q5: Why did Spatial Domain Partitioning fail to win a single benchmark?
**Answer**: Three reasons: 
1) Dividing the budget and population by $k$ caused severe population starvation ($P=25$ or $50$);
2) Splitting only $x_1$ reduced domain volume along 1 dimension, leaving the remaining $n-1$ dimensions full-sized while leaving the starved population vulnerable to fatal genetic drift;
3) Centered optima fell directly on the partition cut boundary.

#### Q6: What is the difference between Schema Order and Defining Length?
**Answer**: Order $o(H)$ is the number of fixed bit positions (`0` or `1`) and governs vulnerability to mutation disruption via $(1 - p_m)^{o(H)}$. Defining Length $\delta(H)$ is the distance between the first and last fixed bit positions and governs vulnerability to crossover disruption via $\delta(H)/(L-1)$.

#### Q7: What is positional bias in 1-point crossover?
**Answer**: Bits located far apart on the chromosome have a high probability of being separated by a cut ($\approx 100\%$), whereas bits located adjacent to each other have a very low probability of separation ($\approx 1/(L-1)$).

#### Q8: Does the Schema Theorem prove that GAs will converge to the global optimum?
**Answer**: No! As Darrell Whitley emphasized, the Schema Theorem is only an expected lower bound across a single generation ($t \to t+1$). It does not predict long-term multi-generation convergence and assumes infinite population size.

#### Q9: What is a Hamming Cliff?
**Answer**: When two numerically adjacent integers have binary encodings that differ in many bit positions (e.g., $7 =$ `0111` and $8 =$ `1000` differ in all 4 bits). A single bit-flip mutation cannot transition between them directly.

#### Q10: Why must the elite individual NOT be re-evaluated in the next generation?
**Answer**: Because the objective function is deterministic. Re-evaluating the elite gives the exact same fitness score and wastes one valuable evaluation from the strict 10,000 budget.

#### Q11: What is the grid resolution of 16-bit binary encoding on $[-5.12, 5.12]$?
**Answer**: $\Delta x = \frac{10.24}{2^{16} - 1} = \frac{10.24}{65535} \approx 1.56 \times 10^{-4}$.

#### Q12: Why report Median and IQR instead of Mean and Standard Deviation?
**Answer**: Optimization runs on multimodal functions produce non-normal, heavily skewed results where a few trapped runs act as extreme outliers. Median and IQR accurately reflect central tendency and dispersion without outlier distortion.

#### Q13: What does the Holm-Bonferroni correction do?
**Answer**: It controls the Family-Wise Error Rate (FWER) across multiple statistical hypothesis tests. It sorts $p$-values in ascending order and tests each against an increasingly strict threshold $\alpha / (m - i + 1)$, preventing false positive discoveries.

#### Q14: What is the difference between separable and non-separable functions?
**Answer**: In a separable function (like Sphere or Rastrigin), each variable $x_i$ can be optimized independently of all other variables. In a non-separable function (like Schwefel 1.2 or Rosenbrock), variables interact non-linearly (epistasis), making them much harder for 1-point crossover.

#### Q15: What is the primary limitation of the OFAT (One-Factor-At-A-Time) method?
**Answer**: OFAT varies one parameter while holding all others fixed. It is mathematically blind to parameter interactions (e.g., whether high mutation works well only when combined with high crossover or large population).

---

## 9. Persian Comprehensive Summary (خلاصه جامع و راهنمای مفاهیم به زبان فارسی)

### 9.1 مفاهیم پایه به زبان ساده
الگوریتم ژنتیک یک روش جستجوی هوشمند و تصادفی است که از تکامل طبیعی و نظریه بقای اصلح داروین الهام گرفته است. در این روش:
- هر پاسخ مسئله مانند یک **موجود زنده (کروموزوم)** با رشته‌ای از صفر و یک‌ها کدگذاری می‌شود.
- گروهی از این پاسخ‌ها یک **جمعیت (Population)** را تشکیل می‌دهند.
- با استفاده از **عملگر انتخاب تورنمنتی**، پاسخ‌های باکیفیت‌تر شانس بیشتری برای والد شدن پیدا می‌کنند.
- عملگر **تقاطع (Crossover)** ویژگی‌های دو والد برتر را با هم ترکیب می‌کند تا فرزندان جدید بسازد.
- عملگر **جهش (Mutation)** با تغییر تصادفی برخی بیت‌ها، مانع از انجماد تنوع ژنتیکی می‌شود.
- راهبرد **نخبه‌گرایی (Elitism)** تضمین می‌کند که بهترین پاسخ کشف‌شده هرگز در اثر جهش یا تقاطع تصادفی از دست نرود.

### 9.2 یافته‌های اصلی پروژه در یک نگاه
1. **پیروزی چشمگیر جمعیت کوچک ($P=50$) در برابر جمعیت بزرگ ($P=200$)**:
   تحت سقف بودجه ثابت ۱۰،۰۰۰ ارزیابی، اندازه جمعیت تعیین‌کننده مستقیم تعداد نسل‌هاست ($G \approx 10000/P$). جمعیت ۵۰ نفره توانست ۲۰۰ نسل متوالی پالایش محلی را تجربه کند، در حالی که جمعیت ۲۰۰ نفره تنها پس از ۵۰ نسل متوقف شد. این عامل باعث شد $P=50$ در **۲۲ تابع از ۲۸ نمونه** پیروز قطعی میدان شود.
2. **نقطه تعادل طلایی نرخ جهش ($p_m = 1/L$)**:
   نرخ جهش استاندارد (متوسط ۱ بیت جهش در هر فرد) بهترین تعادل را میان کاوش و بهره‌برداری برقرار می‌کند. کاهش جهش به $0.1/L$ باعث قفل شدن الگوریتم در بهینه‌های محلی شد و افزایش آن به $5/L$ راه‌حل‌های خوب را به کلی متلاشی کرد.
3. **شکست قاطع افرازبندی مکانی فضا (Part B)**:
   تقسیم دامنه به زیرناحیه‌ها در هیچ‌یک از ۲۸ نمونه نتوانست بر الگوریتم ژنتیک یکپارچه غلبه کند (۰ برد). دلیل این پدیده:
   - رقیق شدن بودجه و جمعیت در هر زیرناحیه ($P=25$ و ۲،۵۰۰ ارزیابی)؛
   - افراز تنها بر روی یک بعد ($x_1$) در حالی که ۴۹ بعد دیگر با دامنه کامل باقی مانده و جمعیت ۲۵ نفره دچار رانش ژنتیکی شدید شد؛
   - قرار گرفتن نقطه بهینه توابع متقارن دقیقاً بر روی خط برش مرزی.

### 9.3 واژه‌نامه تخصصی انگلیسی به فارسی

| واژه انگلیسی | معادل دقیق فارسی | مفهوم و کاربرد در پروژه |
|:---|:---|:---|
| **Binary GA (BGA)** | الگوریتم ژنتیک باینری | الگوریتمی که در آن متغیرها با رشته‌های صفر و یک نمایش داده می‌شوند. |
| **Chromosome / Genotype**| کروموزوم / ژنوتیپ | رشته بیتی نماینده راه‌حل (طول $L = 16n$). |
| **Phenotype** | فنوتیپ | مقادیر حقیقی رمزگشایی‌شده متغیرها در فضای پیوسته ($x_1, \dots, x_n$). |
| **Allele** | الل (حالت ژن) | مقدار مشخص یک ژن که در باینری برابر ۰ یا ۱ است. |
| **Hamming Cliff** | پرتگاه همینگ | حالتی که دو عدد متوالی در باینری در چندین بیت با هم تفاوت دارند. |
| **Tournament Selection** | انتخاب تورنمنتی | رقابت تصادفی $k$ فرد و انتخاب فرد با برازش بهتر (بدون نیاز به وارون‌سازی). |
| **One-Point Crossover** | تقاطع تک‌نقطه‌ای | برش تصادفی کروموزوم در یک نقطه و جابجایی دنباله‌ها میان دو والد. |
| **Bit-Flip Mutation** | جهش وارونگی بیت | تغییر مقدار هر بیت با احتمال مستقل $p_m = 1/L$. |
| **Elitism** | نخبه‌گرایی | انتقال مستقیم بهترین پاسخ تاریخچه بدون ارزیابی مجدد به نسل بعد. |
| **Schema Theorem** | قضیه اسکیما (هالند) | نامساوی ریاضی برای تخمین رشد حضور الگوهای ژنتیکی مرتبه پایین و طول کوتاه. |
| **Defining Length $\delta(H)$**| طول تعریف اسکیما | فاصله میان اولین و آخرین بیت ثابت در یک اسکیما. |
| **Order $o(H)$** | مرتبه اسکیما | تعداد کل بیت‌های ثابت (غیر ستاره) در اسکیما. |
| **Spatial Partitioning** | افرازبندی مکانی | تقسیم فضای جستجو به زیربخش‌های هندسی مجزا و اجرای مستقل GA. |
| **Budget Accounting** | انضباط بودجه ارزیابی | شمارش دقیق ۱۰،۰۰۰ فراخوانی تابع هدف و توقف بیدرنگ پس از تکمیل بودجه. |
| **Mann-Whitney U Test** | آزمون من-ویتنی | آزمون آماری ناپارامتری برای مقایسه رتبه‌ای نتایج ۳۰ تکرار مستقل. |
| **Holm-Bonferroni** | تعدیل هولم-بونفرونی | الگوریتم گام‌به‌گام برای کنترل خطای کشف کاذب در مقایسه‌های همزمان. |

---

*This study guide is part of the official deliverables for ECSI Project 1, Department of Computer Engineering, Ferdowsi University of Mashhad (FUM).*
