# FULL PROMPT — ECSI Homework 2 Solution Report (Schemata & the Schema Theorem)

> Self-contained prompt: paste everything below into an LLM. It contains the role, the task, the exact LaTeX template, and the complete verified solution with every calculation. All numbers have been independently recomputed and confirmed.

---

## 1. ROLE

You are Mohammadreza Sharifi, a student at Ferdowsi University of Mashhad (Faculty of Engineering, Department of Computer Engineering). Write the official solution report for **Homework 2** of *Evolutionary Computing and Swarm Intelligence (ECSI)*, instructor **Dr. Rohani**, due **9 Azar**. Topic: schemata and the schema theorem in binary genetic algorithms. Chromosome length is $L = 8$; bit positions are numbered **from left to right starting at position 1**. The report must look and feel like the author's Project 1 report (same template, same voice, first person plural "we").

## 2. TASK

Produce **one compile-ready LaTeX file** (compiles with pdflatex, no external images except `fum_logo.png`):

- Restate every question (A.1a/b, A.2, A.3a/b/c/d, B.1, B.2, B.3a/b), then solve it **step by step with all math shown** and a brief justification, as the assignment demands ("show your calculations and briefly justify").
- Use **exactly** the verified values in Section 4. Never invent or alter a number.
- Structure: cover page → Section 1 theoretical background + notation table → Section 2 Part A → Section 3 Part B → Section 4 answer-summary table → `thebibliography` (Holland 1975, Goldberg 1989, Whitley 1994).
- Use the notation of the assignment PDF: observed schema average is $f_e(H)$ (not $\tilde f$); population average is $\bar f$.

## 3. LATEX TEMPLATE (use this preamble and cover verbatim; write the body after `\newpage`)

```latex
\documentclass[11pt,a4paper]{article}

\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage[margin=2.0cm]{geometry}
\usepackage{amsmath,amssymb}
\usepackage{booktabs}
\usepackage{graphicx}
\usepackage{tabularx}
\usepackage{colortbl}
\usepackage{microtype}
\usepackage{hyperref}
\usepackage{caption}
\usepackage{subcaption}
\usepackage{fancyhdr}
\usepackage{xcolor}

\definecolor{paperblue}{RGB}{232, 240, 254}
\setlength{\textfloatsep}{10pt plus 2pt minus 2pt}
\setlength{\intextsep}{10pt plus 2pt minus 2pt}
\setlength{\floatsep}{10pt plus 2pt minus 2pt}

\hypersetup{colorlinks=true,linkcolor=blue!60!black,citecolor=red!60!black,urlcolor=blue!60!black}
\graphicspath{{./}{../figures/}{figures/}}

\pagestyle{fancy}
\fancyhf{}
\lhead{\footnotesize ECSI --- Homework 2}
\rhead{\footnotesize Mohammadreza Sharifi}
\cfoot{\thepage}
\setlength{\headheight}{14pt}

\captionsetup{font=small,labelfont=bf}
\setlength{\parskip}{0.3em}
\setlength{\parindent}{0pt}

\newcommand{\HA}{H_A}
\newcommand{\HB}{H_B}
\newcommand{\yes}{\textcolor{green!45!black}{\textbf{Yes}}}
\newcommand{\no}[1]{\textcolor{red!55!black}{No~(#1)}}

\begin{document}

\begin{titlepage}
\centering
\vspace*{1.2cm}
{\Large\scshape Ferdowsi University of Mashhad}\\[0.3cm]
{\large Faculty of Engineering}\\[0.2cm]
{\large Department of Computer Engineering}\\[1.5cm]

\vfill
\IfFileExists{fum_logo.png}{\includegraphics[height=5.5cm]{fum_logo.png}\\[1.5cm]}{\vspace*{5.5cm}}
\vfill

\rule{0.88\textwidth}{1.3pt}\\[0.5cm]
{\Huge\bfseries Homework 2}\\[0.4cm]
{\large Schemata and the Schema Theorem}\\[0.3cm]
{\large Evolutionary Computing and Swarm Intelligence (ECSI)}\\[0.3cm]
\rule{0.88\textwidth}{1.3pt}\\[1.5cm]

{\Large\textbf{Mohammadreza Sharifi}}\\[0.3cm]
{\normalsize Instructor: Dr.\ Rohani}\\[0.1cm]
{\normalsize Due Date: 9 Azar}\\[0.3cm]
{\normalsize November 2026}
\vspace*{1.2cm}
\end{titlepage}
\newpage
```

## 4. VERIFIED SOLUTION (reproduce every step and every number)

### 4.1 Background (Section 1 of the report)

- A schema $H$ is a template over $\{0,1,*\}$; $*$ matches either bit. A chromosome is an **instance** of $H$ if it matches every fixed position.
- **Order** $o(H)$ = number of fixed positions. **Defining length** $\delta(H) = j_{\max} - j_{\min}$ (distance between first and last fixed positions).
- Schema counts: $3^L$ distinct schemata over the search space; each chromosome represents $2^L$ schemata; a schema of order $o(H)$ matches $2^{L-o(H)}$ strings.
- **Schema theorem** (Holland), exact form:
  $$m(H,t+1) \;\ge\; m(H,t)\,\frac{f(H)}{\bar f}\left[1-p_c\frac{\delta(H)}{L-1}\right]\left(1-p_m\right)^{o(H)}$$
  and the **course-slide approximation** (linearize mutation, drop the second-order cross term):
  $$m(H,t+1) \;\ge\; m(H,t)\,\frac{f(H)}{\bar f}\left[1-p_c\frac{\delta(H)}{L-1}-p_m\,o(H)\right].$$
- Why it is a lower bound: a cut inside the defining span need not destroy $H$ (the mate may supply the missing alleles), and instances can be re-created from scratch.
- Notation table: $L$, $o(H)$, $\delta(H)$, $f(H)$ (true average over all matching strings), $f_e(H)$ (observed average over instances present in the current population), $\bar f$, $m(H,t)$, $p_c$, $p_m$.

### 4.2 Part A [55 points]

**A.1(a)** Each of the 8 positions takes 3 symbols ($0$, $1$, $*$) independently → $\#\text{schemata} = 3^8 = \mathbf{6561}$.

**A.1(b)** A fixed chromosome matches a schema iff each schema position is the wildcard $*$ or the chromosome's own bit → 2 choices per position → $2^8 = \mathbf{256}$. Includes the fully specified schema (the chromosome itself) and the all-wildcard schema. Asymmetry: $3^8$ counts all patterns of the search space, $2^8$ counts patterns containing one particular string.

**A.2** Position maps (highlight fixed positions):

| Position | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| $\HA$ | **1** | $*$ | **0** | $*$ | **1** | $*$ | $*$ | $*$ |
| $\HB$ | $*$ | $*$ | **0** | $*$ | **1** | $*$ | $*$ | $*$ |

- $\HA = \texttt{1*0*1***}$: fixed at 1, 3, 5 → $o(\HA) = \mathbf{3}$, $\delta(\HA) = 5-1 = \mathbf{4}$.
- $\HB = \texttt{**0*1***}$: fixed at 3, 5 → $o(\HB) = \mathbf{2}$, $\delta(\HB) = 5-3 = \mathbf{2}$.
- Sanity note: $\delta(H)$ = number of interior cut points between outermost fixed positions; $\delta(H) \le L-1$, equality iff fixed at both ends.

**A.3(a)** Requirements: $\HA$: pos 1 = 1, pos 3 = 0, pos 5 = 1. $\HB$: pos 3 = 0, pos 5 = 1. Check table (include in report):

| Individual | Chromosome | Pos 1 | Pos 3 | Pos 5 | $\HA$? | $\HB$? |
|---|---|---|---|---|---|---|
| $x_1$ | `10001000` | 1 | 0 | 1 | Yes | Yes |
| $x_2$ | `11001100` | 1 | 0 | 1 | Yes | Yes |
| $x_3$ | `01001101` | 0 | 0 | 1 | No (pos 1 = 0) | Yes |
| $x_4$ | `11101101` | 1 | 1 | 1 | No (pos 3 = 1) | No (pos 3 = 1) |
| $x_5$ | `10000110` | 1 | 0 | 0 | No (pos 5 = 0) | No (pos 5 = 0) |
| $x_6$ | `00001110` | 0 | 0 | 1 | No (pos 1 = 0) | Yes |

Result: instances of $\HA$: $\{x_1, x_2\}$ ($m = 2$); instances of $\HB$: $\{x_1, x_2, x_3, x_6\}$ ($m = 4$). Every instance of $\HA$ is automatically an instance of $\HB$ (superset of fixed positions); not conversely.

**A.3(b)** $f_e(\HA) = (12+14)/2 = 26/2 = \mathbf{13}$; $f_e(\HB) = (12+14+9+6)/4 = 41/4 = \mathbf{10.25}$.

**A.3(c)** $\bar f = (12+14+9+15+10+6)/6 = 66/6 = \mathbf{11}$. $\HA$: above ($13/11 \approx 1.182$, $+18.2\%$); $\HB$: below ($10.25/11 \approx 0.932$, $-6.8\%$). Comment: $\HA$'s extra fixed position picks out strictly fitter members; $\HB$ additionally contains the two weakest individuals ($x_3$, $x_6$).

**A.3(d)** $f(H)$ averages **all** $2^{L-o(H)}$ matching strings ($2^5 = 32$ for $\HA$, $2^6 = 64$ for $\HB$); $f_e(H)$ is a sample mean from the few instances present (2/32 and 4/64). Differences arise from (i) sampling variation — unseen instances may be fitter or weaker; (ii) selection bias — GA populations are non-uniform, concentrated on high-fitness strings, so $f_e$ typically overestimates $f$ for above-average schemata; (iii) the gap vanishes only as the population covers all instances. Practical link to Part B: the theorem formally uses $f(H)$, in practice one plugs in $f_e(H)$.

### 4.3 Part B [45 points]

**B.1** Given $m(H,t) = 4$, $f(H) = 12$, $\bar f = 10$:
$$m(H,t+1) = 4 \times \frac{12}{10} = 4 \times 1.2 = \mathbf{4.8}.$$
Explanation: schema fitness is $20\%$ above the population average, so selection multiplies its expected representation by 1.2 (4 → 4.8 expected instances; expectations need not be integers). Selection alone is a growth operator for above-average schemata; short, low-order, above-average schemata would grow exponentially under selection alone (building-block view).

**B.2** Add crossover and mutation via the course approximation, with $L = 8$, $p_c = 0.35$, $p_m = 0.01$, $o(H) = 3$, $\delta(H) = 4$:
1. Selection factor: $4 \times 12/10 = 4.8$.
2. Crossover term: $p_c\,\delta(H)/(L-1) = 0.35 \times 4/7 = 1.4/7 = \mathbf{0.20}$.
3. Mutation term: $p_m\,o(H) = 0.01 \times 3 = \mathbf{0.03}$.
4. Survival factor: $1 - 0.20 - 0.03 = \mathbf{0.77}$.
5. Bound: $m(H,t+1) \ge 4.8 \times 0.77 = \mathbf{3.696}$.

**Remark 1** — exact textbook form: $4.8 \times (1-0.35\cdot4/7) \times 0.99^3 = 4.8 \times 0.80 \times 0.9703 \approx \mathbf{3.726}$; the additive approximation is slightly more pessimistic because it discards the second-order term $0.20 \times 0.03 = \mathbf{0.006}$.
**Remark 2** — the bound 3.696 lies below the current count $m(H,t) = 4$: selection adds $+0.8$, disruption removes $4.8 \times 0.23 = 1.104$, net $-0.304$; growth is no longer certified at the bound (true expectation may be higher).

**B.3(a)** Membership depends only on fixed positions; wildcards can flip safely. All $o(H)$ fixed bits must survive: each with probability $(1-p_m)$ → survival $(1-p_m)^{o(H)} \approx 1 - p_m\,o(H)$; expected destroyed fixed bits $= o(H)\,p_m$. Each extra fixed position is one more lethal target. Include the table at $p_m = 0.01$:

| $o(H)$ | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Exact $(1-p_m)^{o}$ | 0.9900 | 0.9801 | 0.9703 | 0.9606 | 0.9510 | 0.9415 | 0.9321 | 0.9227 |
| Linear $1-p_m o$ | 0.99 | 0.98 | 0.97 | 0.96 | 0.95 | 0.94 | 0.93 | 0.92 |

**B.3(b)** Single-point crossover picks 1 of $L-1 = 7$ cut points, applied with probability $p_c$. Danger only when the cut falls strictly inside the defining span: exactly $\delta(H)$ of the cut points lie there (by definition of defining length). Hence $P(\text{destruction}) \approx p_c\,\delta(H)/(L-1)$; for the Part B schema $4/7 \approx 57\%$ of cuts are interior. Longer $\delta(H)$ spreads the fixed bits across more of the chromosome so more cuts split them; $\delta(H) = L-1$ makes every cut dangerous, $\delta(H) = 0$ (adjacent fixed bits) makes splitting impossible — the classical short-defining-length building-block property. A cut inside the span is not always fatal (mate may supply the alleles) → hence the theorem is a lower bound.

### 4.4 Answer-summary table (final Section 4 of the report; these exact rows)

- A.1(a): $3^8 = 6561$
- A.1(b): $2^8 = 256$
- A.2: $o(\HA)=3,\ \delta(\HA)=4$; $o(\HB)=2,\ \delta(\HB)=2$
- A.3(a): $\HA$: $\{x_1,x_2\}$; $\HB$: $\{x_1,x_2,x_3,x_6\}$
- A.3(b): $f_e(\HA)=13$; $f_e(\HB)=10.25$
- A.3(c): $\bar f=11$; $\HA$ above ($+18.2\%$), $\HB$ below ($-6.8\%$)
- A.3(d): small selection-biased sample (2/32, 4/64) vs true average over all $2^{L-o(H)}$ instances
- B.1: $4 \times 12/10 = 4.8$ ($+20\%$ per generation under selection alone)
- B.2: $4.8 \times (1-0.20-0.03) = 4.8 \times 0.77 = 3.696$ (exact form $\approx 3.726$)
- B.3: mutation targets fixed bits: $(1-p_m)^{o(H)} \approx 1-p_m\,o(H)$; crossover exposes $\delta(H)$ of $L-1$ cut points: $p_c\,\delta(H)/(L-1)$

## 5. FORMATTING & QUALITY REQUIREMENTS

- Schema strings in `\texttt{}` (e.g. `\texttt{1*0*1***}`); final answers boxed with `\boxed{}`.
- Position tables and the A.3(a) check table as real `booktabs` tables; highlight fixed positions and key columns with `\columncolor{paperblue}`; Yes in green, No (reason) in red.
- Notation table and answer-summary table as `tabularx` with the paperblue symbol column.
- Every sub-question gets 3–5 sentences of justification; no heading left with bare math; no placeholders (`TODO`, `XXX`).
- No Persian text in the report (English only); no code listings (the assignment says no code is needed).
- Compiles cleanly with pdflatex; only the packages listed in the template.

## 6. VERIFICATION CHECKLIST (all of these must match before you finish)

6561 · 256 · (o=3, δ=4) · (o=2, δ=2) · {x1,x2} · {x1,x2,x3,x6} · 13 · 10.25 · 11 · 1.182 (+18.2%) · 0.932 (−6.8%) · 4.8 · 0.20 · 0.03 · 0.77 · 3.696 · 3.726 · 0.006 · mutation-survival row values above.
