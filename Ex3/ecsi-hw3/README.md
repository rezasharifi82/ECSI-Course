# ECSI Homework 3 — Real-Coded GA (SBX) vs the HW1 Binary GA

Mohammadreza Sharifi, 4051342253. Ferdowsi University of Mashhad, ECSI course.

A real-coded GA (simulated binary crossover + polynomial mutation, Deb & Agrawal 1995)
is compared against the HW1 binary GA (16 bits/variable) on the same 28 instances,
30 paired-seed runs each, exactly 10,000 evaluations per run.

## How to run

```bash
pip install -r ../Ex1/ecsi-hw1/requirements.txt
python experiments.py --smoke   # 2 runs, prints only
python experiments.py           # four studies -> CSVs + npz (flat, this folder)
python plots.py                 # figures into report/
python make_tables.py           # LaTeX tables into report/
jupyter nbconvert --to notebook --execute --inplace MohammadrezaSharifi.ipynb
cd report && pdflatex main.tex && pdflatex main.tex
```

## Headline results (from summary.csv / significance.csv)

- Real wins 19/28 instances significantly, binary wins 4, 5 not significant (Holm, alpha=0.05).
- All binary wins are at n=10 (F1, F6, F11) plus F16; real takes 17 of 18 at n=30/50 (F3 n.s.).
- Largest margins: F12 n=50 median 3.64e5 (binary) -> 123 (real); F5 n=50 4.15e6 -> 1.80e5.
- Speed: real median already smaller at 3,000 evaluations on 23/28 instances.
- Selection beats representation at n=10: uniform selection costs 6-28x, representation <1.4x.
- Precision wall: F16 at 8 bits pins the binary median exactly at the grid optimum -1.030099.

## Validation

The binary GA reproduces the HW1 published baseline medians exactly (28/28, ratio 1.0)
under the paired-seed protocol (master seed 20261120, spawn(840), index i*30+r).
Rerunning experiments.py reproduces the CSVs bit-for-bit (see WORKLOG.md).
