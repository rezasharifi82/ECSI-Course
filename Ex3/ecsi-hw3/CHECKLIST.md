# HW3 Checklist — Mohammadreza Sharifi (4051342253)

- [x] Phase 0: folders ecsi-hw3/ + report/; deps import OK (venv /tmp/opencode/hw3venv)
- [x] Phase 1: benchmarks.py verbatim from HW1 (+1 line noted); 28 instances exposed, F16 n=2 only
- [x] Phase 2: operators.py; sampler 200k eta=5: frac<1=0.5017, P(beta>2)=0.00793
- [x] Phase 3: ga.py binary (HW1-exact) + real SBX/PM; exact 10000 budget; F1n10 binary median == HW1 exactly
- [x] Phase 4: experiments.py --smoke exit 0; 4 studies write CSVs+npz (flat)
- [x] Phase 5: full run exit 0 (370.7s); summary 56 rows, significance 28 rows; binary vs HW1: 28/28 ratio 1.0
- [x] Phase 6: plots.py -> 4 figures pdf+png in report/
- [x] Phase 7: make_tables.py -> 4 table_*.tex in report/
- [x] Phase 8: report/main.tex on HW1 Ex1 template (full FUM titlepage: "Third Project" + Student Number 4051342253); NO Introduction, NO References (inline citations); simple Conclusion added; plain first-person prose (I/my), equations removed; main.pdf 7 pages incl. titlepage, all pages inspected; banned-phrase + we/our grep 0 hits
- [x] Phase 9: notebook 12 code cells, 0 markdown, executed: 0 errors, 5 figures
- [x] Phase 10: README.md written; delivered/ restructured per user correction: executed MohammadrezaSharifi.ipynb + main.pdf at top level; all TeX (main.tex, table_*.tex, 4 figure pdfs, fum_logo.png) in delivered/latex material/; no markdown in delivered/; latex material compiles standalone (6pp)
- [x] Phase 11: rerun reproduces all 5 CSVs bit-for-bit (md5sum -c all OK); verdicts real 19 / binary 4 / n.s. 5; CHECKLIST+WORKLOG complete

## Final summary (key numbers only)
- Verdicts: real 19, binary 4 (F1n10, F6n10, F11n10, F16), n.s. 5
- Real ahead at 3000 evals: 23/28
- F12 n=50: 3.64e5 -> 123; F5 n=50: 4.15e6 -> 1.80e5; F1 n=50: 6058 -> 632
- F16 8-bit median == grid optimum -1.030099 (all 30 runs)
- Beta sampler: frac<1=0.5008, P>2=0.00756 (200k draws)
- Validation vs HW1 baseline: 28/28 medians identical (ratio 1.0)
- Report: 6 pages incl. HW1-style titlepage, no Conclusion/References; notebook: 12 cells, 0 errors, 5 figures
- delivered/: MohammadrezaSharifi.ipynb + main.pdf (top level); latex material/ = main.tex + 4 table_*.tex + 4 figure pdfs + fum_logo.png
