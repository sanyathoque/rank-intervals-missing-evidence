# Which missing evidence matters?

Rank intervals and targeted evidence gathering for shortlisting agents: a small simulation study.

An agent that shortlists people usually ranks them from incomplete evidence. This repo simulates
200 candidates with 8 bounded evidence fields, hides about 35% of the fields, and asks:

1. How much does treating absent evidence as zero cost, compared with filling it with the field mean?
2. Can hard bounds on each candidate's score certify who belongs in the top 10?
3. With a limited budget of lookups, where should the agent gather more evidence?

The technical note is [`note/Which_Missing_Evidence_Matters.pdf`](note/Which_Missing_Evidence_Matters.pdf).

## Main results (30 random pools per setting)

| | Missing at random | Strong candidates less visible |
|---|---|---|
| Precision@10, zero-fill | 0.36 | 0.19 |
| Precision@10, mean-fill | 0.53 | 0.42 |
| Candidates certified in top 10 by hard bounds | 0 | 0 |
| Precision@10 after 120 lookups: enrich current shortlist | 0.89 | 0.77 |
| Precision@10 after 120 lookups: probabilistic cut-off targeting | 0.97 | 0.94 |

Paired advantage of cut-off targeting over shortlist enrichment: 0.09 to 0.17 across budgets, all p < 0.001
(Wilcoxon signed-rank over seeds). See `results/paired_tests.csv`.

![Acquisition curves](figures/fig1_acquisition.png)

## Reproduce

```bash
pip install -r requirements.txt
python src/run.py      # simulations -> results/*.csv, results/*.npz (about 10 s)
python src/analyze.py  # paired tests and figures -> results/, figures/
```

Everything is seeded (seeds 0-29 for pools, 1000-1029 for random lookups), so the numbers above
reproduce exactly.

## Files

- `src/sim.py` - pool generation, score and rank intervals, lookup policies
- `src/run.py` - runs both regimes and all four policies
- `src/analyze.py` - paired tests and figures
- `results/` - per-seed metrics, acquisition curves, paired tests
- `figures/` - figures used in the note


