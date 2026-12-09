"""Paired comparisons and figures from results/ (run after run.py)."""
import csv, os
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
raw = np.load(f"{ROOT}/results/acquisition_raw.npz")
REG = {"mcar": "Missing at random", "visibility_bias": "Strong candidates less visible"}
POL = {"random": "Random", "enrich_shortlist": "Enrich current shortlist",
       "cutoff_targeted": "Cut-off, hard intervals", "cutoff_probabilistic": "Cut-off, probabilistic"}
COL = {"random": "#9aa0a6", "enrich_shortlist": "#1f77b4", "cutoff_targeted": "#ff7f0e", "cutoff_probabilistic": "#2ca02c"}

# paired tests: probabilistic cut-off vs enrich-shortlist, and zero-fill vs mean-fill
rows = []
for reg in REG:
    a, b = raw[f"{reg}__cutoff_probabilistic"], raw[f"{reg}__enrich_shortlist"]
    for budget in (20, 40, 80, 120):
        d = a[:, budget] - b[:, budget]
        ci = stats.t.interval(0.95, len(d) - 1, loc=d.mean(), scale=stats.sem(d))
        try:
            p = stats.wilcoxon(a[:, budget], b[:, budget]).pvalue
        except ValueError:
            p = float("nan")
        rows.append(dict(regime=reg, budget=budget, mean_diff=round(d.mean(), 4),
                         ci_low=round(ci[0], 4), ci_high=round(ci[1], 4), wilcoxon_p=p,
                         wins=int((d > 0).sum()), ties=int((d == 0).sum()), losses=int((d < 0).sum())))
with open(f"{ROOT}/results/paired_tests.csv", "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=rows[0].keys()); wr.writeheader(); wr.writerows(rows)

st = list(csv.DictReader(open(f"{ROOT}/results/static_metrics.csv")))
zf_rows = []
for reg in REG:
    z = np.array([float(r["p_at_k_zero_fill"]) for r in st if r["regime"] == reg])
    m = np.array([float(r["p_at_k_mean_fill"]) for r in st if r["regime"] == reg])
    d = m - z
    ci = stats.t.interval(0.95, len(d) - 1, loc=d.mean(), scale=stats.sem(d))
    zf_rows.append(dict(regime=reg, mean_fill=m.mean(), zero_fill=z.mean(), mean_diff=d.mean(),
                        ci_low=ci[0], ci_high=ci[1], wilcoxon_p=stats.wilcoxon(m, z).pvalue))
with open(f"{ROOT}/results/zero_vs_mean_fill.csv", "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=zf_rows[0].keys()); wr.writeheader(); wr.writerows(zf_rows)

# Figure 1: acquisition curves
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
for ax, reg in zip(axes, REG):
    for pol in POL:
        arr = raw[f"{reg}__{pol}"]
        mu = arr.mean(0); se = arr.std(0, ddof=1) / np.sqrt(arr.shape[0])
        x = np.arange(arr.shape[1])
        ax.plot(x, mu, color=COL[pol], lw=1.6, label=POL[pol])
        ax.fill_between(x, mu - 1.96 * se, mu + 1.96 * se, color=COL[pol], alpha=0.15, lw=0)
    ax.set_title(REG[reg], fontsize=9)
    ax.set_xlabel("Evidence fields revealed (budget)")
    ax.grid(axis="y", color="#e5e5e5", lw=0.6)
axes[0].set_ylabel("Precision@10 vs. true top 10")
axes[0].legend(frameon=False, fontsize=7.5, loc="lower right")
fig.tight_layout()
fig.savefig(f"{ROOT}/figures/fig1_acquisition.png", dpi=200)
fig.savefig(f"{ROOT}/figures/fig1_acquisition.pdf")

# Figure 2: rank intervals for the true top 30 in one pool
ex = np.load(f"{ROOT}/results/example_intervals.npz")
tr = ex["true_rank"]; order = np.argsort(tr)[:30]
fig, ax = plt.subplots(figsize=(7.2, 3.0))
y = np.arange(1, 31)
ax.vlines(y - 0.15, ex["best"][order], ex["worst"][order], color="#ff7f0e", lw=2, label="Hard interval (missing field in [0, 1])")
ax.vlines(y + 0.15, ex["pbest"][order], ex["pworst"][order], color="#2ca02c", lw=2, label="Probabilistic interval (95%)")
ax.scatter(y, ex["est_rank"][order], s=10, color="black", zorder=3, label="Mean-fill estimated rank")
ax.axhline(10.5, color="#555", lw=0.8, ls="--")
ax.text(31.0, 10.5, "cut-off", va="center", fontsize=7, clip_on=False)
ax.set_xlabel("Candidate (ordered by true rank, top 30 shown)")
ax.set_ylabel("Rank (1 = best)")
ax.set_ylim(205, -5)
ax.legend(frameon=False, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
fig.tight_layout()
fig.savefig(f"{ROOT}/figures/fig2_intervals.png", dpi=200)
fig.savefig(f"{ROOT}/figures/fig2_intervals.pdf")
print(open(f"{ROOT}/results/paired_tests.csv").read()); print(open(f"{ROOT}/results/zero_vs_mean_fill.csv").read())
