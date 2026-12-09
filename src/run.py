"""Run all experiments; write CSVs to results/ and figures to figures/."""
import csv, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from sim import N, M, K, make_pool, field_stats, prob_interval, scores, rank_intervals, true_ranks, precision_at_k, acquire

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEEDS = range(30)
BUDGET = 120
REGIMES = ["mcar", "visibility_bias"]
POLICIES = ["random", "enrich_shortlist", "cutoff_targeted", "cutoff_probabilistic"]


def static_metrics():
    rows = []
    for regime in REGIMES:
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            V, w, Miss = make_pool(rng, regime)
            s = V @ w
            col_mean, col_var = field_stats(V, Miss)
            lo, hi, zf, mf = scores(V, w, Miss, col_mean)
            best, worst = rank_intervals(lo, hi)
            centre, sd, plo, phi = prob_interval(V, w, Miss, col_mean, col_var)
            pbest, pworst = rank_intervals(plo, phi)
            tr = true_ranks(s)
            truetop = np.argsort(-s)[:K]
            rows.append(dict(
                regime=regime, seed=seed,
                missing_rate=Miss.mean(),
                p_at_k_zero_fill=precision_at_k(zf, s),
                p_at_k_mean_fill=precision_at_k(mf, s),
                coverage=np.mean((best <= tr) & (tr <= worst)),
                certain_in=int(np.sum(worst <= K)),
                certain_out=int(np.sum(best > K)),
                undecided=int(np.sum((best <= K) & (worst > K))),
                true_top_missing_rate=Miss[truetop].mean(),
                median_interval_width=float(np.median(worst - best)),
                prob_score_coverage=float(np.mean((plo <= s) & (s <= phi))),
                prob_rank_coverage=float(np.mean((pbest <= tr) & (tr <= pworst))),
                prob_median_interval_width=float(np.median(pworst - pbest)),
                prob_undecided=int(np.sum((pbest <= K) & (pworst > K))),
            ))
    return rows


def acquisition_curves():
    curves = {}
    for regime in REGIMES:
        for policy in POLICIES:
            runs = []
            for seed in SEEDS:
                rng = np.random.default_rng(seed)
                V, w, Miss = make_pool(rng, regime)
                runs.append(acquire(V, w, Miss, BUDGET, policy, np.random.default_rng(1000 + seed)))
            curves[(regime, policy)] = np.array(runs)
    return curves


def example_intervals(seed=0, regime="mcar"):
    rng = np.random.default_rng(seed)
    V, w, Miss = make_pool(rng, regime)
    s = V @ w
    col_mean, col_var = field_stats(V, Miss)
    lo, hi, zf, mf = scores(V, w, Miss, col_mean)
    best, worst = rank_intervals(lo, hi)
    centre, sd, plo, phi = prob_interval(V, w, Miss, col_mean, col_var)
    pbest, pworst = rank_intervals(plo, phi)
    return true_ranks(s), true_ranks(mf), best, worst, pbest, pworst


if __name__ == "__main__":
    os.makedirs(f"{ROOT}/results", exist_ok=True)
    os.makedirs(f"{ROOT}/figures", exist_ok=True)

    rows = static_metrics()
    with open(f"{ROOT}/results/static_metrics.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=rows[0].keys()); wr.writeheader(); wr.writerows(rows)

    curves = acquisition_curves()
    with open(f"{ROOT}/results/acquisition_curves.csv", "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["regime", "policy", "budget", "mean_p_at_k", "sd_p_at_k"])
        for (regime, policy), arr in curves.items():
            for b in range(arr.shape[1]):
                wr.writerow([regime, policy, b, arr[:, b].mean(), arr[:, b].std(ddof=1)])
    np.savez(f"{ROOT}/results/acquisition_raw.npz", **{f"{r}__{p}": a for (r, p), a in curves.items()})

    tr, mr, best, worst, pbest, pworst = example_intervals()
    np.savez(f"{ROOT}/results/example_intervals.npz", true_rank=tr, est_rank=mr, best=best, worst=worst, pbest=pbest, pworst=pworst)
    print("done")
