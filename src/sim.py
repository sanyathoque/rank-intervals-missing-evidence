"""Rank intervals under missing evidence: simulation core.

Each candidate has M evidence fields with true values in [0, 1]. The true score is a
weighted sum. Some fields are missing. Because every field is bounded in [0, 1], a missing
field contributes somewhere between 0 and its weight, which gives each candidate a hard
score interval and, from that, a hard interval of possible ranks.
"""
import numpy as np

N, M, K = 200, 8, 10  # candidates, evidence fields, shortlist size


def make_pool(rng, regime):
    """Return true values V (N x M), weights w (M,), missing mask Miss (N x M, True = missing)."""
    w = rng.dirichlet(np.full(M, 2.0))
    V = rng.beta(2.0, 2.0, size=(N, M))
    s = V @ w
    if regime == "mcar":
        # visibility unrelated to quality
        p = rng.uniform(0.1, 0.6, size=N)
    elif regime == "visibility_bias":
        # stronger candidates tend to have thinner public footprints:
        # missingness probability rises with true score (latent correlation 0.5)
        z = 0.5 * (s - s.mean()) / s.std() + np.sqrt(1 - 0.25) * rng.standard_normal(N)
        u = (np.argsort(np.argsort(z)) + 0.5) / N
        p = 0.1 + 0.5 * u
    else:
        raise ValueError(regime)
    Miss = rng.random((N, M)) < p[:, None]
    # every candidate keeps at least one observed field
    empty = Miss.all(axis=1)
    Miss[empty, rng.integers(0, M, size=empty.sum())] = False
    return V, w, Miss


def field_stats(V, Miss):
    """Mean and variance of each field, estimated from observed values only."""
    mu = np.array([V[~Miss[:, j], j].mean() for j in range(V.shape[1])])
    var = np.array([V[~Miss[:, j], j].var(ddof=1) for j in range(V.shape[1])])
    return mu, var


def prob_interval(V, w, Miss, mu, var, z=1.96):
    """Mean-fill score plus a normal-approximation interval from the missing fields' variance."""
    obs = np.where(Miss, 0.0, V) @ w
    centre = obs + (Miss * mu) @ w
    sd = np.sqrt((Miss * var) @ (w ** 2))
    return centre, sd, centre - z * sd, centre + z * sd


def scores(V, w, Miss, col_mean):
    obs = np.where(Miss, 0.0, V) @ w
    lo = obs                                   # every missing field at 0
    hi = obs + Miss @ w                        # every missing field at 1
    zero_fill = obs
    mean_fill = obs + (Miss * col_mean) @ w    # missing field at the population mean of observed values
    return lo, hi, zero_fill, mean_fill


def rank_intervals(lo, hi):
    """Best and worst possible rank (1 = top) for each candidate, given hard score intervals."""
    n = len(lo)
    best = np.empty(n, int)
    worst = np.empty(n, int)
    for i in range(n):
        others = np.arange(n) != i
        best[i] = 1 + np.sum(lo[others] > hi[i])
        worst[i] = 1 + np.sum(hi[others] >= lo[i])
    return best, worst


def true_ranks(s):
    order = np.argsort(-s)
    r = np.empty(len(s), int)
    r[order] = np.arange(1, len(s) + 1)
    return r


def precision_at_k(est, s, k=K):
    return len(set(np.argsort(-est)[:k]) & set(np.argsort(-s)[:k])) / k


def acquire(V, w, Miss, budget, policy, rng):
    """Reveal up to `budget` missing fields under a policy; return final Miss after each step's choices.

    Returns a list of precision@K values (mean-fill ranking) after 0..budget reveals.
    """
    s = V @ w
    Miss = Miss.copy()
    out = []
    for step in range(budget + 1):
        col_mean, col_var = field_stats(V, Miss)
        lo, hi, zf, mf = scores(V, w, Miss, col_mean)
        out.append(precision_at_k(mf, s))
        if step == budget or not Miss.any():
            out.extend([out[-1]] * (budget - step))
            break
        if policy == "random":
            idx = np.argwhere(Miss)
            i, j = idx[rng.integers(len(idx))]
        elif policy == "enrich_shortlist":
            # what a production agent typically does: gather more evidence only for the current top-K
            top = np.argsort(-mf)[:K]
            cand = [c for c in top if Miss[c].any()]
            if not cand:  # shortlist fully observed: fall back to next in line
                cand = [c for c in np.argsort(-mf) if Miss[c].any()][:1]
            i = cand[0]
            j = max(np.flatnonzero(Miss[i]), key=lambda q: w[q])
        elif policy == "cutoff_targeted":
            # reveal where the hard rank interval straddles the cut-off, widest score interval first
            best, worst = rank_intervals(lo, hi)
            undecided = np.flatnonzero((best <= K) & (worst > K) & Miss.any(axis=1))
            pool = undecided if len(undecided) else np.flatnonzero(Miss.any(axis=1))
            i = pool[np.argmax((hi - lo)[pool])]
            j = max(np.flatnonzero(Miss[i]), key=lambda q: w[q])
        elif policy == "cutoff_probabilistic":
            # reveal for the candidate most likely to be on the wrong side of the cut-off score
            from math import erf, sqrt
            centre, sd, _, _ = prob_interval(V, w, Miss, col_mean, col_var)
            c = np.sort(centre)[-K]  # K-th highest estimated score
            cand = np.flatnonzero(Miss.any(axis=1))
            zsc = np.abs(centre[cand] - c) / np.maximum(sd[cand], 1e-12)
            i = cand[np.argmin(zsc)]
            j = max(np.flatnonzero(Miss[i]), key=lambda q: w[q] ** 2 * col_var[q])
        else:
            raise ValueError(policy)
        Miss[i, j] = False
    return out
