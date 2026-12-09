"""Statistics of the paper: bootstrap intervals, paired comparison and non-inferiority, multiplicity.

All intervals are percentile intervals over 2,000 bootstrap draws with seed 0, resampling test images
with replacement within each dataset. Means are unweighted over datasets: ``mean10`` over the 10
unseen target datasets, ``mean14`` over all 14 test sets.

* :func:`bootstrap_ci`: 95 % interval of one method's means (one block of draws per dataset, in
  column order).
* :func:`paired_rows`: difference between two configurations of our method on the same images
  (ablations; one block of draws per dataset of the per-image differences).
* :func:`paired_vs`: our method against another method on the same images (the MedCLIPSeg re-run): the
  same draw is applied to both methods; 95 % and 90 % intervals, two-sided bootstrap p, the smallest
  margin passing two one-sided tests at alpha 0.05, and non-inferiority at a margin (the lower end of
  the 90 % interval above -margin, a one-sided test at alpha 0.05).
* :func:`holm`, :func:`signflip_p`: per-dataset tests with Holm correction.
* :func:`dataset_level`: datasets as the unit (t interval of the mean per-dataset difference and a
  DerSimonian-Laird random-effects estimate with a Hartung-Knapp interval).
"""

from __future__ import annotations

import numpy as np

from reform.data import COLUMNS, SOURCES

TARGETS = [c for c in COLUMNS if c not in SOURCES]


def means(v: dict) -> tuple[float, float]:
    """(mean over the 10 targets, mean over all 14 sets) of a {dataset: value} dict."""
    return float(np.mean([v[c] for c in TARGETS])), float(np.mean([v[c] for c in COLUMNS]))


def bootstrap_ci(per: dict[str, np.ndarray], n: int = 2000, seed: int = 0) -> dict:
    """95 % percentile intervals of mean10 and mean14 (per-image Dice in [0, 1] -> %)."""
    rng = np.random.default_rng(seed)
    d = {}
    for ds in COLUMNS:
        a = per[ds]
        idx = rng.integers(0, a.shape[0], size=(n, a.shape[0]))
        d[ds] = a[idx].mean(axis=1) * 100
    m10, m14 = np.mean([d[c] for c in TARGETS], axis=0), np.mean([d[c] for c in COLUMNS], axis=0)
    return {"mean10": [float(np.percentile(m10, 2.5)), float(np.percentile(m10, 97.5))],
            "mean14": [float(np.percentile(m14, 2.5)), float(np.percentile(m14, 97.5))]}  # fmt: skip


def paired_rows(a: dict[str, object], b: dict[str, object], n: int = 2000, seed: int = 0) -> dict:
    """Mean(b) - mean(a) with a paired bootstrap over the images present in both.

    ``a``, ``b``: {dataset: pandas Series of per-image Dice indexed by image stem}.
    """
    rng = np.random.default_rng(seed)
    diffs = {}
    for ds in COLUMNS:
        x, y = a[ds], b[ds]
        common = x.index.intersection(y.index)
        diffs[ds] = (y.loc[common] - x.loc[common]).to_numpy()
    point = {ds: float(v.mean() * 100) for ds, v in diffs.items()}
    dr = {}
    for ds, v in diffs.items():
        idx = rng.integers(0, v.size, size=(n, v.size))
        dr[ds] = v[idx].mean(axis=1) * 100
    m10, m14 = np.mean([dr[c] for c in TARGETS], axis=0), np.mean([dr[c] for c in COLUMNS], axis=0)
    return {"mean10": float(np.mean([point[c] for c in TARGETS])), "mean14": float(np.mean([point[c] for c in COLUMNS])),
            "ci10": [float(np.percentile(m10, 2.5)), float(np.percentile(m10, 97.5))],
            "ci14": [float(np.percentile(m14, 2.5)), float(np.percentile(m14, 97.5))]}  # fmt: skip


def _summ(v, point, margin):
    v = np.asarray(v)
    lo95, hi95, lo90, hi90 = (float(x) for x in np.percentile(v, [2.5, 97.5, 5, 95]))
    return {"diff": round(point, 2), "ci95": [round(lo95, 2), round(hi95, 2)], "ci90": [round(lo90, 2), round(hi90, 2)],
            "p_two_sided": round(float(min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean()))), 4),
            "tost_min_margin_alpha05": round(max(-lo90, hi90), 2),
            f"non_inferior_at_margin_{margin:g}": bool(lo90 > -margin)}  # fmt: skip


def paired_vs(A: dict, B: dict, targets: list[str], all_sets: list[str], margin: float = 2.0, draws: int = 2000,
              seed: int = 0) -> dict:  # fmt: skip
    """Our method (A) minus another method (B) on the same images.

    ``A``, ``B``: {dataset: per-image Dice array, aligned by image}. One draw resamples every dataset
    (in ``all_sets`` order) and applies the same indices to both methods.
    """
    rng = np.random.default_rng(seed)
    per = {d: [] for d in all_sets}
    m10, m14 = [], []
    for _ in range(draws):
        da = {}
        for d in all_sets:
            i = rng.integers(0, len(A[d]), len(A[d]))
            da[d] = (A[d][i].mean() - B[d][i].mean()) * 100
            per[d].append(da[d])
        m10.append(np.mean([da[d] for d in targets]))
        m14.append(np.mean([da[d] for d in all_sets]))
    pt = {d: (A[d].mean() - B[d].mean()) * 100 for d in all_sets}
    return {"n_targets": len(targets), "n_sets": len(all_sets), "n_images": int(sum(len(A[d]) for d in all_sets)),
            "mean_targets": _summ(m10, float(np.mean([pt[d] for d in targets])), margin),
            "mean_all_sets": _summ(m14, float(np.mean([pt[d] for d in all_sets])), margin),
            "per_dataset": {d: _summ(per[d], pt[d], margin) for d in all_sets}}  # fmt: skip


def signflip_p(diff: np.ndarray, n: int = 100_000, seed: int = 0) -> float:
    """Two-sided paired sign-flip permutation p-value of the mean difference."""
    rng = np.random.default_rng(seed)
    obs = abs(diff.mean())
    hits, done = 0, 0
    while done < n:
        k = min(10_000, n - done)
        s = rng.choice([-1.0, 1.0], size=(k, diff.size))
        hits += int((np.abs((s * diff).mean(axis=1)) >= obs - 1e-12).sum())
        done += k
    return (hits + 1) / (n + 1)


def holm(p: dict, alpha: float = 0.05) -> dict:
    """Holm-adjusted p-values and decisions for a {dataset: p} family."""
    order = sorted(p, key=p.get)
    m, adj, out, running = len(order), {}, {}, 0.0
    for k, d in enumerate(order):
        running = max(running, min(1.0, (m - k) * p[d]))
        adj[d] = running
    for d in p:
        out[d] = {"p": round(p[d], 5), "p_holm": round(adj[d], 5), "significant_holm_0.05": adj[d] <= alpha}
    return out


def dataset_level(A: dict, B: dict, sets: list[str], margin: float = 2.0) -> dict:
    """Datasets as the unit: t interval of the mean per-dataset difference, random-effects estimate."""
    from scipy import stats

    d = np.array([(A[s].mean() - B[s].mean()) * 100 for s in sets])
    k = len(d)
    se = d.std(ddof=1) / np.sqrt(k)
    t95, t90 = stats.t.ppf(0.975, k - 1), stats.t.ppf(0.95, k - 1)
    v = np.array([np.var(A[s] - B[s], ddof=1) / len(A[s]) * 1e4 for s in sets])  # variance of each dataset's mean difference
    w = 1 / v
    mu_fe = (w * d).sum() / w.sum()
    q = (w * (d - mu_fe) ** 2).sum()
    tau2 = max(0.0, (q - (k - 1)) / (w.sum() - (w**2).sum() / w.sum()))
    ws = 1 / (v + tau2)
    mu = (ws * d).sum() / ws.sum()
    se_hk = np.sqrt((ws * (d - mu) ** 2).sum() / ((k - 1) * ws.sum()))
    return {"k": k, "mean_of_differences": round(float(d.mean()), 2),
            "t_ci95": [round(float(d.mean() - t95 * se), 2), round(float(d.mean() + t95 * se), 2)],
            "t_ci90": [round(float(d.mean() - t90 * se), 2), round(float(d.mean() + t90 * se), 2)],
            f"non_inferior_at_margin_{margin:g}_t": bool(d.mean() - t90 * se > -margin),
            "random_effects": {"tau2": round(float(tau2), 2),
                               "I2_percent": round(float(max(0.0, (q - (k - 1)) / q) * 100), 1) if q > 0 else 0.0,
                               "estimate": round(float(mu), 2),
                               "hk_ci95": [round(float(mu - t95 * se_hk), 2), round(float(mu + t95 * se_hk), 2)],
                               "hk_ci90": [round(float(mu - t90 * se_hk), 2), round(float(mu + t90 * se_hk), 2)]}}  # fmt: skip


def dataset_bootstrap(A: dict, B: dict, sets: list[str], draws: int = 10_000, seed: int = 0) -> dict:
    """Datasets as the resampling unit: two-stage bootstrap of the mean per-dataset difference A - B (Dice points).

    Each draw resamples the datasets with replacement and then, within every drawn dataset, its images (the same
    image indices for both methods). Returns the point estimate and the 95 % percentile interval. The bounds move by
    about 0.05 between random seeds at 10,000 draws.
    """
    rng = np.random.default_rng(seed)
    k = len(sets)
    out = np.empty(draws)
    for b in range(draws):
        vals = []
        for j in rng.integers(0, k, k):
            a, c = A[sets[j]], B[sets[j]]
            i = rng.integers(0, len(a), len(a))
            vals.append(a[i].mean() - c[i].mean())
        out[b] = np.mean(vals) * 100
    point = float(np.mean([(A[s].mean() - B[s].mean()) * 100 for s in sets]))
    lo, hi = np.percentile(out, [2.5, 97.5])
    return {"draws": draws, "seed": seed, "diff": round(point, 2), "ci95": [round(float(lo), 2), round(float(hi), 2)]}


def rank(v: dict, published: dict) -> tuple[int, int]:
    """Rank (1 = best) by mean10 and by mean14 among ``published`` methods ({name: {"mean10", "mean14"}})."""
    m10, m14 = means(v)
    return 1 + sum(p["mean10"] > m10 for p in published.values()), 1 + sum(p["mean14"] > m14 for p in published.values())
