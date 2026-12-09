#!/usr/bin/env python
"""Compare REFORM's expected-Dice cut with the exact RankDice estimator on source-validation maps (paper, Appendix A).

REFORM keeps the k most probable pixels that maximise ``ED(k) = 2 * sum_{i<=k} q_i / (k + sum_i q_i)``, the
ratio-of-expectations approximation of the expected Dice. RankDice (Dai and Li, JMLR 2023, Eq. 6 with gamma = 0)
computes the exact expected Dice of keeping the top t pixels under independent Bernoulli labels,
``pi(t) = sum_{s<=t} sum_l 2 q_s P(Gamma_{-s} = l) / (t + l + 1)``. For each map, this script finds both sizes and
the loss in exact expected Dice from using REFORM's size ("regret", Dice points).

Maps are reduced to a long side of at most 256 pixels (box filter) and re-quantised to 256 levels, so that the
Poisson-binomial distributions can be computed exactly per probability level. The exact curve is first checked
against brute-force enumeration on small random cases.

Usage (released ensemble maps; all maps of each source-validation set, at most 300 per set, drawn with seed 0)::

    python scripts/rankdice_check.py --predictions artifacts/predictions --per-set 300
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.signal import fftconvolve
from scipy.stats import binom

SETS = [("Kvasir", "Kvasir_val"), ("BUSI", "BUSI_val"), ("ISIC", "ISIC_val"), ("BTMRI", "BTMRI_val")]


def small_copy(p, max_side=256):
    h, w = p.shape
    f = max_side / max(h, w)
    if f >= 1:
        return p
    im = Image.fromarray(p.astype(np.float32), mode="F")
    return np.asarray(im.resize((max(1, round(w * f)), max(1, round(h * f))), Image.BOX), dtype=np.float64)


def conv(a, b):
    if a.size == 1:
        return b * a[0]
    if b.size == 1:
        return a * b[0]
    return np.clip(fftconvolve(a, b), 0, None)


def curves(q):
    """q: probabilities on a 1/255 grid. Returns REFORM's ED curve, the exact RankDice curve and the BA curve
    (Eq. 13 without truncation), each over t = 1..N, N = number of non-zero probabilities."""
    lv = np.rint(q * 255).astype(int)
    lv = lv[lv > 0]
    N = lv.size
    levels = np.arange(255, 0, -1)
    counts = np.array([(lv == v).sum() for v in levels])
    keep = counts > 0
    levels, counts = levels[keep], counts[keep]
    p = levels / 255.0
    G = len(p)
    full = [binom.pmf(np.arange(n + 1), n, pp) for n, pp in zip(counts, p)]
    minus1 = [binom.pmf(np.arange(n), n - 1, pp) for n, pp in zip(counts, p)]
    pre = [np.array([1.0])]
    for g in range(G):
        pre.append(conv(pre[-1], full[g]))
    suf = [np.array([1.0])] * (G + 1)
    for g in range(G - 1, -1, -1):
        suf[g] = conv(suf[g + 1], full[g])
    pmf_all = pre[G]
    t = np.arange(1, N + 1, dtype=np.float64)
    h = 1.0 / (np.arange(0, 2 * (N + 1) + 2, dtype=np.float64) + 1.0)  # h[x] = 1 / (x + 1)

    def e_inv(pmf):  # E[1 / (t + 1 + Gamma)] for t = 1..N
        c = fftconvolve(pmf[::-1], h)
        off = pmf.size - 1
        return c[off + 1: off + 1 + N]

    start = np.concatenate([[0], np.cumsum(counts)[:-1]])
    exact = np.zeros(N)
    for g in range(G):
        pmf_g = conv(conv(pre[g], suf[g + 1]), minus1[g])
        exact += 2.0 * p[g] * np.clip(t - start[g], 0, counts[g]) * e_inv(pmf_g)
    qs = np.repeat(p, counts)
    s = np.cumsum(qs)
    return 2.0 * s / (t + qs.sum()), exact, 2.0 * s * e_inv(pmf_all)


def brute(q):
    qs = q[np.argsort(-q)]
    out = []
    for tau in range(1, len(q) + 1):
        e = 0.0
        for y in itertools.product([0, 1], repeat=len(q)):
            y = np.array(y)
            e += np.prod(np.where(y == 1, qs, 1 - qs)) * 2 * y[:tau].sum() / (tau + y.sum())
        out.append(e)
    return np.array(out)


def selftest():
    rng = np.random.default_rng(0)
    for _ in range(5):
        q = np.rint(rng.uniform(0, 1, 7) * 255) / 255
        q = q[q > 0]
        assert np.allclose(curves(q)[1], brute(q), atol=1e-9)
    print("self-test: exact curve equals brute-force enumeration (5 random cases)", flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", default="artifacts/predictions")
    ap.add_argument("--model", default="ensemble")
    ap.add_argument("--per-set", type=int, default=300, help="at most this many maps per validation set")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reference", default="reference")
    ap.add_argument("--check", action="store_true", help="compare with rankdice in reference/expected_numbers.json")
    a = ap.parse_args(argv)
    selftest()
    random.seed(a.seed)  # one stream over the sets, in SETS order
    print("set maps same_size max_rel_size_diff median_regret max_regret max_regret_BA  (regret in Dice points)", flush=True)
    total = same = 0
    worst = 0.0
    for src, folder in SETS:
        files = sorted((Path(a.predictions) / a.model / src / "learned" / folder / "prob").glob("*.png"))
        files = random.sample([str(f) for f in files], min(a.per_set, len(files)))
        rows = []
        for f in files:
            q = np.rint(small_copy(np.asarray(Image.open(f).convert("L"), dtype=np.float64) / 255.0).ravel() * 255) / 255
            if q.sum() < 1e-6 or (q > 0).sum() < 2:
                continue
            ours, exact, ba = curves(q)
            k, t, kb = int(np.argmax(ours)) + 1, int(np.argmax(exact)) + 1, int(np.argmax(ba)) + 1
            rows.append((k == t, abs(k - t) / t, 100 * (exact[t - 1] - exact[k - 1]), 100 * (exact[t - 1] - exact[kb - 1])))
        r = np.array(rows, dtype=float)
        total, same, worst = total + len(r), same + int(r[:, 0].sum()), max(worst, r[:, 2].max())
        print(f"{folder} {len(r)} {int(r[:, 0].sum())} {r[:, 1].max():.4f} {np.median(r[:, 2]):.5f} {r[:, 2].max():.5f} "
              f"{r[:, 3].max():.5f}", flush=True)  # fmt: skip
    print(f"same mask size as exact RankDice on {same} of {total} maps; largest expected-Dice loss {worst:.2f} Dice points")
    if a.check:
        e = json.loads((Path(a.reference) / "expected_numbers.json").read_text())["rankdice"]
        got = {"maps": total, "same_size": same, "max_regret": round(worst, 2)}
        bad = {k: (v, got[k]) for k, v in e.items() if k in got and got[k] != v}
        print("checked against the paper:", "all match" if not bad else f"MISMATCH {bad}")
        return 1 if bad else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
