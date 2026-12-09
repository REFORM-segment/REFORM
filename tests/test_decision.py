import numpy as np

from reform.decision import calibrate, ed_cut, expected_dice_threshold, keep_components, make_mask, medclipseg_dsc
from reform.text import parse_clues


def test_dice_rules():
    z = np.zeros((4, 4), bool)
    o = z.copy()
    o[0, 0] = True
    assert medclipseg_dsc(z, z) == 1.0
    assert medclipseg_dsc(z, o) == 0.0
    g = z.copy()
    g[:2, :2] = True
    assert medclipseg_dsc(g, o) == round(2 / 5, 4)
    assert medclipseg_dsc(np.ones((8, 8), bool), np.ones((4, 4), bool)) == 1.0  # nearest resize to the reference size


def test_expected_dice_cut_matches_brute_force():
    rng = np.random.default_rng(0)
    p = rng.random((20, 30)).astype(np.float32) ** 3
    t, e = ed_cut(p)
    q = np.sort(p.ravel())[::-1]
    best = max(2 * q[:k].sum() / (k + q.sum()) for k in range(1, q.size + 1))
    assert abs(e - best) < 1e-6 and (p >= t).sum() >= 1
    assert expected_dice_threshold(p)[0] == t  # same rule on small maps


def test_presence_gate_and_count_rule():
    p = np.zeros((40, 40), np.float32)
    p[2:8, 2:8] = 0.9
    p[20:30, 20:30] = 0.95
    assert not make_mask(p, 0.4, parse_clues("one polyp"), frozenset()).any()
    m = make_mask(p, 0.9, parse_clues("one polyp"), frozenset({"count"}))
    assert m[25, 25] and not m[5, 5]
    assert keep_components(p > 0.5, p, 2).sum() == (p > 0.5).sum()


def test_location_prior_and_calibration():
    p = np.full((30, 30), 0.6, np.float32)
    m = make_mask(p, 0.9, parse_clues("polyp located in left of the image"), frozenset({"location"}), alpha=0.75)
    assert m[:, :5].sum() > m[:, -5:].sum()
    assert np.array_equal(calibrate(p, None), p)
