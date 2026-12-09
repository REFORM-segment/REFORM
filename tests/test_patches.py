import numpy as np

from reform.patches import Budget, budget_mask, fixed_grid, grid_labels, iou_matrix, patch_meta, superset_patches

PS = {"fixed_grid": {"grid_sizes": [1, 2], "overlap": 0.25}, "stochastic_multiscale": {"n": 4, "scale_range": [0.4, 0.75]},
      "superpixel": {"n_segments": 50, "compactness": 10.0},
      "hierarchical_superpixel": {"levels": [12, 4], "encode_levels": [2], "context": 1.3, "min_side": 0.3}, "dedupe_iou": 0.8}
SPEC = {"max_grid": 3, "max_random": 8, "max_superpixel": 6}


def _img():
    rng = np.random.default_rng(0)
    img = (rng.random((96, 128, 3)) * 60).astype(np.uint8)
    img[30:70, 40:90] += 150
    return img


def test_fixed_grid_counts_and_bounds():
    ps = fixed_grid(96, 128, [1, 2, 3])
    assert len(ps) == 1 + 4 + 9
    assert all(0 <= p.x0 < p.x1 <= 128 and 0 <= p.y0 < p.y1 <= 96 for p in ps)


def test_superset_is_deterministic_per_image_id():
    a = superset_patches(_img(), "X/test/1", PS, SPEC, 0)
    b = superset_patches(_img(), "X/test/1", PS, SPEC, 0)
    c = superset_patches(_img(), "X/test/2", PS, SPEC, 0)
    assert [p.bbox for p in a.encoded()] == [p.bbox for p in b.encoded()]
    assert [p.bbox for p in a.encoded()] != [p.bbox for p in c.encoded()]


def test_budget_selection_and_dedupe():
    ps = superset_patches(_img(), "X/test/1", PS, SPEC, 0)
    meta = patch_meta(ps, 96, 128)
    small = budget_mask(meta, Budget(1, 0, "none", 0), iou=iou_matrix(meta))
    assert small.sum() == 1 and meta[int(np.flatnonzero(small)[0])]["is_global"]
    big = budget_mask(meta, Budget(3, 8, "L1L2", 6), iou=iou_matrix(meta))
    iou = iou_matrix(meta)[np.ix_(big, big)]
    assert (iou[np.triu_indices(int(big.sum()), 1)] < 0.8).all()


def test_grid_labels_are_contiguous():
    lab = np.repeat(np.repeat(np.array([[3, 7], [7, 9]]), 10, 0), 10, 1)
    g = grid_labels(lab, 20, 20, 8)
    assert set(np.unique(g)) == {0, 1, 2}
