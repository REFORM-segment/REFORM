import numpy as np

from reform.config import deep_merge, load_config, load_members, segmentator_config
from reform.data import COLUMNS
from reform.stats import bootstrap_ci, holm, paired_vs


def test_configs_load_and_merge():
    c = load_config("configs/reform.yaml", ["configs/ablations/no_dg_aug.yaml"])
    assert c["train"]["dg_aug"] is None and c["model"]["d"] == 256
    assert segmentator_config(c).grid == 192
    assert set(load_members()) == {"biomedclip", "open_pmc_clip", "unimed_clip", "pubmedclip"}
    assert deep_merge({"a": {"b": 1, "c": 2}}, {"a": {"b": 3}}) == {"a": {"b": 3, "c": 2}}


def test_bootstrap_is_seeded_and_brackets_the_mean():
    rng = np.random.default_rng(0)
    per = {d: rng.random(30) for d in COLUMNS}
    a, b = bootstrap_ci(per), bootstrap_ci(per)
    assert a == b
    m14 = np.mean([per[d].mean() * 100 for d in COLUMNS])
    assert a["mean14"][0] < m14 < a["mean14"][1]


def test_paired_identical_methods_and_holm():
    rng = np.random.default_rng(1)
    A = {d: rng.random(20) for d in COLUMNS}
    r = paired_vs(A, A, COLUMNS[:10], COLUMNS)
    assert r["mean_all_sets"]["diff"] == 0 and r["mean_all_sets"]["ci90"] == [0.0, 0.0]
    h = holm({"a": 0.01, "b": 0.02, "c": 0.5})
    assert h["a"]["p_holm"] == 0.03 and h["b"]["p_holm"] == 0.04 and not h["c"]["significant_holm_0.05"]
