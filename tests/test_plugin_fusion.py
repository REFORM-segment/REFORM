import numpy as np
import torch

from reform.fusion import Segmentator, SegmentatorConfig, fuse_dense, prepare_dense, prior_weights, solve_settings
from reform.patches import PatchSet, fixed_grid, patch_meta
from reform.plugin import build_plugin, load_plugin
from tests.conftest import SMALL_MODEL


def _coords(b, s):
    u = (torch.arange(s) + 0.5) / s
    return torch.stack(torch.meshgrid(u, u, indexing="xy"))[None].expand(b, -1, -1, -1)


def test_plugin_shapes_and_frozen_encoder(fake_encoder):
    m = build_plugin(fake_encoder, SMALL_MODEL)
    x = torch.randn(2, 3, 64, 64)
    o = m(x, _coords(2, 64), fake_encoder.text_feats(["one polyp", "no polyp"]))
    assert o["logit"].shape == (2, 1, 64, 64) and o["err_logit"].shape == (2, 1, 64, 64) and o["presence"].shape == (2,)
    assert all(not n.startswith("enc.") for n, p in m.named_parameters() if p in set(m.trainable_parameters()))
    m.train()
    assert not m.enc.training


def test_reliability_head_does_not_change_segmentation(fake_encoder):
    m = build_plugin(fake_encoder, SMALL_MODEL)
    o = m(torch.randn(1, 3, 64, 64), _coords(1, 64), fake_encoder.text_feats(["polyp"]))
    o["err_logit"].sum().backward()
    assert all(p.grad is None or float(p.grad.abs().sum()) == 0 for n, p in m.named_parameters() if not n.startswith(("rel_head", "enc.")))


def test_checkpoint_roundtrip(tmp_path, fake_encoder):
    m = build_plugin(fake_encoder, SMALL_MODEL)
    state = {k: v for k, v in m.state_dict().items() if not k.startswith("enc.")}
    torch.save({"state": state, "vlm": "fake", "source": "BUSI", "epoch": 1}, tmp_path / "best.pt")
    m2, ck = load_plugin(fake_encoder, SMALL_MODEL, tmp_path / "best.pt", "cpu")
    assert all(torch.equal(state[k], m2.state_dict()[k]) for k in state) and ck["epoch"] == 1


def _segmentator(fake_encoder):
    m = build_plugin(fake_encoder, SMALL_MODEL).eval()
    return Segmentator({"best": m}, SegmentatorConfig(size=64, grid=32, batch=4), "cpu")


def test_fusion_end_to_end_and_batched_settings(fake_encoder):
    seg = _segmentator(fake_encoder)
    rng = np.random.default_rng(0)
    img = (rng.random((48, 64, 3)) * 255).astype(np.uint8)
    ps = PatchSet(48, 64, fixed_grid(48, 64, [1, 2]))
    ev = seg.encode(img, ps.encoded(), {"T0": fake_encoder.text_feats(["polyp"])})[("best", "T0")]
    assert len(ev) == 5 and ev[0][0]["mean"].shape == (64, 64)
    prep = prepare_dense(seg, img, ps, [e[0] for e in ev])
    meta = patch_meta(ps, 48, 64)
    W = prior_weights(meta, np.ones(len(meta), bool), 2.0, 1.0)
    both = fuse_dense(seg, prep, torch.tensor(np.stack([W, W])), [True, False], [0.5, 1.0])
    one = fuse_dense(seg, prep, torch.tensor(W[None]), [False], [1.0])
    assert both.shape == (2, 32, 32) and float(both.min()) >= 0 and float(both.max()) <= 1
    assert torch.allclose(both[1], one[0], atol=1e-5)


def test_solve_settings_equals_shared_constants():
    from reform.fusion import _solve_batch

    torch.manual_seed(0)
    g, C = 16, 2
    B, Wd = torch.rand(C, g, g), torch.rand(C, g, g) + 0.1
    wx, wy = torch.rand(g, g - 1), torch.rand(g - 1, g)
    sp = torch.randint(0, 5, (g, g))
    cfg = SegmentatorConfig(grid=g)
    lam = torch.tensor([0.5, 1.0])[:, None, None]
    a = _solve_batch(cfg, B, Wd, wx, wy, [torch.unique(sp, return_inverse=True)[1]], lam)
    b = solve_settings(cfg, B, Wd, lam, wx[None].expand(C, -1, -1), wy[None].expand(C, -1, -1),
                       torch.unique(sp, return_inverse=True)[1][None].expand(C, -1, -1), torch.full((C, 1, 1), cfg.lambda_sp))
    assert torch.allclose(a, b, atol=1e-5)
