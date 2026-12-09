"""Shared test fixtures: a tiny fake frozen encoder (no download, CPU only)."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from reform.encoders import TextBatch, TokenEncoder


class FakeEncoder(TokenEncoder):
    """Deterministic stand-in for a frozen VLM: a strided convolution as the image tower and a
    character embedding as the text tower."""

    def __init__(self, size: int = 64, patch: int = 16) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.name, self.size, self.grid = "fake", size, size // patch
        self.img_channels, self.txt_dim, self.emb_dim = [8, 8, 8], 12, 10
        self.mean, self.std = (0.5, 0.5, 0.5), (0.25, 0.25, 0.25)
        self.provenance = {"repo": "fake"}
        self.conv = nn.Conv2d(3, 8, patch, stride=patch)
        self.embed = nn.Embedding(64, 12)
        self.proj = nn.Linear(12, 10)
        self.freeze()

    @torch.no_grad()
    def image_feats(self, x):
        f = self.conv(x)
        return [f, 0.5 * f, 0.25 * f]

    @torch.no_grad()
    def text_feats(self, texts):
        ids = torch.zeros(len(texts), 6, dtype=torch.long)
        mask = torch.zeros(len(texts), 6, dtype=torch.bool)
        for i, t in enumerate(texts):
            codes = [ord(ch) % 64 for ch in t[:6]] or [1]
            ids[i, : len(codes)] = torch.tensor(codes)
            mask[i, : len(codes)] = True
        tok = self.embed(ids)
        return TextBatch(tok, mask, torch.nn.functional.normalize(self.proj(tok.mean(1)), dim=-1))


@pytest.fixture
def fake_encoder():
    return FakeEncoder()


SMALL_MODEL = {"d": 32, "n_fuse": 1, "heads": 4, "prior_res": 8, "dec_ch": [16, 8], "stem_ch": 8, "rel_head": True}
