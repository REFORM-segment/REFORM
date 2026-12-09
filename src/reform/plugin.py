"""The trainable plug-in: from frozen VLM features of one patch to dense evidence.

Per patch (an image region resized to the encoder input size S):

1. frozen VLM image tower: patch-token maps after fixed blocks, 1x1 projections, summed, group norm;
2. frozen VLM text tower: token states and the projected sentence embedding;
3. ``n_fuse`` fusion blocks: image self-attention, image-to-text and text-to-image cross-attention,
   MLP; then FiLM modulation by the sentence embedding;
4. decoder: progressive 2x upsampling from the token grid to S/2, a small trainable pixel stem
   (stride 2) for boundary detail, a text spatial prior sampled at the patch pixels' original-image
   coordinates (location words), and the coordinates themselves;
5. presence head on the frozen sentence embedding (does the image contain the target);
6. reliability head: predicts each pixel's squared error of the segmentation from DETACHED decoder
   features, so it never changes the segmentation path. Its output is the learned reliability used
   by the segmentator's fusion.

``text_drop`` (training only) removes every text contribution for the selected samples.
The VLM is held in ``self.enc``; its parameters are frozen and excluded from checkpoints.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from reform.encoders import TextBatch, TokenEncoder


def _gn(c: int) -> nn.GroupNorm:
    return nn.GroupNorm(8 if c % 8 == 0 else 1, c)


class ConvGNAct(nn.Sequential):
    """Conv (no bias) -> GroupNorm -> GELU."""

    def __init__(self, cin: int, cout: int, k: int = 3, stride: int = 1) -> None:
        super().__init__(nn.Conv2d(cin, cout, k, stride=stride, padding=k // 2, bias=False), _gn(cout), nn.GELU())


class FusionBlock(nn.Module):
    """Image self-attention, image->text cross-attention (gated by the text-keep flag), MLP, and
    text->image cross-attention."""

    def __init__(self, d: int, heads: int) -> None:
        super().__init__()
        self.n1, self.self_attn = nn.LayerNorm(d), nn.MultiheadAttention(d, heads, batch_first=True)
        self.n2, self.cross = nn.LayerNorm(d), nn.MultiheadAttention(d, heads, batch_first=True)
        self.n3, self.mlp = nn.LayerNorm(d), nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.nt, self.cross_t = nn.LayerNorm(d), nn.MultiheadAttention(d, heads, batch_first=True)

    def forward(self, f: torch.Tensor, t: torch.Tensor, tmask: torch.Tensor, keep: torch.Tensor):
        h = self.n1(f)
        f = f + self.self_attn(h, h, h, need_weights=False)[0]
        h = self.n2(f)
        f = f + self.cross(h, t, t, key_padding_mask=~tmask, need_weights=False)[0] * keep[:, None, None]
        f = f + self.mlp(self.n3(f))
        ht = self.nt(t)
        t = t + self.cross_t(ht, f, f, need_weights=False)[0]
        return f, t


class PlugIn(nn.Module):
    """Frozen VLM + trainable plug-in. Only the plug-in's parameters are trained and saved.

    Args:
        enc: frozen token encoder (its size sets S and the token grid g).
        d: model width. n_fuse: number of fusion blocks. heads: attention heads.
        prior_res: resolution of the text spatial prior. dec_ch: decoder channels per 2x step.
        stem_ch: pixel-stem channels. rel_head: add the reliability (predicted-error) head.
    """

    def __init__(self, enc: TokenEncoder, d: int = 256, n_fuse: int = 2, heads: int = 8,
                 prior_res: int = 16, dec_ch: tuple[int, ...] = (128, 64, 32, 32), stem_ch: int = 32,
                 rel_head: bool = False) -> None:  # fmt: skip
        super().__init__()
        self.enc = enc
        enc.freeze()
        self.size, self.grid = enc.size, enc.grid
        self.lat = nn.ModuleList([nn.Conv2d(c, d, 1) for c in enc.img_channels])
        self.lat_norm = _gn(d)
        self.txt_in = nn.Linear(enc.txt_dim, d)
        self.emb_in = nn.Sequential(nn.LayerNorm(enc.emb_dim), nn.Linear(enc.emb_dim, d), nn.GELU())
        self.blocks = nn.ModuleList([FusionBlock(d, heads) for _ in range(n_fuse)])
        self.film = nn.Linear(d, 2 * d)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.prior_res = prior_res
        self.prior = nn.Linear(d, prior_res * prior_res)
        nn.init.zeros_(self.prior.weight)
        nn.init.zeros_(self.prior.bias)
        self.presence = nn.Sequential(nn.LayerNorm(enc.emb_dim), nn.Linear(enc.emb_dim, 256), nn.GELU(), nn.Linear(256, 1))
        self.aux_head = nn.Conv2d(d, 1, 1)
        half = self.size // 2
        n_up = int(round(math.log2(half / self.grid)))
        if self.grid * 2**n_up != half:
            raise ValueError(f"token grid {self.grid} does not upsample to {half} by powers of two")
        chs = [d, *list(dec_ch)[:n_up]] if n_up <= len(dec_ch) else [d, *dec_ch, *[dec_ch[-1]] * (n_up - len(dec_ch))]
        self.ups = nn.ModuleList([ConvGNAct(chs[i], chs[i + 1]) for i in range(n_up)])
        self.stem = nn.Sequential(ConvGNAct(3, stem_ch, 3, 2), ConvGNAct(stem_ch, stem_ch))
        self.head = nn.Sequential(ConvGNAct(chs[-1] + stem_ch + 1 + 2, chs[-1]), nn.Conv2d(chs[-1], 1, 1))
        # created last, so that the random initialisation of every other module does not depend on it
        self.rel_head = (nn.Sequential(ConvGNAct(chs[-1] + stem_ch + 1 + 2, 32), nn.Conv2d(32, 1, 1))
                         if rel_head else None)  # fmt: skip

    def train(self, mode: bool = True):
        super().train(mode)
        self.enc.eval()  # the frozen encoder always stays in eval mode
        return self

    def trainable_parameters(self):
        return [p for n, p in self.named_parameters() if not n.startswith("enc.") and p.requires_grad]

    @torch.no_grad()
    def encode_text(self, texts) -> TextBatch:
        return self.enc.text_feats(texts)

    def forward(self, x: torch.Tensor, coords: torch.Tensor, text: TextBatch,
                text_drop: torch.Tensor | None = None) -> dict[str, torch.Tensor]:  # fmt: skip
        """``x``: normalised patches [B, 3, S, S]; ``coords``: [B, 2, S, S] original-image (x, y) in [0, 1]."""
        return self.decode(self.enc.image_feats(x), x, coords, text, text_drop)

    def decode(self, feats: list[torch.Tensor], x: torch.Tensor, coords: torch.Tensor, text: TextBatch,
               text_drop: torch.Tensor | None = None) -> dict[str, torch.Tensor]:  # fmt: skip
        """Everything after the frozen image tower (``feats = self.enc.image_feats(x)``), so several
        plug-ins on one frozen encoder can share the same features.

        Returns logits ``logit`` and ``aux`` [B, 1, S, S], ``presence`` [B] and, with the reliability
        head, ``err_logit`` [B, 1, S, S].
        """
        B = x.shape[0]
        keep = (~text_drop).to(x.dtype) if text_drop is not None else torch.ones(B, device=x.device, dtype=x.dtype)
        f = self.lat_norm(sum(lat(fi.to(x.dtype)) for lat, fi in zip(self.lat, feats, strict=True)))
        g = f.shape[-1]
        ft = f.flatten(2).transpose(1, 2)  # [B, g*g, d]
        t = self.txt_in(text.tok.to(ft.dtype))
        e = self.emb_in(text.emb.to(ft.dtype))
        for blk in self.blocks:
            ft, t = blk(ft, t, text.mask, keep)
        f = ft.transpose(1, 2).reshape(B, -1, g, g)
        gam, bet = self.film(e).chunk(2, dim=-1)
        f = f * (1.0 + gam[..., None, None] * keep[:, None, None, None]) + bet[..., None, None] * keep[:, None, None, None]
        aux = self.aux_head(f)
        h = f
        for up in self.ups:
            h = up(F.interpolate(h, scale_factor=2, mode="bilinear", align_corners=False))
        half = h.shape[-1]
        c2 = F.interpolate(coords.to(h.dtype), size=(half, half), mode="bilinear", align_corners=False)
        pm = self.prior(e).view(B, 1, self.prior_res, self.prior_res)
        prior = F.grid_sample(pm.float(), (c2.permute(0, 2, 3, 1) * 2 - 1).float(), mode="bilinear",
                              align_corners=False, padding_mode="border").to(h.dtype) * keep[:, None, None, None]  # fmt: skip
        s = self.stem(x)
        z = torch.cat([h, s, prior, c2], 1)
        logit2 = self.head(z)
        size = x.shape[-2:]
        out = {"logit": F.interpolate(logit2, size=size, mode="bilinear", align_corners=False),
               "aux": F.interpolate(aux, size=size, mode="bilinear", align_corners=False),
               "presence": self.presence(text.emb.to(ft.dtype)).squeeze(-1)}  # fmt: skip
        if self.rel_head is not None:
            out["err_logit"] = F.interpolate(self.rel_head(z.detach()), size=size, mode="bilinear", align_corners=False)
        return out


def build_plugin(enc: TokenEncoder, model_cfg: dict) -> PlugIn:
    """Plug-in from the ``model`` section of the configuration (lists become tuples)."""
    return PlugIn(enc, **{k: (tuple(v) if isinstance(v, list) else v) for k, v in model_cfg.items()})


def load_plugin(enc: TokenEncoder, model_cfg: dict, path, device) -> tuple[PlugIn, dict]:
    """A trained plug-in from a checkpoint; fails unless every non-encoder parameter matches.

    Checkpoints hold only tensors and plain metadata, so they are read with ``weights_only=True``."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    m = build_plugin(enc, model_cfg)
    missing, unexpected = m.load_state_dict(ck["state"], strict=False)
    if unexpected or any(not k.startswith("enc.") for k in missing):
        raise RuntimeError(f"{path}: checkpoint mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
    return m.to(device).eval(), ck
