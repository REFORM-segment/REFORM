"""Frozen medical VLMs: pinned loading and token-level feature access.

Four VLMs are supported (``configs/vlms.yaml`` pins repository, revision and sha256 of every file):

| name            | image tower                    | text tower                         |
|-----------------|--------------------------------|------------------------------------|
| ``biomedclip``  | timm ViT-B/16                  | PubMedBERT (open_clip HF tower)    |
| ``open_pmc_clip`` | BiomedCLIP architecture, Open-PMC weights | same                    |
| ``pubmedclip``  | OpenAI CLIP ViT-B/32           | CLIP text transformer              |
| ``unimed_clip`` | open_clip ViT-B/16 (QuickGELU) | BiomedBERT, MLP projection         |

Each encoder exposes

* ``image_feats(x)``: feature maps ``[B, C, g, g]`` after the configured transformer blocks
  (``x`` is normalised with the VLM's own mean and standard deviation, ``size`` x ``size``);
* ``text_feats(texts)``: a :class:`TextBatch` with token states ``[K, T, Dt]``, a validity mask
  ``[K, T]`` and the VLM's own projected, L2-normalised sentence embedding ``[K, De]``.

Nothing here is trained; parameters never require gradients and the modules stay in eval mode.
For an encoder input size other than the VLM's native size, the absolute position embeddings are
resampled (bicubic, antialiased, timm ``resample_abs_pos_embed``); no weight is learned or changed
otherwise.
"""

from __future__ import annotations

import functools
import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

VLM_NAMES = ("biomedclip", "open_pmc_clip", "pubmedclip", "unimed_clip")


# ------------------------------------------------------------------------------ pinned files
def sha256_file(path: Path) -> str:
    """sha256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_sha(path: Path, expected: str, what: str) -> None:
    got = sha256_file(path)
    if got != expected:
        raise RuntimeError(f"{what}: sha256 {got} differs from the pinned {expected}")


def cached_revision(repo_id: str, filename: str) -> str | None:
    """Commit hash of the locally cached snapshot that ``main`` resolves to (None if not cached)."""
    try:
        from huggingface_hub import try_to_load_from_cache

        path = try_to_load_from_cache(repo_id, filename)
        if isinstance(path, str):
            return Path(path).parent.name
    except Exception:  # noqa: BLE001
        return None
    return None


def check_text_model(pins: dict) -> None:
    """Fail unless the BiomedBERT tokenizer/config resolve to the pinned revision.

    The BiomedCLIP, Open-PMC-CLIP and UniMed-CLIP text towers name the repository without a
    revision; ``scripts/download_vlms.py`` downloads the pinned revision and points the cache's
    ``main`` reference at it, and loading runs offline (``HF_HUB_OFFLINE=1``).
    """
    tm = pins["text_model"]
    rev = cached_revision(tm["repo"], "tokenizer_config.json")
    if rev != tm["revision"]:
        raise RuntimeError(
            f"{tm['repo']} resolves to revision {rev}, pinned {tm['revision']}; "
            "run scripts/download_vlms.py and load with HF_HUB_OFFLINE=1"
        )


def load_pins(path: str | Path) -> dict:
    """The pinned VLM table (``configs/vlms.yaml``)."""
    return yaml.safe_load(Path(path).read_text())


# ------------------------------------------------------------------------------- loaders
def _openclip_pinned(repo: str, revision: str):
    """open_clip model, preprocessing and tokenizer for an exact Hugging Face revision.

    open_clip cannot pin a revision itself: the exact snapshot is downloaded and loaded through
    ``local-dir:``. The tokenizer is rebuilt as ``open_clip.get_tokenizer('hf-hub:...')`` would build
    it from that snapshot's configuration.
    """
    import json

    from huggingface_hub import snapshot_download
    from open_clip import create_model_from_pretrained
    from open_clip.tokenizer import DEFAULT_CONTEXT_LENGTH, HFTokenizer, SimpleTokenizer

    local = Path(snapshot_download(repo, revision=revision,
                                   allow_patterns=["open_clip_config.json", "open_clip_pytorch_model.bin"]))  # fmt: skip
    model, preprocess = create_model_from_pretrained("local-dir:" + str(local))
    cfg = json.loads((local / "open_clip_config.json").read_text())["model_cfg"]
    text_cfg = cfg.get("text_cfg", {})
    ctx = text_cfg.get("context_length", DEFAULT_CONTEXT_LENGTH)
    name = text_cfg.get("hf_tokenizer_name", "")
    if not name:
        tok = SimpleTokenizer(context_length=ctx, **text_cfg.get("tokenizer_kwargs", {}))
    else:
        tok = HFTokenizer(name, context_length=ctx, tokenizer_mode=text_cfg.get("tokenizer_mode", None),
                          **text_cfg.get("tokenizer_kwargs", {}))  # fmt: skip
    return model, preprocess, tok, local


@dataclass
class LoadedVLM:
    """A loaded VLM: the open_clip model, its tokenizer, normalisation and provenance record."""

    model: nn.Module
    tokenizer: object
    mean: tuple[float, ...]
    std: tuple[float, ...]
    provenance: dict


def _normalize_from_preprocess(preprocess) -> tuple[tuple[float, ...], tuple[float, ...]]:
    for t in getattr(preprocess, "transforms", []):
        if t.__class__.__name__ == "Normalize":
            return tuple(float(v) for v in t.mean), tuple(float(v) for v in t.std)
    raise ValueError("no Normalize transform in the VLM preprocessing")


def load_biomedclip(p: dict, device: str) -> LoadedVLM:
    """BiomedCLIP (open_clip ``hf-hub`` model at the pinned revision; weights sha256 checked)."""
    model, preprocess, tok, local = _openclip_pinned(p["repo"], p["revision"])
    _check_sha(local / "open_clip_pytorch_model.bin", p["sha256"], "BiomedCLIP weights")
    model = model.to(device=device, dtype=torch.float32).eval()
    mean, std = _normalize_from_preprocess(preprocess)
    return LoadedVLM(model, tok, mean, std, {"repo": p["repo"], "revision": p["revision"], "sha256": p["sha256"]})


def _open_pmc_towers(path: str) -> dict[str, dict[str, torch.Tensor]]:
    """{"text": ..., "visual": ...} state dicts from the Open-PMC Lightning checkpoint.

    The file is read with ``weights_only=True``; the three non-tensor globals it references are
    optimiser and scheduler hyperparameters and are allow-listed (the scheduler as an inert stub).
    """
    stub = type("CosineAnnealingWarmupLR", (), {"__module__": "openpmcvl.experiment.modules.scheduler"})
    with torch.serialization.safe_globals([functools.partial, torch.optim.AdamW, stub]):
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
    towers: dict[str, dict[str, torch.Tensor]] = {"text": {}, "visual": {}}
    for k, v in ckpt["state_dict"].items():
        if k.startswith("encoders.text.model."):
            towers["text"][k[len("encoders.text.model.") :]] = v
        elif k.startswith("encoders.rgb.model."):
            towers["visual"][k[len("encoders.rgb.model.") :]] = v
    return towers


def load_open_pmc_clip(p: dict, device: str) -> LoadedVLM:
    """Open-PMC-CLIP: the Open-PMC checkpoint loaded strictly into the BiomedCLIP architecture
    (same preprocessing and tokenizer as BiomedCLIP)."""
    from huggingface_hub import hf_hub_download

    arch = p["architecture"]
    model, preprocess, tok, _ = _openclip_pinned(arch["repo"], arch["revision"])
    ckpt = hf_hub_download(p["repo"], p["filename"], revision=p["revision"])
    _check_sha(Path(ckpt), p["sha256"], "Open-PMC-CLIP checkpoint")
    towers = _open_pmc_towers(ckpt)
    model.text.load_state_dict(towers["text"], strict=True)
    model.visual.load_state_dict(towers["visual"], strict=True)
    model = model.to(device).float().eval()
    mean, std = _normalize_from_preprocess(preprocess)
    return LoadedVLM(model, tok, mean, std, {"repo": p["repo"], "revision": p["revision"], "sha256": p["sha256"],
                                             "architecture_revision": arch["revision"]})  # fmt: skip


def load_pubmedclip(p: dict, device: str) -> LoadedVLM:
    """PubMedCLIP ViT-B/32 (official checkpoint, OpenAI-CLIP format, built with open_clip in float32;
    OpenAI CLIP preprocessing and BPE tokenizer, context 77)."""
    import open_clip
    from huggingface_hub import hf_hub_download
    from open_clip.model import build_model_from_openai_state_dict

    ckpt = Path(hf_hub_download(p["repo"], p["filename"], revision=p["revision"]))
    _check_sha(ckpt, p["sha256"], "PubMedCLIP checkpoint")
    state = torch.load(ckpt, map_location="cpu", weights_only=True)["state_dict"]
    model = build_model_from_openai_state_dict(state, cast_dtype=torch.float32).to(device).float().eval()
    preprocess = open_clip.image_transform(model.visual.image_size, is_train=False,
                                           mean=open_clip.OPENAI_DATASET_MEAN, std=open_clip.OPENAI_DATASET_STD)  # fmt: skip
    tok = open_clip.get_tokenizer("ViT-B-32")
    mean, std = _normalize_from_preprocess(preprocess)
    return LoadedVLM(model, tok, mean, std, {"repo": p["repo"], "revision": p["revision"], "sha256": p["sha256"]})


def load_unimed_clip(p: dict, device: str) -> LoadedVLM:
    """UniMed-CLIP ViT-B/16, rebuilt with stock open_clip as in the authors' ``model.py``.

    Vision: ViT-B/16 with QuickGELU. Text: BiomedBERT with an MLP projection and the CLS
    last-hidden-state pooler, context length 256. The checkpoint loads with ``strict=True`` after a
    pure key rename (``module.`` dropped, ``text_encoder.`` -> ``text.``). It is read with
    ``weights_only=True``; numpy scalar and dtype reconstructors are allow-listed because the file
    stores numpy scalars in its metadata. Weights licence: CC-BY-NC-4.0.
    """
    import numpy as np
    from huggingface_hub import hf_hub_download
    from open_clip.model import CLIPTextCfg, CLIPVisionCfg, CustomTextCLIP
    from open_clip.tokenizer import HFTokenizer

    path = Path(hf_hub_download(p["repo"], p["filename"], revision=p["revision"]))
    _check_sha(path, p["sha256"], "UniMed-CLIP checkpoint")
    core = getattr(np, "_core", None) or np.core
    allowed = [(core.multiarray.scalar, "numpy.core.multiarray.scalar"), np.dtype]
    allowed += [getattr(np.dtypes, n) for n in dir(np.dtypes) if n.endswith("DType")]
    with torch.serialization.safe_globals(allowed):
        ck = torch.load(path, map_location="cpu", weights_only=True)
    sd = {}
    for k, v in ck["state_dict"].items():
        k = k[len("module.") :] if k.startswith("module.") else k
        if k.startswith("text_encoder."):
            k = "text." + k[len("text_encoder.") :]
        sd[k] = v
    tm = p["text_model"]
    model = CustomTextCLIP(
        embed_dim=int(p["embed_dim"]), quick_gelu=True,
        vision_cfg=CLIPVisionCfg(image_size=224, layers=12, width=768, patch_size=16),
        text_cfg=CLIPTextCfg(context_length=int(p["context_length"]), hf_model_name=tm, hf_tokenizer_name=tm,
                             hf_model_pretrained=False, hf_proj_type="mlp",
                             hf_pooler_type="cls_last_hidden_state_pooler"),
    )  # fmt: skip
    own = model.state_dict()
    # non-persistent buffers that some transformers versions do or do not serialise
    for k in [k for k in sd if k not in own and k.endswith("position_ids")]:
        sd.pop(k)
    for k in [k for k in own if k not in sd and k.endswith("position_ids")]:
        sd[k] = own[k]
    model.load_state_dict(sd, strict=True)
    model.eval()
    tok = HFTokenizer(tm, context_length=int(p["context_length"]))
    prov = {"repo": p["repo"], "revision": p["revision"], "sha256": p["sha256"], "licence": p["licence"]}
    return LoadedVLM(model.to(device), tok, tuple(p["mean"]), tuple(p["std"]), prov)


LOADERS = {"biomedclip": load_biomedclip, "open_pmc_clip": load_open_pmc_clip,
           "pubmedclip": load_pubmedclip, "unimed_clip": load_unimed_clip}  # fmt: skip


# ------------------------------------------------------------------------- token encoders
@dataclass
class TextBatch:
    """Text-tower output for K sentences."""

    tok: torch.Tensor  # [K, T, Dt] token states
    mask: torch.Tensor  # [K, T] bool, True = valid token
    emb: torch.Tensor  # [K, De] projected sentence embedding, L2-normalised

    def expand(self, n: int) -> TextBatch:
        """Repeat a single sentence for ``n`` samples."""
        if self.tok.shape[0] != 1:
            raise ValueError("expand() needs a single-sentence batch")
        return TextBatch(self.tok.expand(n, -1, -1), self.mask.expand(n, -1), self.emb.expand(n, -1))

    def to(self, device) -> TextBatch:
        return TextBatch(self.tok.to(device), self.mask.to(device), self.emb.to(device))


def resize_timm_trunk(trunk, size: int) -> None:
    """Set the input size of a timm ViT trunk (absolute position embeddings resampled by timm)."""
    ps = trunk.patch_embed.patch_size
    p = ps[0] if isinstance(ps, tuple) else ps
    if size % p:
        raise ValueError(f"input size {size} is not a multiple of the patch size {p}")
    if tuple(trunk.patch_embed.img_size) != (size, size):
        trunk.set_input_size(img_size=(size, size))


def resize_openclip_visual(visual, size: int) -> None:
    """Set the input size of an open_clip VisionTransformer (class token + grid position embedding,
    resampled with timm's ``resample_abs_pos_embed``, bicubic, antialiased)."""
    from timm.layers import resample_abs_pos_embed

    ps = visual.patch_size
    p = ps[0] if isinstance(ps, tuple) else ps
    if size % p:
        raise ValueError(f"input size {size} is not a multiple of the patch size {p}")
    old, new = tuple(visual.grid_size), (size // p, size // p)
    if old != new:
        pe = visual.positional_embedding.data[None]
        rs = resample_abs_pos_embed(pe, new_size=list(new), old_size=list(old), num_prefix_tokens=1)
        visual.positional_embedding = nn.Parameter(rs[0].contiguous())
        visual.grid_size, visual.image_size = new, (size, size)


class TokenEncoder(nn.Module):
    """Base class of the frozen encoders; subclasses set the attributes below."""

    name: str
    size: int
    grid: int
    img_channels: list[int]
    txt_dim: int
    emb_dim: int
    mean: tuple[float, ...]
    std: tuple[float, ...]

    def freeze(self) -> None:
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True):  # the encoder never leaves eval mode
        return super().train(False)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device


def _hf_text_feats(text, tokenizer, pad_id: int, texts: Sequence[str], device) -> TextBatch:
    """open_clip HF text tower: token states, validity mask and projected pooled embedding.
    Trailing padding is masked, so truncating it is exact."""
    tokens = tokenizer(list(texts)).to(device)
    attn = (tokens != pad_id).long()
    n = int(attn.sum(1).max())
    tokens, attn = tokens[:, :n], attn[:, :n]
    out = text.transformer(input_ids=tokens, attention_mask=attn)
    emb = F.normalize(text.proj(text.pooler(out, attn)).float(), dim=-1)
    return TextBatch(out.last_hidden_state.float(), attn.bool(), emb)


class OpenCLIPHFEncoder(TokenEncoder):
    """open_clip ``CustomTextCLIP`` with a timm ViT trunk and an HF text tower (BiomedCLIP, Open-PMC-CLIP)."""

    def __init__(self, vlm: LoadedVLM, name: str, taps: Sequence[int], size: int = 224) -> None:
        super().__init__()
        m = vlm.model
        self.name, self.size, self.taps = name, int(size), list(taps)
        self.trunk = m.visual.trunk
        self.text = m.text
        self._tokenizer = vlm.tokenizer
        self.mean, self.std = vlm.mean, vlm.std
        self.provenance = vlm.provenance
        resize_timm_trunk(self.trunk, self.size)
        ps = self.trunk.patch_embed.patch_size
        self.grid = self.size // (ps[0] if isinstance(ps, tuple) else ps)
        self.img_channels = [int(self.trunk.embed_dim)] * len(self.taps)
        self.txt_dim = int(self.text.config.hidden_size)
        with torch.no_grad():
            self.emb_dim = int(self.text.proj(torch.zeros(1, self.txt_dim, device=self.device)).shape[-1])
        self.pad_id = int(self.text.config.pad_token_id)
        self.freeze()

    @torch.no_grad()
    def image_feats(self, x: torch.Tensor) -> list[torch.Tensor]:
        return self.trunk.forward_intermediates(x, indices=self.taps, output_fmt="NCHW", intermediates_only=True)

    @torch.no_grad()
    def text_feats(self, texts: Sequence[str]) -> TextBatch:
        return _hf_text_feats(self.text, self._tokenizer, self.pad_id, texts, self.device)


class OpenAICLIPEncoder(TokenEncoder):
    """open_clip ``CLIP`` built from an OpenAI-format state dict (PubMedCLIP ViT-B/32)."""

    def __init__(self, vlm: LoadedVLM, name: str, taps: Sequence[int], size: int = 224) -> None:
        super().__init__()
        m = vlm.model
        self.name, self.size, self.taps = name, int(size), list(taps)
        self.visual = m.visual
        self.token_embedding, self.positional_embedding = m.token_embedding, m.positional_embedding
        self.transformer, self.ln_final, self.text_projection = m.transformer, m.ln_final, m.text_projection
        self.register_buffer("attn_mask", m.attn_mask.clone(), persistent=False)
        self._tokenizer = vlm.tokenizer
        self.mean, self.std = vlm.mean, vlm.std
        self.provenance = vlm.provenance
        resize_openclip_visual(self.visual, self.size)
        ps = self.visual.patch_size
        self.grid = self.size // (ps[0] if isinstance(ps, tuple) else ps)
        width = int(self.visual.conv1.out_channels)
        self.img_channels = [width] * len(self.taps)
        self.txt_dim = int(self.ln_final.normalized_shape[0])
        tp = self.text_projection
        self.emb_dim = int(tp.out_features if isinstance(tp, nn.Linear) else tp.shape[1])
        self.freeze()

    @torch.no_grad()
    def image_feats(self, x: torch.Tensor) -> list[torch.Tensor]:
        out = self.visual.forward_intermediates(x, indices=self.taps, intermediates_only=True, output_fmt="NCHW")
        return out["image_intermediates"]

    @torch.no_grad()
    def text_feats(self, texts: Sequence[str]) -> TextBatch:
        tokens = self._tokenizer(list(texts)).to(self.device)
        cast = self.transformer.get_cast_dtype()
        x = self.token_embedding(tokens).to(cast) + self.positional_embedding.to(cast)
        x = self.ln_final(self.transformer(x, attn_mask=self.attn_mask))
        eot = tokens.argmax(dim=-1)  # the end-of-text token has the highest id in CLIP's BPE vocabulary
        pooled = x[torch.arange(x.shape[0], device=x.device), eot]
        tp = self.text_projection
        emb = F.normalize((tp(pooled) if isinstance(tp, nn.Linear) else pooled @ tp).float(), dim=-1)
        valid = torch.arange(tokens.shape[1], device=tokens.device)[None] <= eot[:, None]
        n = int(eot.max()) + 1
        return TextBatch(x[:, :n].float(), valid[:, :n], emb)


class UniMedCLIPEncoder(TokenEncoder):
    """UniMed-CLIP ViT-B/16 (open_clip VisionTransformer + BiomedBERT HF text tower)."""

    def __init__(self, vlm: LoadedVLM, name: str, taps: Sequence[int], size: int = 224) -> None:
        super().__init__()
        m = vlm.model
        self.name, self.size, self.taps = name, int(size), list(taps)
        self.visual, self.text, self._tokenizer = m.visual, m.text, vlm.tokenizer
        self.mean, self.std = vlm.mean, vlm.std
        resize_openclip_visual(self.visual, self.size)
        ps = self.visual.patch_size
        self.grid = self.size // (ps[0] if isinstance(ps, tuple) else ps)
        self.img_channels = [int(self.visual.conv1.out_channels)] * len(self.taps)
        self.txt_dim = int(self.text.config.hidden_size)
        with torch.no_grad():
            self.emb_dim = int(self.text.proj(torch.zeros(1, self.txt_dim)).shape[-1])
        self.pad_id = int(self.text.config.pad_token_id)
        self.provenance = vlm.provenance
        self.freeze()

    @torch.no_grad()
    def image_feats(self, x: torch.Tensor) -> list[torch.Tensor]:
        out = self.visual.forward_intermediates(x, indices=self.taps, intermediates_only=True, output_fmt="NCHW")
        return out["image_intermediates"]

    @torch.no_grad()
    def text_feats(self, texts: Sequence[str]) -> TextBatch:
        return _hf_text_feats(self.text, self._tokenizer, self.pad_id, texts, self.device)


ENCODER_KIND = {"biomedclip": OpenCLIPHFEncoder, "open_pmc_clip": OpenCLIPHFEncoder,
                "pubmedclip": OpenAICLIPEncoder, "unimed_clip": UniMedCLIPEncoder}  # fmt: skip


def build_encoder(vlm: str, pins: dict, taps: Sequence[int], size: int, device: str) -> TokenEncoder:
    """Frozen token encoder of one VLM at input size ``size``, reading blocks ``taps`` (0-based)."""
    if vlm not in ENCODER_KIND:
        raise ValueError(f"unknown VLM {vlm!r}; expected one of {VLM_NAMES}")
    loaded = LOADERS[vlm](pins[vlm], device)
    if vlm != "pubmedclip":
        check_text_model(pins)
    return ENCODER_KIND[vlm](loaded, vlm, taps, size).to(device)


def fingerprint(module: torch.nn.Module) -> str:
    """sha256 over all parameter and buffer values; used to verify that training leaves the VLM unchanged."""
    h = hashlib.sha256()
    for n, t in [*module.named_parameters(), *module.named_buffers()]:
        h.update(n.encode())
        h.update(t.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()
