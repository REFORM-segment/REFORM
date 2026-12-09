"""Training of one plug-in (one VLM and one source dataset) on the source TRAINING split only.

The VLM's image and text towers are frozen; their parameter fingerprint is checked before and after
training. Per step, a batch of random patches (``augment.augment_patch``, then the modality-specific
augmentation) and their sentences (original, a word-dropout paraphrase, or a clue-dropout rewrite;
the whole text is dropped with probability ``p_text_drop``) is fed through the frozen VLM and the
plug-in.

Loss = segmentation loss (0.5 BCE + 0.5 soft Dice, on the valid patch pixels) on the main output
+ ``aux_weight`` x the same on the auxiliary token-grid output
+ ``presence_weight`` x BCE of the presence head (samples with dropped text excluded)
+ ``reliability_weight`` x BCE of the reliability head against the detached squared error of the main
output. Gradients of the reliability head are clipped separately, so it never rescales the
segmentation gradients. AdamW with linear warm-up and cosine decay; mixed precision (float16).

Checkpoints: ``best.pt`` (highest source-validation proxy: one whole-image view at S x S, per-image
expected-Dice cut, presence gate; evaluated every ``val_every`` epochs; ties keep the earlier epoch)
and ``last.pt``. Only the plug-in's parameters are saved.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import time
import zlib
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from reform.augment import AugConfig, apply_modality_aug, augment_patch
from reform.data import load_mask, load_rgb, read_split
from reform.decision import medclipseg_dsc, per_image_mask
from reform.encoders import build_encoder, fingerprint
from reform.plugin import build_plugin
from reform.text import clue_dropout, word_dropout_variants


def _cap(img: np.ndarray, mask: np.ndarray, max_side: int):
    """Downscale so the long side is <= max_side (image: area, mask: nearest)."""
    h, w = mask.shape
    f = max_side / max(h, w)
    if f >= 1.0:
        return img, mask
    size = (max(1, round(w * f)), max(1, round(h * f)))
    return (cv2.resize(img, size, interpolation=cv2.INTER_AREA),
            cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0)  # fmt: skip


class PatchDataset(Dataset):
    """Random training patches; the random stream of sample i in epoch e is seeded by (seed, e, i)."""

    def __init__(self, samples, variants, aug: AugConfig, mean, std, seed: int, p_orig: float, p_drop: float,
                 modality_spec: dict | None = None, clue: dict | None = None, preload_max_side: int = 0):  # fmt: skip
        self.samples, self.variants, self.aug = samples, variants, aug
        self.mean, self.std = np.asarray(mean, np.float32), np.asarray(std, np.float32)
        self.seed, self.p_orig, self.p_drop, self.epoch = seed, p_orig, p_drop, 0
        self.modality_spec, self.clue = modality_spec, clue
        self.cache = None
        if preload_max_side:  # decoded once in the parent process; forked workers share the pages
            self.cache = [_cap(load_rgb(s.image_path), load_mask(s.mask_path), preload_max_side) for s in samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        s = self.samples[i]
        rng = np.random.default_rng((self.seed, self.epoch, i))
        img, mask = self.cache[i] if self.cache is not None else (load_rgb(s.image_path), load_mask(s.mask_path))
        im, m, co, valid = augment_patch(img, mask, rng, self.aug)
        if self.modality_spec:
            im = apply_modality_aug(im, valid, rng, self.modality_spec)
        im = (im - self.mean) / self.std
        text = s.text
        if self.clue and rng.random() < float(self.clue["p"]):
            text = clue_dropout(s.text, self.clue["style"], rng, self.clue["p_drop"])
        elif rng.random() >= self.p_orig and self.variants.get(text):
            text = self.variants[text][int(rng.integers(len(self.variants[text])))]
        return {"image": torch.from_numpy(im.transpose(2, 0, 1).copy()), "mask": torch.from_numpy(m[None]),
                "coords": torch.from_numpy(co), "valid": torch.from_numpy(valid[None]), "text": text,
                "text_drop": torch.tensor(bool(rng.random() < self.p_drop)),
                "present": torch.tensor(float(mask.any()))}  # fmt: skip


def seg_loss(logit, mask, valid):
    """0.5 x BCE + 0.5 x soft Dice over the valid pixels of each patch, averaged over the batch."""
    bce = F.binary_cross_entropy_with_logits(logit, mask, reduction="none")
    bce = (bce * valid).sum((1, 2, 3)) / valid.sum((1, 2, 3)).clamp_min(1.0)
    p = torch.sigmoid(logit) * valid
    inter = (p * mask).sum((1, 2, 3))
    dice = 1.0 - (2 * inter + 1.0) / (p.sum((1, 2, 3)) + mask.sum((1, 2, 3)) + 1.0)
    return (0.5 * bce + 0.5 * dice).mean()


class ValProxy:
    """Batched single-view validation for checkpoint selection: images resized once to S x S, reference
    masks resized (nearest) to S x S; per-image expected-Dice cut + presence gate; mean Dice (%).
    A proxy only (no patch fusion, S x S resolution)."""

    def __init__(self, samples, S: int, batch: int = 32) -> None:
        self.S, self.batch = S, batch
        self.x, self.gt, self.text = [], [], []
        for s in samples:
            img, gt = load_rgb(s.image_path), load_mask(s.mask_path)
            self.x.append(cv2.resize(img, (S, S), interpolation=cv2.INTER_LINEAR))
            self.gt.append(cv2.resize(gt.astype(np.uint8), (S, S), interpolation=cv2.INTER_NEAREST) > 0)
            self.text.append(s.text)

    @torch.no_grad()
    def __call__(self, model, device) -> dict:
        model.eval()
        S = self.S
        mu = torch.tensor(model.enc.mean, device=device)[None, :, None, None]
        sd = torch.tensor(model.enc.std, device=device)[None, :, None, None]
        u = (torch.arange(S, device=device) + 0.5) / S
        co1 = torch.stack(torch.meshgrid(u, u, indexing="xy"))[None]
        ds = []
        for i in range(0, len(self.x), self.batch):
            xb = torch.from_numpy(np.stack(self.x[i : i + self.batch]).astype(np.float32) / 255.0).to(device)
            xb = (xb.permute(0, 3, 1, 2) - mu) / sd
            tb = model.encode_text(self.text[i : i + self.batch])
            with torch.autocast("cuda", dtype=torch.float16, enabled=str(device).startswith("cuda")):
                o = model(xb, co1.expand(xb.shape[0], -1, -1, -1), tb)
            pr = torch.sigmoid(o["logit"].float())[:, 0].cpu().numpy()
            pz = torch.sigmoid(o["presence"].float()).cpu().numpy()
            for j in range(pr.shape[0]):
                m, _ = per_image_mask(pr[j])
                if pz[j] < 0.5:
                    m = np.zeros_like(m)
                ds.append(medclipseg_dsc(self.gt[i + j], m))
        model.train()
        return {"val_proxy_dsc": float(np.mean(ds) * 100.0) if ds else float("nan")}


def _public_config(c: dict) -> dict:
    """The configuration sections stored inside a checkpoint."""
    return {k: c[k] for k in ("encoder", "model", "train") if k in c}


def train_plugin(c: dict, pins: dict, vlm: str, source: str, out: Path, *, n_fuse: int, device: str = "cuda",
                 max_steps: int = 0, val_limit: int = 0) -> dict:  # fmt: skip
    """Train one plug-in; writes ``best.pt``, ``last.pt``, ``train_meta.json`` and ``train_log.jsonl`` to ``out``."""
    tr = c["train"]
    model_cfg = {**c["model"], "n_fuse": int(n_fuse)}
    seed = int(tr["seed"])
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002
    torch.backends.cudnn.benchmark = True
    cuda = str(device).startswith("cuda")
    out.mkdir(parents=True, exist_ok=True)

    enc = build_encoder(vlm, pins, c["encoder"]["taps"], c["encoder"]["size"], device)
    fp0 = fingerprint(enc)
    model = build_plugin(enc, model_cfg).to(device)
    params = model.trainable_parameters()
    rel_ids = {id(p) for p in model.rel_head.parameters()} if model.rel_head is not None else set()
    seg_params = [p for p in params if id(p) not in rel_ids]
    rel_params = [p for p in params if id(p) in rel_ids]
    n_train = sum(p.numel() for p in params)
    n_frozen = sum(p.numel() for p in enc.parameters())

    train = read_split(source, "train")
    val = read_split(source, "val")
    if val_limit:
        val = val[:val_limit]
    tx = tr["text"]
    variants = {s.text: word_dropout_variants(s.text, tx["n_variants"], tx["p_word_drop"], seed=zlib.crc32(s.text.encode()))
                for s in train}  # fmt: skip
    aug = AugConfig(size=model.size, min_area=tr["aug"]["min_area"], p_full=tr["aug"]["p_full"])
    spec = tr["dg_aug"][tr["modality"][source]] if tr.get("dg_aug") else None
    clue = {**tx["clue_dropout"], "style": tx["clue_dropout"]["style"][source]} if tx.get("clue_dropout") else None
    t_pre = time.time()
    ds = PatchDataset(train, variants, aug, enc.mean, enc.std, seed, tx["p_original"], tx["p_text_drop"],
                      spec, clue, int(tr.get("preload_max_side", 0)))  # fmt: skip
    t_pre = time.time() - t_pre
    ckpts = list(tr["checkpoint"])
    proxy = ValProxy(val, model.size) if "best" in ckpts else None
    dl = DataLoader(ds, batch_size=tr["batch"], shuffle=True, num_workers=tr["workers"], drop_last=True,
                    pin_memory=cuda, persistent_workers=tr["workers"] > 0)  # fmt: skip
    opt = torch.optim.AdamW(params, lr=tr["lr"], weight_decay=tr["weight_decay"])
    epochs = int(tr["epochs"][source])
    total = epochs * len(dl)
    warm = min(len(dl), int(tr["warmup_steps"]))
    scaler = torch.amp.GradScaler(enabled=cuda)
    meta = {"vlm": vlm, "source": source, "epochs": epochs, "steps_per_epoch": len(dl), "n_train_images": len(train),
            "n_trainable_params": n_train, "n_frozen_params": n_frozen, "encoder_fingerprint": fp0,
            "config_sha256": config_digest(c), "max_steps": max_steps, "size": model.size, "grid": model.grid, "n_fuse": int(n_fuse),
            "modality": tr["modality"][source], "dg_aug": spec is not None, "clue_dropout": clue is not None,
            "checkpoints": ckpts, "preload_seconds": round(t_pre, 1), "encoder_provenance": enc.provenance}  # fmt: skip
    (out / "train_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta), flush=True)
    log = open(out / "train_log.jsonl", "a")
    step, t0 = 0, time.time()
    best_val, best_ep = -1.0, None
    model.train()
    lw = tr["loss"]
    for ep in range(epochs):
        ds.epoch = ep
        run = {"loss": 0.0, "n": 0}
        for b in dl:
            f = step / max(1, warm) if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
            for g in opt.param_groups:
                g["lr"] = tr["lr"] * f
            x = b["image"].to(device, non_blocking=True)
            m = b["mask"].to(device, non_blocking=True)
            co = b["coords"].to(device, non_blocking=True)
            va = b["valid"].to(device, non_blocking=True)
            td = b["text_drop"].to(device)
            pr = b["present"].to(device)
            tb = model.encode_text(b["text"])
            with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
                o = model(x, co, tb, td)
            loss = seg_loss(o["logit"].float(), m, va) + lw["aux_weight"] * seg_loss(o["aux"].float(), m, va)
            keep = (~td).float()
            pl = F.binary_cross_entropy_with_logits(o["presence"].float(), pr, reduction="none")
            loss = loss + lw["presence_weight"] * (pl * keep).sum() / keep.sum().clamp_min(1.0)
            if "err_logit" in o:  # reliability head: inputs and target detached -> segmentation path unchanged
                tgt = (torch.sigmoid(o["logit"].detach().float()) - m) ** 2
                le = F.binary_cross_entropy_with_logits(o["err_logit"].float(), tgt, reduction="none")
                loss = loss + lw.get("reliability_weight", 1.0) * (le * va).sum() / va.sum().clamp_min(1.0)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(seg_params, tr["grad_clip"])
            if rel_params:
                torch.nn.utils.clip_grad_norm_(rel_params, tr["grad_clip"])
            scaler.step(opt)
            scaler.update()
            run["loss"] += loss.item()
            run["n"] += 1
            step += 1
            if max_steps and step >= max_steps:
                break
        rec = {"epoch": ep + 1, "step": step, "loss": run["loss"] / max(1, run["n"]), "elapsed_s": round(time.time() - t0, 1),
               "img_per_s": round(step * tr["batch"] / max(1e-9, time.time() - t0), 1)}  # fmt: skip
        last = ep + 1 == epochs or bool(max_steps and step >= max_steps)
        state = None
        if ((ep + 1) % tr["val_every"] == 0 or last) and proxy is not None:
            rec.update(proxy(model, device))
            if rec["val_proxy_dsc"] > best_val:  # strict: ties keep the earlier epoch
                best_val, best_ep = rec["val_proxy_dsc"], ep + 1
                state = {k: v for k, v in model.state_dict().items() if not k.startswith("enc.")}
                torch.save({"state": state, "vlm": vlm, "source": source, "epoch": ep + 1, "config": _public_config(c),
                            "val_proxy_dsc": best_val}, out / "best.pt")  # fmt: skip
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if state is None:
            state = {k: v for k, v in model.state_dict().items() if not k.startswith("enc.")}
        torch.save({"state": state, "vlm": vlm, "source": source, "epoch": ep + 1, "config": _public_config(c)}, out / "last.pt")
        if last:
            break
    fp1 = fingerprint(enc)
    meta.update({"encoder_fingerprint_after": fp1, "encoder_frozen_verified": fp0 == fp1, "train_seconds": time.time() - t0,
                 "final_epoch": ep + 1, "final_step": step, "best_epoch": best_ep,
                 "best_val_proxy_dsc": best_val if best_ep else None})  # fmt: skip
    (out / "train_meta.json").write_text(json.dumps(meta, indent=1))
    log.close()
    if fp0 != fp1:
        raise RuntimeError("encoder parameters changed during training")
    return meta


def config_digest(c: dict) -> str:
    """sha256 of the resolved configuration (recorded with every run)."""
    return hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest()
