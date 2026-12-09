"""The MedCLIPSeg benchmark data (Hugging Face dataset ``TahaKoleilat/MedCLIPSeg``).

Folder layout per dataset::

    <root>/<dataset>/Train_Folder/{img,label}
    <root>/<dataset>/Val_Folder/{img,label}
    <root>/<dataset>/Test_Folder/{img,label}
    <root>/<dataset>/Prompts_Folder/{Train_text,Val_text,Test_text_original}.xlsx

Each prompt file has the columns ``Image``, ``Description`` and ``Ground Truth``. Reference masks
are read only as training targets, for decisions on source validation data and for scoring;
inference never reads them.

The data root is taken from the environment variable ``REFORM_DATA_ROOT`` (default ``data/medclipseg``
inside the working directory).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

# Benchmark groups (MedCLIPSeg, Table 2): source dataset and its unseen target datasets, in column order.
GROUPS: dict[str, tuple[str, list[str]]] = {
    "breast_us": ("BUSI", ["BUSBRA", "BUSUC", "BUID", "UDIAT"]),
    "polyp": ("Kvasir", ["ColonDB", "ClinicDB", "CVC300", "BKAI"]),
    "brain_mri": ("BTMRI", ["BRISC"]),
    "skin": ("ISIC", ["UWaterlooSkinCancer"]),
}
COLUMNS: list[str] = [d for s, t in GROUPS.values() for d in [s, *t]]
SOURCES: tuple[str, ...] = ("BUSI", "Kvasir", "ISIC", "BTMRI")
TARGETS: dict[str, list[str]] = {s: t for s, t in GROUPS.values()}
SPLIT_DIRS = {"train": "Train_Folder", "val": "Val_Folder", "test": "Test_Folder"}


def data_root() -> Path:
    """Root folder of the benchmark data (``REFORM_DATA_ROOT``)."""
    return Path(os.environ.get("REFORM_DATA_ROOT", "data/medclipseg"))


@dataclass(frozen=True)
class BenchSample:
    """One image of the benchmark with its sentence and file paths."""

    dataset: str
    split: str
    image_name: str
    mask_name: str
    text: str
    image_path: Path
    mask_path: Path

    @property
    def sample_id(self) -> str:
        """Stable identifier ``<dataset>/<split>/<image stem>``; it also seeds the random patches."""
        return f"{self.dataset}/{self.split}/{Path(self.image_name).stem}"


def prompt_file(dataset: str, split: str, root: Path | None = None) -> Path:
    """Path of the prompt spreadsheet of one split (test sentences: ``Test_text_original.xlsx``)."""
    pdir = (root or data_root()) / dataset / "Prompts_Folder"
    if split == "train":
        return pdir / "Train_text.xlsx"
    if split == "val":
        return pdir / "Val_text.xlsx"
    return pdir / "Test_text_original.xlsx"


def read_split(dataset: str, split: str, root: Path | None = None) -> list[BenchSample]:
    """Samples of one split, sorted by image name (as in MedCLIPSeg's loader).

    Whitespace in the sentences is normalised to single spaces. Raises if any listed file is missing.
    """
    import pandas as pd

    root = root or data_root()
    df = pd.read_excel(prompt_file(dataset, split, root))
    base = root / dataset / SPLIT_DIRS[split]
    out = [
        BenchSample(
            dataset=dataset,
            split=split,
            image_name=str(r["Image"]),
            mask_name=str(r["Ground Truth"]),
            text=" ".join(str(r["Description"]).split()),
            image_path=base / "img" / str(r["Image"]),
            mask_path=base / "label" / str(r["Ground Truth"]),
        )
        for _, r in df.iterrows()
    ]
    out.sort(key=lambda s: s.image_name)
    missing = [s for s in out if not s.image_path.exists() or not s.mask_path.exists()]
    if missing:
        raise FileNotFoundError(f"{dataset}/{split}: {len(missing)} files missing, e.g. {missing[0]}")
    return out


def load_rgb(path: Path) -> np.ndarray:
    """uint8 RGB image, H x W x 3 (greyscale images are replicated to three channels)."""
    im = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if im is None:
        raise OSError(f"cannot read image {path}")
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def load_mask(path: Path) -> np.ndarray:
    """Boolean reference mask, binarised as in MedCLIPSeg's evaluator (grey value > 127)."""
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise OSError(f"cannot read mask {path}")
    return m > 127


def reference_mask(dataset: str, split: str, mask_name: str, root: Path | None = None) -> np.ndarray:
    """Reference mask of one image by file name."""
    return load_mask((root or data_root()) / dataset / SPLIT_DIRS[split] / "label" / mask_name)
