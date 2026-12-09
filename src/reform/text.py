"""Label-free text layer: wording-independent clues, source-style rewriting and text augmentation.

``parse_clues`` turns a benchmark sentence into a structured record:

| field   | values                                                  |
|---------|---------------------------------------------------------|
| zones   | (vertical, horizontal) location zones                   |
| count   | integer                                                 |
| size    | tiny / small / medium / large                           |
| colour  | colour word                                             |
| shape   | shape word                                              |
| margin  | regular / irregular                                     |
| finding | benign / malignant / glioma / meningioma / pituitary    |
| normal  | the sentence states a normal image                      |

The record is the same however the sentence is worded. ``render`` writes the record back as one
sentence in the wording of a source dataset (Kvasir for polyps, BUSI for breast ultrasound, ISIC for
skin, BTMRI for brain MRI); clues that the sentence does not contain are left out, and a
normal-image statement is returned unchanged.

Text variants used by the method:

* ``T0``: the benchmark sentence as given;
* ``T1``: ``render(parse_clues(T0), style_of_source)``, the source-style rewrite.

At test time the prompt is chosen per image (``segmentator.predict``): T1 is used only when the
VLM's own text encoder finds it closer to the source training sentences than T0.

During training, ``clue_dropout`` renders the sentence with a random subset of clues removed, so the
plug-in learns to work when a clue is missing (target sentences often omit clues that the source
sentences always state), and ``word_dropout_variants`` provides word-dropout paraphrases.

Grammar provenance: the location patterns come from the four source datasets' training sentences;
the generic spatial fallback and the colour, shape, margin and finding vocabularies were written
with the training sentences of the source and target datasets in view (text only; no masks and no
test data). The benchmark sentences of two modalities were generated from the reference masks by
the benchmark authors; see ``docs/method.md``.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field

NUMBERS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
           "eight": 8, "nine": 9, "ten": 10}  # fmt: skip
NUMBER_WORDS = {v: k for k, v in NUMBERS.items()}
SIZES = ("tiny", "small", "medium", "large")
COLOURS = ("white", "yellow", "pink", "red", "brown", "black", "purple", "orange", "gray", "grey", "blue", "dark")
SHAPES = ("round", "circle", "circular", "oval", "ovoid", "square", "rectangle", "rectangular", "triangle",
          "triangular", "kidney", "octagon", "hexagon", "pentagon", "trapezoid", "polygon", "elongated",
          "lobulated", "star", "heart", "diamond", "crescent", "irregular-shaped")  # fmt: skip
FINDINGS = ("benign", "malignant", "glioma", "meningioma", "pituitary")
LOCATION_PATTERNS = (
    r"located in (?:the )?(?P<loc>.+?) of the image",  # Kvasir, ISIC
    r"\bat the (?P<loc>.+?)(?: in the |\.|$)",  # BUSI
    r"\bthe (?P<loc>(?:(?:top|bottom|upper|lower|left|right|center|centre|middle|central)[ ,]*)+) region",  # BTMRI
)
SPATIAL_RE = r"\b(upper|top|lower|bottom|left|right|center|centre|central|middle)\b"
NORMAL_PATTERNS = (r"\bno (?:tumou?r|polyp|lesion|mass|indication|abnormalit|sign|evidence|pathology|cause)",
                   r"\bnormal\b", r"\bhealthy\b", r"\bunremarkable\b", r"\bfree of\b",
                   r"\bwithout (?:any )?(?:abnormal|tumou?r|mass|lesion)")  # fmt: skip
NORMAL_LEXICON_RE = (r"\b(no|not|without|nothing|absence|absent|free of|normal|normality|healthy|"
                     r"unremarkable|clear|intact|negative|unaffected)\b")  # fmt: skip
CLUE_NAMES = ("location", "count", "size", "colour", "shape", "margin", "finding")

# Words that word dropout never removes, so that the meaning "no lesion" survives.
PROTECTED = {
    "no", "not", "without", "normal", "healthy", "unremarkable", "absent", "clear", "free",
    "none", "negative", "nothing", "lack", "lacks", "devoid",
}  # fmt: skip


@dataclass(frozen=True)
class Clues:
    """Structured, wording-independent content of one sentence (``text`` is the lower-cased input)."""

    text: str
    normal: bool = False
    zones: tuple[tuple[str | None, str | None], ...] = ()
    count: int | None = None
    size: str | None = None
    colour: str | None = None
    shape: str | None = None
    margin: str | None = None
    finding: str | None = None
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        """JSON-serialisable form (without the text)."""
        return {"normal": self.normal, "zones": [list(z) for z in self.zones], "count": self.count, "size": self.size,
                "colour": self.colour, "shape": self.shape, "margin": self.margin, "finding": self.finding}  # fmt: skip


def zone_of(part: str) -> tuple[str | None, str | None] | None:
    """(vertical, horizontal) zone from words such as 'top left', 'center right' or 'center'.

    'center' or 'middle' fills whichever axis is otherwise unspecified. Returns None without
    spatial words.
    """
    v = h = None
    mid = False
    for t in re.findall(r"\b(top|upper|bottom|lower|left|right|centre|center|middle|central)\b", part):
        if t in ("top", "upper"):
            v = "top"
        elif t in ("bottom", "lower"):
            v = "bottom"
        elif t in ("left", "right"):
            h = t
        else:
            mid = True
    if mid:
        if v is None and h is None:
            v = h = "center"
        elif v is None:
            v = "center"
        elif h is None:
            h = "center"
    return (v, h) if (v or h) else None


def _zones(t: str) -> tuple[tuple[str | None, str | None], ...]:
    """Location zones: the source-dataset patterns first, then the generic spatial-word fallback."""
    for pat in LOCATION_PATTERNS:
        m = re.search(pat, t)
        if m:
            zs = [z for part in m.group("loc").split(",") if (z := zone_of(part)) is not None]
            if zs:
                return tuple(zs)
    toks = re.findall(SPATIAL_RE, t.replace("-", " "))
    z = zone_of(" ".join(toks)) if toks else None
    return (z,) if z is not None else ()


def parse_clues(text: str) -> Clues:
    """Parse one sentence into its clues (first match per field)."""
    t = " ".join(str(text).lower().split())
    words = re.findall(r"[a-z][a-z\-]*", t)
    zones = _zones(t)
    count = next((NUMBERS[w] for w in words if w in NUMBERS), None)
    size = next((w for w in words if w in SIZES), None)
    colour = next((w for w in words if w in COLOURS), None)
    shape = None
    for w in words:
        base = w[: -len("-shaped")] if w.endswith("-shaped") else w
        if base in SHAPES and base != "irregular-shaped":
            shape = base
            break
    margin = next((w for w in words if w in ("regular", "irregular")), None)
    finding = next((w for w in words if w in FINDINGS), None)
    normal = not zones and (any(re.search(p, t) for p in NORMAL_PATTERNS) or re.search(NORMAL_LEXICON_RE, t) is not None)
    return Clues(t, normal, zones, count, size, colour, shape, margin, finding)


def _loc(zones, sep: str = ", ") -> str:
    parts = []
    for v, h in zones:
        if v == "center" and h == "center":
            parts.append("center")
        else:
            parts.append(" ".join(x for x in (v, h) if x))
    return sep.join(parts)


def render(c: Clues, style: str, drop: frozenset[str] | set[str] = frozenset()) -> str:
    """Source-style sentence from the clues; ``drop`` names clues to leave out.

    A normal-image statement, or a sentence with no parsed clue at all, is returned unchanged.
    ``style`` is one of ``polyp`` (Kvasir), ``skin`` (ISIC), ``breast`` (BUSI), ``brain`` (BTMRI).
    """
    if c.normal or not (c.zones or c.count or c.size or c.colour or c.shape or c.margin or c.finding):
        return c.text

    def g(name):
        return None if name in drop else getattr(c, name)

    zones = () if "location" in drop else c.zones
    loc = _loc(zones)
    n = g("count")
    cnt = NUMBER_WORDS.get(n) if n else None
    if style == "polyp":  # Kvasir: "one small white round polyp, located in left of the image"
        head = " ".join(x for x in (cnt, g("size"), g("colour"), g("shape"), "polyp") if x)
        return head + (f", located in {loc} of the image" if loc else "")
    if style == "skin":  # ISIC: "one large brown oval skin melanoma ... located in center of the image"
        head = " ".join(x for x in (cnt, g("size"), g("colour"), g("shape"), "skin melanoma") if x)
        return head + (f" located in {loc} of the image" if loc else "")
    if style == "breast":  # BUSI: "one small circle-shaped irregular tumor at the top in the breast ultrasound image."
        shp = f"{g('shape')}-shaped" if g("shape") else None
        noun = "tumors" if (n or 1) > 1 else "tumor"
        head = " ".join(x for x in (cnt, g("size"), shp, g("margin"), g("finding"), noun) if x)
        return head + (f" at the {loc}" if loc else "") + " in the breast ultrasound image."
    if style == "brain":  # BTMRI: "a meningioma tumor is visible in the center left region"
        f = g("finding")
        head = f"a {f} tumor is visible" if f else "a tumor is visible"
        return head + (f" in the {_loc(zones, ' and ')} region" if loc else "")
    raise ValueError(f"unknown text style {style!r}")


def clue_dropout(text: str, style: str, rng, p_drop: dict) -> str:
    """Training-time text augmentation: render with each clue independently dropped with probability
    ``p_drop[name]`` (``p_drop['other']`` for clues not listed)."""
    c = parse_clues(text)
    if c.normal:
        return c.text
    drop = {k for k in CLUE_NAMES if rng.random() < float(p_drop.get(k, p_drop.get("other", 0.0)))}
    return render(c, style, frozenset(drop))


def word_dropout_variants(text: str, n: int, p: float, seed: int) -> list[str]:
    """``n`` variants of ``text`` with each word dropped with probability ``p`` (protected words are kept)."""
    rng = random.Random(seed)
    words = text.split()
    out: list[str] = []
    for _ in range(n):
        kept = [
            w for w in words
            if re.sub(r"[^a-z]", "", w.lower()) in PROTECTED or rng.random() >= p
        ]  # fmt: skip
        out.append(" ".join(kept) if kept else text)
    return out


def size_priors(sources, read_split, load_mask) -> dict:
    """Mask-area priors per stated size word, from SOURCE training data only.

    For each source dataset: every training sentence's size word (tiny/small/medium/large) and the
    lesion area of its training mask as a fraction of the image; the 5/50/95 % quantiles per word.
    Used by the size rule of the decision layer and by size-word patch weighting.
    """
    import numpy as np

    out = {}
    for src in sources:
        fr: dict[str, list[float]] = {}
        for s in read_split(src, "train"):
            c = parse_clues(s.text)
            if c.size is None:
                continue
            m = load_mask(s.mask_path)
            if not m.any():
                continue
            fr.setdefault(c.size, []).append(float(m.mean()))
        out[src] = {w: {"n": len(v), "q05": float(np.quantile(v, 0.05)), "q50": float(np.quantile(v, 0.5)),
                        "q95": float(np.quantile(v, 0.95))} for w, v in sorted(fr.items())}  # fmt: skip
    return {"split": "Train_Folder (sources only)", "priors": out}
