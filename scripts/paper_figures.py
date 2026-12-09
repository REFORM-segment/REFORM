#!/usr/bin/env python
"""Redraw the data figures of the paper from the files in ``reference/`` (CPU, about one minute).

* ``fig_three_facts``: (a) REFORM minus the MedCLIPSeg re-run per test set and for the means (paired bootstrap,
  Holm correction); (b) gain of multi-patch fusion over one whole-image view per modality; (c) the ensemble with and
  without the count and location rules, against MedCLIPSeg.
* ``fig_development``: development path of the Open-PMC-CLIP plug-in, then the ensemble.
* ``fig_curves_input_size``, ``fig_curves_ablations``, ``fig_curves_plugin_size``, ``fig_training_time``: training
  curves and training times (``reference/archive/training_runs``).

The method figures are drawings, and the qualitative figure needs images and masks (``scripts/qualitative_panel.py``).
Needs matplotlib (``pip install -r requirements/figures.txt``).

Usage::

    python scripts/paper_figures.py --out results/paper/figures
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))
from paper_tables import figure_bootstraps, series  # noqa: E402

from reform.data import COLUMNS, SOURCES  # noqa: E402
from reform.stats import TARGETS, holm, paired_vs  # noqa: E402

# ---- style -----------------------------------------------------------------------------------------------------------
SURFACE, INK, INK2, MUTED, GRID = "#ffffff", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
VLMS = ["biomedclip", "open_pmc_clip", "unimed_clip", "pubmedclip"]
VN = {"biomedclip": "BiomedCLIP", "open_pmc_clip": "Open-PMC-CLIP", "unimed_clip": "UniMed-CLIP", "pubmedclip": "PubMedCLIP"}
VC = {"biomedclip": "#2a78d6", "open_pmc_clip": "#eb6834", "unimed_clip": "#1baf7a", "pubmedclip": "#eda100"}
VM = {"biomedclip": "o", "open_pmc_clip": "s", "unimed_clip": "^", "pubmedclip": "D"}
ENS, MED = "#6250d6", "#7a7974"
ABL = {"full": INK, "nodg": "#e87ba4", "noclue": "#008300", "native": INK2}
SRC = ["BUSI", "Kvasir", "BTMRI", "ISIC"]
MOD = {"BUSI": "breast ultrasound", "Kvasir": "colonoscopy", "BTMRI": "brain MRI", "ISIC": "dermoscopy"}
MODS = {"Breast US": ["BUSI", "BUSBRA", "BUSUC", "BUID", "UDIAT"], "Colonoscopy": ["Kvasir", "ColonDB", "ClinicDB", "CVC300", "BKAI"],
        "Brain MRI": ["BTMRI", "BRISC"], "Dermoscopy": ["ISIC", "UWaterlooSkinCancer"]}  # fmt: skip
MODC = {"Breast US": "#2a78d6", "Colonoscopy": "#eb6834", "Brain MRI": "#1baf7a", "Dermoscopy": "#eda100"}
LAB = {"UWaterlooSkinCancer": "UWaterloo", "ColonDB": "CVC-ColonDB", "ClinicDB": "CVC-ClinicDB", "CVC300": "CVC-300", "Kvasir": "Kvasir-SEG"}
W2 = 6.9  # figure width (inches)
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.5, "axes.axisbelow": True, "lines.linewidth": 1.2, "lines.markersize": 3.5,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "pdf.fonttype": 42, "ps.fonttype": 42, "legend.frameon": False, "axes.titleweight": "bold",
})  # fmt: skip

# Rows of reference/archive/development_results.csv used by the figures.
FUSION_VS_SINGLE = {"open_pmc_clip": (32, 38), "biomedclip": (66, 72), "unimed_clip": (100, 106), "pubmedclip": (134, 140)}
DEVELOPMENT = [  # (label, row id): Open-PMC-CLIP from the first evaluated configuration to the final plug-in, then the ensemble
    ("one whole-image view,\nthreshold 0.5", 22), ("+ multi-patch fusion\n(12 patches)", 19), ("+ per-image\nDice threshold", 21),
    ("retrained: augmentation,\nclue dropout, larger input", 50), ("+ best-validation\ncheckpoint", 31),
    ("+ tuned fusion,\nlearned reliability", 32), ("+ calibration", 33), ("+ presence gate,\ncount & location rules", 35),
    ("+ source-style\nprompt rewrite", 43), ("deeper plug-in, patch policy\nper modality, per-image prompt", 169),
    ("+ ensemble of\nfour VLMs", 260),
]  # fmt: skip


def save(fig, out: Path, name: str):
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out / f"{name}.pdf")


def published_medclipseg(ref: Path) -> dict:
    pub = pd.read_csv(ref / "published_table2.csv")
    row = pub[pub.method.str.startswith("MedCLIPSeg")].iloc[0]
    names = dict(zip(COLUMNS, ["BUSI", "BUSBRA", "BUSUC", "BUID", "UDIAT", "Kvasir-SEG", "ColonDB", "ClinicDB", "CVC300", "BKAI",
                               "BTMRI", "BRISC", "ISIC", "UWaterloo"]))  # fmt: skip
    v = {c: float(row[names[c]]) for c in COLUMNS}
    v["mean10"], v["mean14"] = np.mean([v[c] for c in TARGETS]), np.mean([v[c] for c in COLUMNS])
    return v


def paired(ref: Path):
    """Ensemble minus the MedCLIPSeg re-run: per test set, means, and Holm decisions (bootstrap p-values)."""
    ens = series(pd.read_csv(ref / "results/ensemble/per_image_dsc.csv.gz", dtype={"stem": str}))
    m = pd.read_csv(ref / "medclipseg_rerun/per_image_dsc.csv", dtype={"stem": str})
    mcs = {d: pd.Series(g.dsc.to_numpy(float), index=g.stem.astype(str)) for d, g in m.groupby("dataset")}
    A = {d: ens[d].loc[sorted(ens[d].index)].to_numpy(float) for d in COLUMNS}
    B = {d: mcs[d].loc[sorted(ens[d].index)].to_numpy(float) for d in COLUMNS}
    full = paired_vs(A, B, TARGETS, COLUMNS)
    t9, a13 = [d for d in TARGETS if d != "CVC300"], [d for d in COLUMNS if d != "CVC300"]
    no_cvc = paired_vs(A, B, t9, a13)
    sig = {d: v["significant_holm_0.05"] for d, v in holm({d: x["p_two_sided"] for d, x in full["per_dataset"].items()}).items()}
    means = [("Mean 14", full["mean_all_sets"]), ("Mean 9, no CVC-300", no_cvc["mean_targets"]), ("Mean 10", full["mean_targets"])]
    return full["per_dataset"], sig, means


def fig_three_facts(ref: Path, out: Path):
    med = published_medclipseg(ref)
    df = pd.read_csv(ref / "results/ensemble/per_image_dsc.csv.gz", dtype={"stem": str})
    fb = figure_bootstraps(series(df, "full"), series(df, "cal"))
    dev = pd.read_csv(ref / "archive/development_results.csv").set_index("id")
    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.75), gridspec_kw={"width_ratios": [1.25, 1.0, 0.8]})

    ax = axes[0]  # (a) paired difference to the MedCLIPSeg re-run
    per, sig, means = paired(ref)
    y, ticks, labs = 0, [], []
    for m, v in means:
        ax.hlines(y, *v["ci95"], color=ENS, lw=0.9)
        ax.hlines(y, *v["ci90"], color=ENS, lw=2.6)
        ax.plot(v["diff"], y, "D", color=ENS, ms=4)
        ticks.append(y), labs.append(m)
        y += 1
    ax.vlines(-2, -0.6, y - 0.4, color=INK2, lw=0.9, ls=":")
    ax.text(-2.7, -0.35, "margin", fontsize=5, color=INK2, ha="right", va="center")
    y += 0.6
    for m in reversed(list(MODS)):
        for c in sorted(MODS[m], key=lambda c: -per[c]["diff"]):
            pt, (lo, hi) = per[c]["diff"], per[c]["ci95"]
            ax.errorbar(pt, y, xerr=[[pt - lo], [hi - pt]], fmt="o", color=MODC[m], mfc=MODC[m] if sig[c] else "white",
                        mec=MODC[m], ms=3.2, mew=0.9, lw=0.9, capsize=0)  # fmt: skip
            ticks.append(y), labs.append(LAB.get(c, c) + ("*" if c in SOURCES else "") + ("†" if c == "CVC300" else ""))
            y += 1
        y += 0.4
    ax.axvline(0, color=MED, lw=0.9, ls="--")
    ax.set_yticks(ticks, labs, fontsize=5.6)
    ax.set_xlabel("REFORM $-$ MedCLIPSeg re-run (Dice points)")
    ax.set_title("(a) The means hide a split", loc="left")
    ax.grid(axis="y", visible=False)
    ax.text(0.3, y - 0.9, "MedCLIPSeg", fontsize=5, color=MED, va="bottom")
    hs = [ax.plot([], [], "o", color=INK2, mfc=f, mec=INK2, ms=3.2, mew=0.9)[0] for f in (INK2, "white")]
    ax.legend(hs, ["Holm $p<0.05$", "not significant"], loc="lower right", fontsize=5, handletextpad=0.1, borderpad=0.2, labelspacing=0.2)
    ax.set_xlim(-14.5, 16.0)

    ax = axes[1]  # (b) fusion gain per modality
    for i, m in enumerate(MODS):
        g = []
        for k, v in enumerate(VLMS):
            fu, sv = FUSION_VS_SINGLE[v]
            gain = np.mean([float(dev.loc[fu, c]) - float(dev.loc[sv, c]) for c in MODS[m]])
            g.append(gain)
            ax.plot(i + (k - 1.5) * 0.1, gain, marker=VM[v], color=VC[v], ls="", ms=3.5, label=VN[v] if i == 0 else None)
        ax.hlines(np.mean(g), i - 0.3, i + 0.3, color=INK, lw=1.2)
    ax.axhline(0, color=MED, lw=0.8)
    ax.set_xticks(range(len(MODS)), ["Breast\nUS", "Colono-\nscopy", "Brain\nMRI", "Dermo-\nscopy"], fontsize=6)
    ax.set_ylabel("fusion $-$ single view (Dice points)")
    ax.set_title("(b) Fusion gain by modality", loc="left")
    ax.legend(fontsize=5.3, loc="upper right", handletextpad=0.2, borderpad=0.2, labelspacing=0.25)
    ax.set_ylim(-0.5, None)
    ax.grid(axis="x", visible=False)

    ax = axes[2]  # (c) with and without the count and location rules
    for i, k in enumerate(["mean10", "mean14"]):
        for off, d, fc, lab in ((-0.12, fb["without_rules"], "white", "no count/location rules"),
                                (0.12, fb["full"], ENS, "with the rules (final)")):  # fmt: skip
            pt, lo, hi = d[k]
            ax.errorbar(i + off, pt, yerr=[[pt - lo], [hi - pt]], fmt="o", mfc=fc, mec=ENS, color=ENS, ms=4, lw=1.0, capsize=0,
                        label=lab if i == 0 else None)  # fmt: skip
        ax.hlines(med[k], i - 0.3, i + 0.3, color=MED, lw=1.4, ls="--", label="MedCLIPSeg" if i == 0 else None)
    ax.set_xticks([0, 1], ["mean 10", "mean 14"])
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylabel("Dice (%)")
    ax.set_title("(c) The lead needs the rules", loc="left")
    ax.set_ylim(76.0, 84.0)
    ax.legend(fontsize=5.2, loc="lower right", handletextpad=0.3, borderpad=0.2, labelspacing=0.25)
    ax.grid(axis="x", visible=False)
    fig.tight_layout(w_pad=1.0)
    save(fig, out, "fig_three_facts")


def fig_development(ref: Path, out: Path):
    med = published_medclipseg(ref)
    dev = pd.read_csv(ref / "archive/development_results.csv").set_index("id")
    pts = [(lab, float(dev.loc[i, "mean10"]), float(dev.loc[i, "mean14"])) for lab, i in DEVELOPMENT]
    x = np.arange(len(pts))
    m10, m14 = np.array([p[1] for p in pts]), np.array([p[2] for p in pts])
    fig, ax = plt.subplots(figsize=(W2, 2.9))
    for a, b, lab in ((-0.5, 2.5, "first prototype"), (2.5, 8.5, "retrained plug-in"), (8.5, 9.5, "final plug-in"), (9.5, 10.5, "ensemble")):
        ax.axvspan(a, b, color="#f4f3ef" if lab in ("retrained plug-in", "ensemble") else "white", zorder=0)
        ax.text((a + b) / 2, 84.4, lab, ha="center", fontsize=5.8, color=INK2)
    ax.plot(x, m14, "-o", color=ENS, ms=3.5, label="mean 14 (all test sets)")
    ax.plot(x, m10, "--s", color=VC["open_pmc_clip"], ms=3.2, label="mean 10 (unseen targets)")
    for k, c in (("mean14", ENS), ("mean10", VC["open_pmc_clip"])):
        ax.axhline(med[k], color=c, lw=0.9, ls=":", alpha=0.8)
    ax.text(-0.4, med["mean14"] + 0.15, f"MedCLIPSeg, mean 14 ({med['mean14']:.2f})", fontsize=5.5, color=ENS)
    ax.text(-0.4, med["mean10"] + 0.15, f"MedCLIPSeg, mean 10 ({med['mean10']:.2f})", fontsize=5.5, color=VC["open_pmc_clip"])
    for i in range(1, len(pts)):
        ax.annotate(f"{m10[i] - m10[i - 1]:+.2f}", (x[i], m10[i]), textcoords="offset points", xytext=(0, -10), ha="center",
                    fontsize=5.3, color=INK2)  # fmt: skip
    ax.annotate(f"{m14[0]:.2f}", (x[0], m14[0]), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=5.5)
    ax.annotate(f"{m14[-1]:.2f}", (x[-1], m14[-1]), textcoords="offset points", xytext=(-9, 4), ha="right", fontsize=5.5)
    ax.annotate(f"{m10[0]:.2f}", (x[0], m10[0]), textcoords="offset points", xytext=(0, -10), ha="center", fontsize=5.5)
    ax.set_xticks(x, [p[0] for p in pts], rotation=35, ha="right", fontsize=5.4)
    ax.set_ylabel("Dice (%)")
    ax.set_xlim(-0.5, len(pts) - 0.5)
    ax.set_ylim(min(m10) - 2.0, 85.0)
    ax.legend(loc="lower right", fontsize=5.8)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, out, "fig_development")


NOTE = ("Validation proxy Dice = one whole-image view of the source validation split, used only to select the "
        "checkpoint (no patch fusion); the full pipeline scores higher.")  # fmt: skip
YL = "val. proxy Dice (%)"


def training_logs(ref: Path) -> pd.DataFrame:
    e = pd.read_csv(ref / "archive/training_runs/epochs.csv.gz")
    r = pd.read_csv(ref / "archive/training_runs/runs.csv")
    return e.merge(r[["configuration", "vlm", "source", "train_minutes"]].drop_duplicates(["configuration", "vlm", "source"]),
                   on=["configuration", "vlm", "source"])  # fmt: skip


def grid_curves(df, runs, styles, metric, title, note, out, name):
    fig, axes = plt.subplots(len(VLMS), len(SRC), figsize=(W2, 6.2), sharex="col")
    for i, v in enumerate(VLMS):
        for j, s in enumerate(SRC):
            ax = axes[i, j]
            for run, configs in runs.items():
                d = df[df.configuration.isin(configs) & (df.vlm == v) & (df.source == s)].dropna(subset=[metric])
                if d.empty:
                    continue
                ls, mk = styles[run]
                ax.plot(d.epoch, d[metric], color=VC[v], ls=ls, marker=mk, markevery=max(1, len(d) // 6), ms=2.8, lw=1.0, label=run)
            if i == 0:
                ax.set_title(f"{s} ({MOD[s]})")
            if j == 0:
                ax.set_ylabel(f"{VN[v]}\n{YL}", color=INK)
            if i == len(VLMS) - 1:
                ax.set_xlabel("epoch")
    handles = [Line2D([], [], color=INK2, ls=styles[r][0], marker=styles[r][1], ms=3, label=r) for r in runs]
    fig.legend(handles=handles, loc="upper center", ncol=len(runs), bbox_to_anchor=(0.5, 1.0))
    fig.suptitle(title, y=1.035, fontsize=8.5, fontweight="bold")
    fig.text(0.5, -0.01, note, ha="center", va="top", fontsize=6, color=INK2, wrap=True)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, out, name)


def fig_training(ref: Path, out: Path):
    df = training_logs(ref)
    a, b = "input size used for all results", "larger input size"
    d1 = df.copy()
    d1.loc[d1.configuration == "depth 2", "configuration"] = a
    d1.loc[d1.configuration == "depth 2, larger input", "configuration"] = b
    grid_curves(d1, {a: [a], b: [b]}, {a: ("-", "o"), b: ("--", "s")}, "val_proxy_dsc",
                "Validation proxy Dice per epoch at two encoder input sizes", NOTE, out, "fig_curves_input_size")  # fmt: skip

    d3 = df.copy()
    normal = {"biomedclip": "depth 2", "pubmedclip": "depth 2", "open_pmc_clip": "depth 4", "unimed_clip": "depth 4"}
    msk = np.logical_or.reduce([(d3.configuration == normal[v]) & (d3.vlm == v) for v in VLMS])
    d3.loc[msk, "configuration"] = "normal plug-ins"
    d3.loc[d3.configuration == "larger plug-in", "configuration"] = "larger plug-ins"
    grid_curves(d3, {"normal plug-ins": ["normal plug-ins"], "larger plug-ins": ["larger plug-ins"]},
                {"normal plug-ins": ("-", "o"), "larger plug-ins": ("--", "s")}, "val_proxy_dsc",
                "Validation proxy Dice per epoch, normal vs larger plug-ins",
                NOTE + " Larger = width 384, 12 heads, decoder 256-128-64-64, stem 64 (about 2.1-2.2x the parameters).",
                out, "fig_curves_plugin_size")  # fmt: skip

    runs = {"full model": ("depth 4", ABL["full"], "-", "o"),
            "no modality-specific augmentation": ("ablation: no modality-specific augmentation", ABL["nodg"], "--", "s"),
            "no clue dropout": ("ablation: no clue dropout", ABL["noclue"], "-.", "^"),
            "native encoder input size": ("ablation: native input size", ABL["native"], ":", "D")}  # fmt: skip
    fig, axes = plt.subplots(2, 4, figsize=(W2, 3.4), sharex="col")
    for j, s in enumerate(SRC):
        for i, (metric, lab) in enumerate((("val_proxy_dsc", YL), ("loss", "training loss"))):
            ax = axes[i, j]
            for name, (cfg, col, ls, mk) in runs.items():
                d = df[(df.configuration == cfg) & (df.vlm == "open_pmc_clip") & (df.source == s)].dropna(subset=[metric])
                ax.plot(d.epoch, d[metric], color=col, ls=ls, marker=mk, markevery=max(1, len(d) // 6), ms=2.8, lw=1.0, label=name)
            if i == 0:
                ax.set_title(f"{s} ({MOD[s]})")
            else:
                ax.set_xlabel("epoch")
            if j == 0:
                ax.set_ylabel(lab)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.04))
    fig.suptitle("Ablations of the Open-PMC-CLIP plug-in (depth 4): training curves", y=1.09, fontsize=8.5, fontweight="bold")
    fig.tight_layout()
    save(fig, out, "fig_curves_ablations")

    t = df.groupby(["configuration", "vlm", "source"]).train_minutes.first().reset_index().dropna()
    lab = {"prototype": "prototype", "depth 2": "depth 2", "depth 2, larger input": "depth 2, larger input", "depth 4": "depth 4",
           "depth 6": "depth 6", "larger plug-in": "larger plug-in", "ablation: no modality-specific augmentation": "abl.: no modality aug.",
           "ablation: no clue dropout": "abl.: no clue dropout", "ablation: native input size": "abl.: native input size"}  # fmt: skip
    order = [o for o in lab if o in set(t.configuration)]
    fig, ax = plt.subplots(figsize=(W2, 2.4))
    rng = np.random.default_rng(0)
    for k, cfg in enumerate(order):
        for v in VLMS:
            d = t[(t.configuration == cfg) & (t.vlm == v)]
            if len(d):
                ax.scatter(k + rng.uniform(-0.18, 0.18, len(d)) + (VLMS.index(v) - 1.5) * 0.06, d.train_minutes, s=12, color=VC[v],
                           marker=VM[v], edgecolor=SURFACE, linewidth=0.4, zorder=3)  # fmt: skip
        ax.hlines(t[t.configuration == cfg].train_minutes.median(), k - 0.3, k + 0.3, color=INK, lw=1.2, zorder=4)
    ax.set_xticks(range(len(order)), [lab[o] for o in order], rotation=20, ha="right")
    ax.set_ylabel("training time per plug-in (min)")
    handles = [Line2D([], [], color=VC[v], marker=VM[v], ls="", label=VN[v]) for v in VLMS]
    ax.legend(handles=handles, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax.set_title("Training time per (VLM, source) plug-in on one GPU (black bar = median)", pad=16)
    ax.set_ylim(0, None)
    save(fig, out, "fig_training_time")
    print(f"training runs: {len(t)}, total GPU-minutes: {t.train_minutes.sum():.1f}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", default="reference")
    ap.add_argument("--out", default="results/paper/figures")
    a = ap.parse_args(argv)
    ref, out = Path(a.reference), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fig_three_facts(ref, out)
    fig_development(ref, out)
    fig_training(ref, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
