#!/usr/bin/env python
"""Regenerate every table and key number of the paper from the result files, and check them.

Inputs (all in ``reference/``, or a fresh evaluation folder via ``--results``):

* ``results/<model>/per_image_dsc.csv.gz`` and ``decisions.json``: the final ensemble and its four plug-ins
  (``reform evaluate`` output; row ``full`` is the model's result);
* ``medclipseg_rerun/per_image_dsc.csv``: MedCLIPSeg re-run with its official code and checkpoints;
* ``published_table2.csv``: the eleven published methods of MedCLIPSeg's Table 2;
* ``policies/``: the patch policies of the final plug-ins;
* ``duplicate_pairs.csv``: duplicate images found by ``scripts/find_duplicates.py``;
* ``archive/``: per-image results and means of configurations measured during development (ablation table).

Outputs: ``<out>/paper_numbers.json`` and ``<out>/paper_tables.md``. With ``--check``, every number is compared
with ``reference/expected_numbers.json`` (the values printed in the paper) and the script fails on any mismatch.

Usage::

    python scripts/paper_tables.py --out results/paper --check
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reform.data import COLUMNS, SOURCES  # noqa: E402
from reform.stats import (  # noqa: E402
    TARGETS,
    bootstrap_ci,
    dataset_bootstrap,
    dataset_level,
    holm,
    means,
    paired_rows,
    paired_vs,
    signflip_p,
)

MEMBERS = {"biomedclip": "BiomedCLIP", "open_pmc_clip": "Open-PMC-CLIP", "unimed_clip": "UniMed-CLIP", "pubmedclip": "PubMedCLIP"}
PUB_COLS = dict(zip(COLUMNS, ["BUSI", "BUSBRA", "BUSUC", "BUID", "UDIAT", "Kvasir-SEG", "ColonDB", "ClinicDB", "CVC300", "BKAI",
                              "BTMRI", "BRISC", "ISIC", "UWaterloo"]))  # fmt: skip


def series(df: pd.DataFrame, variant: str = "full") -> dict[str, pd.Series]:
    """{dataset: per-image Dice indexed by image stem} of one row."""
    x = df[df.variant == variant]
    return {d: pd.Series(g.dsc.to_numpy(float), index=g.stem.astype(str)) for d, g in x.groupby("dataset")}


def row_means(s: dict) -> dict:
    v = {d: float(s[d].mean() * 100) for d in COLUMNS}
    m10, m14 = means(v)
    return {**v, "mean10": m10, "mean14": m14}


def r2(x):
    return round(float(x), 2)


def figure_bootstraps(full: dict, without_rules: dict, n: int = 2000, seed: int = 0) -> dict:
    """The three bootstraps of the paper's figure on the count and location rules, drawn in the paper's order.

    One random stream serves, in this order, the final ensemble, the ensemble without the count and location rules,
    and their paired difference (final minus without rules); each resamples the images within every dataset, in
    ``COLUMNS`` order. ``full``, ``without_rules``: {dataset: per-image Dice in [0, 1] indexed by image stem}.
    Returns {"full" | "without_rules" | "rules_gain": {"mean10" | "mean14": (point, 2.5 %, 97.5 %)}} in Dice points.
    The paired interval differs from ``reform.stats.paired_rows`` (a fresh stream) only by Monte-Carlo noise.
    """
    rng = np.random.default_rng(seed)
    targets = [c for c in COLUMNS if c not in SOURCES]

    def boot(a, b=None):
        out, per = {}, {}
        for c in COLUMNS:
            stems = sorted(a[c].index)
            x = a[c].loc[stems].to_numpy(float) * 100
            y = b[c].loc[stems].to_numpy(float) * 100 if b is not None else np.zeros_like(x)
            idx = rng.integers(0, x.size, size=(n, x.size))
            per[c] = (x[idx] - y[idx]).mean(1)
            out[c] = x.mean() - y.mean()
        res = {}
        for k, cs in (("mean10", targets), ("mean14", COLUMNS)):
            s = np.mean([per[c] for c in cs], 0)
            res[k] = (float(np.mean([out[c] for c in cs])), *(float(v) for v in np.percentile(s, [2.5, 97.5])))
        return res

    f = boot(full)
    w = boot(without_rules)
    return {"full": f, "without_rules": w, "rules_gain": boot(full, without_rules)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", default="reference")
    ap.add_argument("--results", default=None, help="folder with <model>/per_image_dsc.csv.gz (default: <reference>/results)")
    ap.add_argument("--out", default="results/paper")
    ap.add_argument("--margin", type=float, default=2.0, help="non-inferiority margin in Dice points")
    ap.add_argument("--check", action="store_true", help="compare with reference/expected_numbers.json")
    a = ap.parse_args(argv)
    ref = Path(a.reference)
    res = Path(a.results) if a.results else ref / "results"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    N: dict = {}
    md: list[str] = []

    # ------------------------------------------------------------------ our models
    pi = {m: pd.read_csv(res / m / "per_image_dsc.csv.gz", dtype={"stem": str}) for m in [*MEMBERS, "ensemble"]}
    rows = {m: row_means(series(pi[m])) for m in pi}
    ci = {m: bootstrap_ci({d: s.to_numpy() for d, s in series(pi[m]).items()}) for m in pi}
    N["ensemble"] = {"mean10": r2(rows["ensemble"]["mean10"]), "mean14": r2(rows["ensemble"]["mean14"]),
                     "ci95_mean10": [r2(x) for x in ci["ensemble"]["mean10"]], "ci95_mean14": [r2(x) for x in ci["ensemble"]["mean14"]],
                     "per_dataset": {d: r2(rows["ensemble"][d]) for d in COLUMNS}}  # fmt: skip
    N["plugins"] = {MEMBERS[m]: {"mean10": r2(rows[m]["mean10"]), "mean14": r2(rows[m]["mean14"]),
                                 "ci95_mean14": [r2(x) for x in ci[m]["mean14"]],
                                 "per_dataset": {d: r2(rows[m][d]) for d in COLUMNS}} for m in MEMBERS}  # fmt: skip
    ens_nr = row_means(series(pi["ensemble"], "cal"))
    N["ensemble_without_clue_rules"] = {"mean10": r2(ens_nr["mean10"]), "mean14": r2(ens_nr["mean14"])}

    # oracle: best of the four plug-ins per test set (a reference row, not a method)
    best = {d: max(MEMBERS, key=lambda m: rows[m][d]) for d in COLUMNS}
    orc = {d: rows[best[d]][d] for d in COLUMNS}
    o10, o14 = means(orc)
    N["best_single_per_dataset"] = {"mean10": r2(o10), "mean14": r2(o14), "n_sets_open_pmc_clip": sum(best[d] == "open_pmc_clip" for d in COLUMNS),
                                    "plugin_beats_ensemble_on": [d for d in COLUMNS if orc[d] > rows["ensemble"][d]]}  # fmt: skip

    # ------------------------------------------------------------------ Table 1: ranks among the 12 methods
    pub = pd.read_csv(ref / "published_table2.csv")
    table = {r.Method if hasattr(r, "Method") else r[0]: {d: float(getattr(r, PUB_COLS[d].replace("-", "_"))) for d in COLUMNS}
             for r in pub.rename(columns={c: c.replace("-", "_") for c in pub.columns}).itertuples(index=False)}  # fmt: skip
    table["REFORM"] = {d: rows["ensemble"][d] for d in COLUMNS}
    for v in table.values():
        v["mean10"], v["mean14"] = means(v)
    best_of_12 = [d for d in COLUMNS if max(table, key=lambda m: round(table[m][d], 2)) == "REFORM"]
    mcs_name = next(m for m in table if m.startswith("MedCLIPSeg"))
    second = {d: sorted(table, key=lambda m: -round(table[m][d], 2)).index("REFORM") + 1 for d in COLUMNS}
    N["table1"] = {"best_of_12_on": best_of_12, "n_best_of_12": len(best_of_12),
                   "second_on": [d for d in COLUMNS if second[d] == 2],
                   "rank_mean10": sorted(table, key=lambda m: -table[m]["mean10"]).index("REFORM") + 1,
                   "rank_mean14": sorted(table, key=lambda m: -table[m]["mean14"]).index("REFORM") + 1,
                   "medclipseg_published": {"mean10": r2(table[mcs_name]["mean10"]), "mean14": r2(table[mcs_name]["mean14"])},
                   "gap_to_medclipseg_where_not_best": {d: r2(table["REFORM"][d] - table[mcs_name][d]) for d in COLUMNS if d not in best_of_12}}  # fmt: skip
    md += ["## Table 1: REFORM against the published methods (Dice, %)", "",
           "| method | " + " | ".join(COLUMNS) + " | mean10 | mean14 |", "|" + "---|" * (len(COLUMNS) + 3)]
    for m, v in table.items():
        md.append(f"| {m} | " + " | ".join(f"{v[d]:.2f}" for d in COLUMNS) + f" | {v['mean10']:.2f} | {v['mean14']:.2f} |")
    md.append("| best single plug-in per test set (reference) | " + " | ".join(f"{orc[d]:.2f}" for d in COLUMNS) + f" | {o10:.2f} | {o14:.2f} |")
    md += ["", f"95 % CI of REFORM: mean10 {N['ensemble']['ci95_mean10']}, mean14 {N['ensemble']['ci95_mean14']}.", ""]

    # ------------------------------------------------------------------ paired comparison with the MedCLIPSeg re-run
    mcs_df = pd.read_csv(ref / "medclipseg_rerun" / "per_image_dsc.csv", dtype={"stem": str})
    mcs = {d: pd.Series(g.dsc.to_numpy(float), index=g.stem.astype(str)) for d, g in mcs_df.groupby("dataset")}
    pub_mcs = {d: table[mcs_name][d] for d in COLUMNS}
    N["medclipseg_rerun"] = {"max_abs_diff_to_published": r2(max(abs(mcs[d].mean() * 100 - pub_mcs[d]) for d in COLUMNS))}
    ours = series(pi["ensemble"])

    def aligned(a, b, drop=None):
        A, B = {}, {}
        for d in COLUMNS:
            if set(a[d].index) != set(b[d].index):
                raise SystemExit(f"image sets differ for {d}")
            common = sorted(set(a[d].index) - (drop or {}).get(d, set()))
            A[d], B[d] = a[d].loc[common].to_numpy(float), b[d].loc[common].to_numpy(float)
        return A, B

    A, B = aligned(ours, mcs)
    full = paired_vs(A, B, TARGETS, COLUMNS, a.margin)
    N["paired_vs_medclipseg"] = {"mean10": full["mean_targets"], "mean14": full["mean_all_sets"]}
    better = sum(int((A[d] > B[d]).sum()) for d in COLUMNS)
    worse = sum(int((A[d] < B[d]).sum()) for d in COLUMNS)
    N["images_better_worse"] = {"better": better, "worse": worse, "total": int(sum(len(A[d]) for d in COLUMNS))}
    dup = pd.read_csv(ref / "duplicate_pairs.csv")
    stem = lambda f: Path(str(f)).stem  # noqa: E731
    cvc = {stem(f) for f in dup[(dup.a_dataset == "ColonDB") & (dup.b_dataset == "CVC300") & dup.exact_pixels].b_file}
    tv = dup[dup.b_split.isin(["Train", "Val"])]
    exact = {d: {stem(f) for f in g.a_file} for d, g in tv[tv.exact_pixels].groupby("a_dataset")}
    anyd = {d: {stem(f) for f in g.a_file} for d, g in tv.groupby("a_dataset")}
    t9, a13 = [d for d in TARGETS if d != "CVC300"], [d for d in COLUMNS if d != "CVC300"]
    no_cvc = paired_vs(A, B, t9, a13, a.margin)
    A3, B3 = aligned(ours, mcs, anyd)
    no_copies = paired_vs(A3, B3, TARGETS, COLUMNS, a.margin)
    N["sensitivity"] = {"cvc300_duplicates_of_colondb": len(cvc),
                        "exact_copies_of_source_train_val": {d: len(v) for d, v in exact.items()},
                        "exact_or_near_copies_of_source_train_val": {d: len(v) for d, v in anyd.items()},
                        "without_cvc300_mean9": no_cvc["mean_targets"],
                        "without_copies_mean10": no_copies["mean_targets"]}  # fmt: skip
    boot_p = {d: v["p_two_sided"] for d, v in full["per_dataset"].items()}
    flip_p = {d: signflip_p(A[d] - B[d]) for d in COLUMNS}
    hb, hf = holm(boot_p), holm(flip_p)
    N["holm"] = {"bootstrap": {"reform_better": [d for d in COLUMNS if hb[d]["significant_holm_0.05"] and A[d].mean() > B[d].mean()],
                               "medclipseg_better": [d for d in COLUMNS if hb[d]["significant_holm_0.05"] and A[d].mean() < B[d].mean()]},
                 "signflip": {"reform_better": [d for d in COLUMNS if hf[d]["significant_holm_0.05"] and A[d].mean() > B[d].mean()],
                              "medclipseg_better": [d for d in COLUMNS if hf[d]["significant_holm_0.05"] and A[d].mean() < B[d].mean()]}}  # fmt: skip
    N["datasets_as_unit_mean10"] = dataset_level(A, B, TARGETS, a.margin)
    dbs = dataset_bootstrap(A, B, TARGETS)
    N["datasets_as_unit_bootstrap_mean10"] = {"ci95": [round(x, 1) for x in dbs["ci95"]], "detail": dbs}
    md += ["## Paired comparison with the MedCLIPSeg re-run (REFORM - MedCLIPSeg, Dice points)", "",
           f"mean10 {full['mean_targets']}", f"mean14 {full['mean_all_sets']}", ""]

    # ------------------------------------------------------------------ Table 3: decision layer
    dec = {m: json.loads((res / m / "decisions.json").read_text()) for m in [*MEMBERS, "ensemble"]}
    N["table3"] = {MEMBERS.get(m, "Ensemble"): {"rules": d["keep"], "calibration": {s: d["calib"][s]["used"] is not None for s in SOURCES},
                                                "alpha": {s: d["alpha"][s] for s in SOURCES}, "val_dice": r2(d["val_full"]["mean"])}
                   for m, d in dec.items()}  # fmt: skip
    md += ["## Table 3: decision-layer choices (source validation)", "", "| model | rules | calibration | alpha | val Dice |", "|---|---|---|---|---|"]
    for m, v in N["table3"].items():
        md.append(f"| {m} | {', '.join(v['rules'])} | {[s for s, x in v['calibration'].items() if x]} | {v['alpha']} | {v['val_dice']:.2f} |")
    md.append("")

    # ------------------------------------------------------------------ patch policies (appendix)
    pol = {}
    for m in MEMBERS:
        for s in SOURCES:
            p = json.loads((ref / "policies" / m / f"{s}.json").read_text())["heads"]["best"]
            c = p["chosen"]
            mp = next(x["mean_patches"] for x in p["budget_curve"] if x["budget"] == c["budget"])
            pol[f"{MEMBERS[m]}/{s}"] = {**c["budget"], "patches": r2(mp), "gamma": c["scale_power"], "size_word": c["size_weight"],
                                        "reliability": c["reliability"], "lambda_g": c["lambda_g"], "whole_image": c["global_weight"],
                                        "table": c["table"] is not None}  # fmt: skip
    N["patch_policies"] = pol
    # frozen-VLM forward passes per image of the ensemble (sum over members, source-validation means)
    N["ensemble_patches_per_image"] = {s: int(round(sum(pol[f"{MEMBERS[m]}/{s}"]["patches"] for m in MEMBERS))) for s in SOURCES}

    # ------------------------------------------------------------------ ablation table
    arc = ref / "archive"
    dev = pd.read_csv(arc / "development_results.csv").set_index("id")

    def m10(i):
        return float(dev.loc[i, "mean10"])

    def m14(i):
        return float(dev.loc[i, "mean14"])

    def rng(vals):
        return [r2(min(vals)), r2(max(vals))]

    def ap_pi(name):
        return series(pd.read_csv(arc / "per_image" / f"{name}.csv.gz", dtype={"stem": str}))

    opc = series(pi["open_pmc_clip"])
    uni = series(pd.read_csv(res / "open_pmc_clip_uniform_reliability" / "per_image_dsc.csv.gz", dtype={"stem": str})) \
        if (res / "open_pmc_clip_uniform_reliability").exists() else None  # fmt: skip
    ens = series(pi["ensemble"])

    def prc(a_, b_):
        p = paired_rows(a_, b_)
        return {"mean10": r2(p["mean10"]), "ci10": [r2(x) for x in p["ci10"]], "mean14": r2(p["mean14"]), "ci14": [r2(x) for x in p["ci14"]]}

    searches = json.loads((arc / "policy_searches.json").read_text())
    abl = {
        # matched development comparisons (means per configuration; ids of development_results.csv)
        "multi_patch_vs_single_view": rng([m10(32) - m10(38), m10(66) - m10(72), m10(100) - m10(106), m10(134) - m10(140)]),
        "per_image_prompt_choice_vs_original": rng([m10(169) - m10(175), m10(187) - m10(193), m10(205) - m10(211)]),
        "count_and_location_rules_on_calibration": rng([m10(169) - m10(168), m10(187) - m10(186), m10(205) - m10(204)]),
        "patch_policy_vs_fixed": rng([m10(169) - m10(172), m10(187) - m10(190), m10(205) - m10(208)]),
        "best_vs_last_checkpoint": rng([m10(169) - m10(178), m10(187) - m10(196), m10(205) - m10(214)]),
        "expected_dice_vs_fixed_threshold_mean14": rng([m14(15) - m14(13), m14(21) - m14(19), m14(27) - m14(25)]),
        "calibration": rng([m10(41) - m10(40), m10(75) - m10(74), m10(109) - m10(108), m10(143) - m10(142),
                            m10(168) - m10(167), m10(186) - m10(185), m10(204) - m10(203), m10(234) - m10(235)]),
        "rewritten_prompt_for_every_image_hurts": [v for v, (t1, t0) in {"Open-PMC-CLIP": (40, 32), "BiomedCLIP": (74, 66),
                                                    "UniMed-CLIP": (108, 100), "PubMedCLIP": (142, 134)}.items() if m10(t1) < m10(t0)],
        "denser_mri_budgets_max_abs_change": r2(max(abs(m10(230) - m10(205)), abs(m10(227) - m10(187)))),
        # paired bootstraps on per-image Dice
        "ensemble_vs_best_single": prc(opc, ens),
        "modality_specific_augmentation": prc(ap_pi("open_pmc_clip_no_dg_aug"), opc),
        "clue_dropout": prc(ap_pi("open_pmc_clip_no_clue_dropout"), opc),
        **({"learned_reliability": prc(uni, opc)} if uni is not None else {}),
        "larger_plugins": {MEMBERS[m]: prc(series(pi[m]), ap_pi(f"{m}_larger_plugin"))["mean10"] for m in MEMBERS},
        "native_input_size_vs_final": prc(ens, ap_pi("ensemble_native_input_size")),
        "per_modality_constants_vs_final": prc(ens, ap_pi("ensemble_per_modality_constants")),
        # policy searches (28 = VLM x source x checkpoint)
        "policy_searches": {"n": len(searches), "gamma_2": sum(x["chosen"]["scale_power"] == 2.0 for x in searches),
                            "learned_reliability": sum(x["chosen"]["reliability"] == "learned" for x in searches),
                            "size_word_weighting": sum(bool(x["chosen"]["size_weight"]) for x in searches),
                            "negative_gamma": sum(x["chosen"]["scale_power"] < 0 for x in searches)},
        "size_rule_kept_by": [MEMBERS.get(m, "Ensemble") for m, d in dec.items() if "size" in d["keep"]],
    }
    N["ablation"] = abl
    md += ["## Table 2: what worked and what did not (change in mean10)", "", "```", json.dumps(abl, indent=1), "```", ""]

    # ------------------------------------------------------------------ further numbers of the text, captions and appendices
    tr = pd.read_csv(arc / "training_runs" / "runs.csv")
    final_runs = tr[((tr.configuration == "depth 2") & tr.vlm.isin(["biomedclip", "pubmedclip"]))
                    | ((tr.configuration == "depth 4") & tr.vlm.isin(["open_pmc_clip", "unimed_clip"]))]  # fmt: skip
    params = final_runs.groupby("vlm").n_trainable_params.first()
    larger = tr[tr.configuration == "larger plug-in"].groupby("vlm").n_trainable_params.first()
    ratio = [larger[v] / params[v] for v in params.index]
    vc = json.loads((arc / "validation_choices.json").read_text())
    t5 = json.loads((ref / "published_medclipseg_table5.json").read_text())["ood_mean10"]
    nat = {m: row_means(ap_pi(f"{m}_native_input_size")) for m in MEMBERS}
    ens_nat = row_means(ap_pi("ensemble_native_input_size"))
    sel = row_means(ap_pi("ensemble_selected_members"))
    nodg = row_means(ap_pi("open_pmc_clip_no_dg_aug"))
    others10 = sorted((v["mean10"] for m, v in table.items() if m not in (mcs_name, "REFORM")), reverse=True)
    fb = figure_bootstraps(ens, series(pi["ensemble"], "cal"))
    per_set = [v["diff"] for v in full["per_dataset"].values()]
    patches = [p["patches"] for p in pol.values()]
    gain = fb["rules_gain"]
    N["further"] = {
        "published_means": {m: {"mean10": r2(v["mean10"]), "mean14": r2(v["mean14"])} for m, v in table.items() if m != "REFORM"},
        "medclipseg_lead_over_next_best_mean10": r2(table[mcs_name]["mean10"] - others10[0]),
        "paired_per_test_set_range": [r2(min(per_set)), r2(max(per_set))],
        "count_location_rules_gain_paired": {"mean10": r2(gain["mean10"][0]), "ci95_mean10": [r2(x) for x in gain["mean10"][1:]],
                                             "mean14": r2(gain["mean14"][0]), "ci95_mean14": [r2(x) for x in gain["mean14"][1:]]},
        "busbra_without_modality_specific_augmentation": round(nodg["BUSBRA"] - rows["open_pmc_clip"]["BUSBRA"], 1),
        "primary_selected_members_ensemble": {"mean10": r2(sel["mean10"]), "mean14": r2(sel["mean14"])},
        "native_input_size": {"plugins_raised_mean10": sum(nat[m]["mean10"] > rows[m]["mean10"] for m in MEMBERS),
                              "ensemble_gain_over_best_member": r2(ens_nat["mean10"] - max(nat[m]["mean10"] for m in MEMBERS)),
                              "final_ensemble_gain_over_best_member": r2(rows["ensemble"]["mean10"] - max(rows[m]["mean10"] for m in MEMBERS))},
        "per_modality_constants_max_validation_gain": r2(max(c["chosen"]["check"] - c["shared"]["check"]
                                                            for c in vc["per_modality_constants"].values())),
        "input_size_choice": {"all_chose_the_smaller": all(int(x["selected"]) == min(map(int, x["val_dsc"])) for x in vc["input_size"].values()),
                              "biomedclip_val_dsc": [r2(vc["input_size"]["biomedclip"]["val_dsc"][k]) for k in ("352", "448")]},
        "fusion_depth_max_validation_change": round(max(max(x["val_dsc"].values()) - min(x["val_dsc"].values())
                                                        for x in vc["fusion_depth"].values()), 1),
        "medclipseg_table5_lead_over_same_vlm_plugin": {MEMBERS[m]: r2(t5[MEMBERS[m]] - rows[m]["mean10"])
                                                        for m in ("unimed_clip", "biomedclip", "pubmedclip")},
        "patches_per_vlm_range": [int(round(min(patches))), int(round(max(patches)))],
        "trainable_params_millions": {"range": [round(params.min() / 1e6, 1), round(params.max() / 1e6, 1)],
                                      "ensemble_per_source": round(final_runs.groupby("source").n_trainable_params.sum().max() / 1e6, 1)},
        "training": {"runs": len(tr), "total_gpu_minutes": int(round(tr.train_minutes.sum())),
                     "max_minutes": round(tr.train_minutes.max(), 1),
                     "final_plugins_minutes": [int(round(final_runs.train_minutes.min())), int(round(final_runs.train_minutes.max()))],
                     "larger_plugin_param_ratio": [round(min(ratio), 1), round(max(ratio), 1)]},
        "development_step_to_final_plugin_mean10": r2(m10(169) - m10(43)),
    }  # fmt: skip
    md += ["## Further numbers of the text, captions and appendices", "", "```", json.dumps(N["further"], indent=1), "```", ""]

    (out / "paper_numbers.json").write_text(json.dumps(N, indent=1))
    (out / "paper_tables.md").write_text("\n".join(md) + "\n")
    print(f"wrote {out / 'paper_numbers.json'} and {out / 'paper_tables.md'}")

    if a.check:
        exp = json.loads((ref / "expected_numbers.json").read_text())
        bad = check(exp["values"], N)
        for p, e, g in bad:
            print(f"MISMATCH {p}: paper {e!r}, computed {g!r}")
        n = count(exp["values"])
        print(f"checked {n} values against the paper: {n - len(bad)} match, {len(bad)} differ")
        return 1 if bad else 0
    return 0


def check(exp, got, path=""):
    """Recursive comparison; numbers must agree to the paper's rounding (0.01, or 0.1 for one-decimal values)."""
    bad = []
    if isinstance(exp, dict):
        for k, v in exp.items():
            if not isinstance(got, dict) or k not in got:
                bad.append((f"{path}/{k}", v, "<missing>"))
            else:
                bad += check(v, got[k], f"{path}/{k}")
    elif isinstance(exp, list) and exp and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in exp):
        if not isinstance(got, list) or len(got) != len(exp):
            bad.append((path, exp, got))
        else:
            for i, (e, g) in enumerate(zip(exp, got, strict=True)):
                bad += check(e, g, f"{path}[{i}]")
    elif isinstance(exp, float):
        tol = 0.051 if round(exp, 1) == exp and len(repr(exp).split(".")[-1]) == 1 else 0.0051
        if not isinstance(got, (int, float)) or abs(float(got) - exp) > tol:
            bad.append((path, exp, got))
    elif exp != got:
        bad.append((path, exp, got))
    return bad


def count(exp) -> int:
    if isinstance(exp, dict):
        return sum(count(v) for v in exp.values())
    if isinstance(exp, list) and exp and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in exp):
        return len(exp)
    return 1


if __name__ == "__main__":
    sys.exit(main())
