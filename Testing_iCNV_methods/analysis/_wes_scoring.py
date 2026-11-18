"""Shared WES-vs-method scoring for the benchmark analysis notebooks.

`quantitative_comparison_cnv_methods_vs_WES.ipynb` and `figures_and_tables.ipynb`
import this at runtime
(`sys.path.insert(0, ANALYSIS_DIR); import _wes_scoring`). It wraps the study's
two-stage `insitucnv.tl.quantitative_validation` framework:

  1. WES threshold  = argmax mean(gain, loss) ROC-AUC of the method signal
     (falls back to a fixed threshold when a granularity has too few events)
  2. method threshold = argmax mean(gain, loss) F1 against the fixed WES labels

and returns everything the figures need for one (method, granularity) cell.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

_REPO_ROOT = Path("/home/augusta/storage3/augusta/insituCNV/InSituCNV")
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from insitucnv.tl.quantitative_validation import (  # noqa: E402
    build_confusion_tables,
    build_wes_insitu_comparison_table,
    classify_symmetric,
    compute_validation_metrics,
    load_gene_cnv_values,
    rename_threshold_columns,
    select_validation_thresholds,
)

TRUTH_COL = "wes_segmean"
PRED_COL = "insitu_value"

# The 10-method palette. Similarity by design (each *_r/_py, native/manual, and
# InSituCNV/infercnvpy pair shares a hue family); SCEVAN, highSpaClone, SlideCNA
# and SpatialInferCNV are unique. Method identity is always ALSO given by a legend / axis label / panel
# title, so the paired hues are a secondary (redundant) channel. Validated with
# the dataviz palette checker in adjacent-pair mode, in METHOD_SPEC order (all
# checks pass; infercnvpy green < 3:1 contrast, relieved by legends/tables).
METHOD_COLORS = {
    "InSituCNV":                     "#1b7837",  # dark green
    "infercnvpy":                    "#41ab5d",  # medium green   (InSituCNV family)
    "CopyKAT-Python":                "#08519c",  # dark blue
    "CopyKAT-R":                     "#4292c6",  # medium blue    (CopyKAT family)
    "STmut-hires (default)":         "#993404",  # dark orange-brown
    "STmut-hires (manual-cutoff200)": "#f16913", # medium orange  (STmut family)
    "SCEVAN":                        "#762a83",  # purple  (unique)
    "highSpaClone":                  "#0097a7",  # cyan    (unique)
    "SlideCNA":                      "#b8860b",  # dark gold (unique)
    "SpatialInferCNV":               "#ce1256",  # crimson (unique)
}


def _fit_pred_threshold(metric_df, truth_thr, pred_min=1e-4, pred_max=1.0):
    truth = classify_symmetric(metric_df[TRUTH_COL].to_numpy(float), truth_thr)
    vals = metric_df[PRED_COL].to_numpy(float)
    cands = np.sort(np.unique(np.abs(vals).round(6)))
    cands = cands[(cands >= pred_min) & (cands <= pred_max)]
    if len(cands) == 0:
        cands = np.asarray([pred_min])
    best, best_f1 = float(cands[0]), -1.0
    for t in cands:
        pred = classify_symmetric(vals, float(t))
        f1s = []
        for c in (1, -1):
            tp = np.sum((truth == c) & (pred == c))
            fp = np.sum((truth != c) & (pred == c))
            fn = np.sum((truth == c) & (pred != c))
            f1s.append(0.0 if (2 * tp + fp + fn) == 0 else (2 * tp) / (2 * tp + fp + fn))
        if np.mean(f1s) > best_f1:
            best_f1, best = float(np.mean(f1s)), float(t)
    return best


def score_gene_profile(
    profile_path,
    wes,
    *,
    bin_size_bp,
    min_genes_per_bin=5,
    fallback_wes_threshold=0.10,
    label,
    extra_metadata=None,
    fixed_wes_threshold=None,
    autosomes_only=False,
):
    """Score one method's gene_profile.tsv against WES at one granularity.

    Returns a dict with `metric_df` (per bin/gene: wes_segmean, insitu_value,
    n_genes, truth, pred), `axis`, `metrics_df` (1-row summary + metadata),
    `truth_grid` / `pred_grid`, `truth_labels` / `pred_labels`,
    `confusion_counts` / `confusion_pct`, `truth_thr`, `pred_thr`,
    `threshold_mode`. Returns None if the profile shares no comparable
    bins/genes with WES.

    fixed_wes_threshold: if given, the WES threshold is this value for every
    method (same truth classes across methods) instead of the per-method
    argmax-AUC fit; the method threshold is still the argmax-F1 fit.

    autosomes_only: if True, chrX/chrY genes and bins (chr_num > 22) are dropped
    before scoring, so every method is scored on the same chromosomes (several
    tools exclude sex chromosomes by default).
    """
    granularity = "per_gene" if bin_size_bp is None else "20Mb_bins"
    insitu = load_gene_cnv_values(str(profile_path), value_col="CNV_value")
    metric_df, axis = build_wes_insitu_comparison_table(
        wes=wes, insitu=insitu, bin_size_bp=bin_size_bp, min_genes_per_bin=min_genes_per_bin
    )
    if autosomes_only:
        metric_df = metric_df[metric_df["chr_num"] <= 22].reset_index(drop=True)
    if metric_df.empty:
        return None

    def _fixed(wes_thr, mode):
        pred_thr = _fit_pred_threshold(metric_df, wes_thr)
        return (wes_thr, pred_thr, pd.DataFrame([{"wes_threshold": wes_thr}]),
                pd.DataFrame([{"insitu_threshold": pred_thr}]), mode)

    if fixed_wes_threshold is not None:
        truth_thr, pred_thr, truth_grid, pred_grid, threshold_mode = _fixed(
            float(fixed_wes_threshold), f"fixed_wes_{float(fixed_wes_threshold):g}")
    else:
        try:
            truth_thr, pred_thr, truth_grid, pred_grid = select_validation_thresholds(
                metric_df=metric_df, truth_col=TRUTH_COL, pred_col=PRED_COL,
                truth_threshold_name="wes_threshold", pred_threshold_name="insitu_threshold",
            )
            threshold_mode = "fitted"
        except ValueError:
            truth_thr, pred_thr, truth_grid, pred_grid, threshold_mode = _fixed(
                fallback_wes_threshold, f"fallback_fixed_wes_{fallback_wes_threshold:g}")

    metadata = {"method": label, "granularity": granularity,
                "min_genes_per_bin": min_genes_per_bin, "threshold_mode": threshold_mode}
    metadata.update(extra_metadata or {})
    metrics_df, truth_labels, pred_labels = compute_validation_metrics(
        metric_df=metric_df, truth_thr=truth_thr, pred_thr=pred_thr,
        truth_col=TRUTH_COL, pred_col=PRED_COL, metadata=metadata,
    )
    metrics_df = rename_threshold_columns(metrics_df, "wes_threshold", "insitu_threshold")

    x = metric_df[TRUTH_COL].to_numpy(float)
    y = metric_df[PRED_COL].to_numpy(float)
    ok = np.isfinite(x) & np.isfinite(y)
    metrics_df["pearson_r"] = pearsonr(x[ok], y[ok])[0] if ok.sum() > 2 else np.nan
    metrics_df["spearman_r"] = spearmanr(x[ok], y[ok])[0] if ok.sum() > 2 else np.nan
    metrics_df["n_truth_gain"] = int(np.sum(truth_labels == 1))
    metrics_df["n_truth_neutral"] = int(np.sum(truth_labels == 0))
    metrics_df["n_truth_loss"] = int(np.sum(truth_labels == -1))

    md2 = metric_df.copy()
    md2["truth"], md2["pred"] = truth_labels, pred_labels
    counts_df, pct_df = build_confusion_tables(truth_labels, pred_labels)
    return {
        "label": label,
        "display_label": label,
        "metric_df": md2,
        "axis": axis,
        "metrics_df": metrics_df,
        "truth_grid": truth_grid,
        "pred_grid": pred_grid,
        "truth_labels": truth_labels,
        "pred_labels": pred_labels,
        "confusion_counts": counts_df,
        "confusion_pct": pct_df,
        "truth_thr": float(truth_thr),
        "pred_thr": float(pred_thr),
        "threshold_mode": threshold_mode,
    }


def scatter_threshold(ax, res, *, truth_label="WES", pred_label="method"):
    """Draw plot_threshold_scatter's content onto an existing Axes (it is not
    subplot-composable). Points coloured by truth class; dashed WES / method
    threshold lines."""
    md = res["metric_df"]
    tl = np.asarray(res["truth_labels"])
    palette = {1: "#d6604d", 0: "#9e9e9e", -1: "#4393c3"}
    names = {1: "truth=gain", 0: "truth=neutral", -1: "truth=loss"}
    for cls in (0, -1, 1):
        m = tl == cls
        if m.any():
            ax.scatter(md.loc[m, "wes_segmean"], md.loc[m, "insitu_value"],
                       s=16, alpha=0.65, color=palette[cls], label=names[cls])
    tt, pt = res["truth_thr"], res["pred_thr"]
    for v in (tt, -tt):
        ax.axvline(v, color="firebrick", ls="--", lw=1)
    for v in (pt, -pt):
        ax.axhline(v, color="darkorange", ls="--", lw=1)
    ax.set_xlabel(f"{truth_label} value"); ax.set_ylabel(f"{pred_label} value")
    ax.set_title(
        f"{res['label']}\nn={len(md)}  {truth_label} thr={tt:.3f}  {pred_label} thr={pt:.3f}",
        fontsize=10,
    )
