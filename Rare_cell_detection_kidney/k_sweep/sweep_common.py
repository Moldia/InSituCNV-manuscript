"""Shared paths and loaders for the kidney k sweep.

Two annotations (set with the environment variable KSWEEP_ANNOTATION, default "new"):
  new       current kidney annotation (../utils.py, results/p1_annotated.h5ad), as in ../05_figure_patient1.ipynb
            (decision 2026-10-25); outputs in new_annotation/
  previous  previous 4-section annotation (../method_comparison/previous_annotation.py); outputs in this folder.
            Kept locally only: ../method_comparison/ is not in the repo; the manuscript uses the new annotation (W3-3).
The 16 candidate cells are the same in both (checked by cell_id).
Used by 00_prepare_input_new.py, 01_run_k_sweep.py, the notebooks 02 and 03, and ../../Figure3_rare_cells.
"""
import os
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from anndata.io import read_elem
from scipy import sparse
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
ANNOTATION = os.environ.get("KSWEEP_ANNOTATION", "new")
if ANNOTATION not in ("new", "previous"):
    raise ValueError(f"KSWEEP_ANNOTATION must be 'new' or 'previous', not {ANNOTATION!r}")
NEW = ANNOTATION == "new"
OUT = HERE / "new_annotation" if NEW else HERE
K_VALUES = [1, 5, 10, 20, 50, 100, 200]
INPUT = OUT / "results/input/p1n1.h5ad" if NEW else HERE / "../method_comparison/results/input/p1n1.h5ad"
# Augusta's InSituCNV p1t1 run of the same annotation; tumour cluster res 0.1 cl0 in both
P1T1 = HERE / ("../results/section_p1t1.h5ad" if NEW else "../results/previous_4section_annotation/section_p1t1.h5ad")
P1T1_TUMOUR = ("cnv_leiden_res0.1", "0")


def result_path(k: int) -> Path:
    """k = 1 (no smoothing) is an infercnvpy run with the same adapter and settings (previous: from the method comparison)."""
    if k == 1:
        if not NEW:
            return HERE / "../method_comparison/results/methods/infercnvpy/infercnvpy_result.h5ad"
        return OUT / "results/k1/infercnvpy_result.h5ad"
    return OUT / f"results/k{k}/insitucnv_result.h5ad"


def truth() -> pd.DataFrame:
    """obs of the input: truth (tumour_16 / other_epithelial / non_epithelial), truth_group (A-D), cell types."""
    with h5py.File(INPUT, "r") as f:
        obs = read_elem(f["obs"])
    obs.index = obs.index.astype(str)
    return obs


def read_cnv(path: Path) -> tuple[pd.DataFrame, dict]:
    """X_cnv indexed by obs_name + chromosome window positions, without loading the full AnnData."""
    with h5py.File(path, "r") as f:
        cells = read_elem(f["obs"][f["obs"].attrs["_index"]]).astype(str)
        X = read_elem(f["obsm"]["X_cnv"])
        chr_pos = {k: int(v) for k, v in read_elem(f["uns"]["cnv"]["chr_pos"]).items()}
    X = X.toarray() if sparse.issparse(X) else np.asarray(X)
    return pd.DataFrame(X, index=cells), chr_pos


def cluster_mean_heatmap(X, labels, sizes_text, chr_pos, title, path) -> None:
    """One equal-height row per CNV cluster (mean profile over its cells), labelled with size and cell type."""
    import matplotlib.pyplot as plt

    order = sorted(labels.unique(), key=int)
    means = np.vstack([X[(labels == c).to_numpy()].mean(axis=0) for c in order])
    fig, ax = plt.subplots(figsize=(14, 0.42 * len(order) + 1.6))
    im = ax.imshow(means, aspect="auto", cmap="bwr", vmin=-0.2, vmax=0.2, interpolation="nearest")
    starts = sorted(chr_pos.values())
    for s in starts[1:]:
        ax.axvline(s - 0.5, c="k", lw=0.5)
    bounds = starts + [means.shape[1]]
    ax.set_xticks([(a + b) / 2 for a, b in zip(bounds[:-1], bounds[1:])])
    ax.set_xticklabels(sorted(chr_pos, key=chr_pos.get), rotation=90, fontsize=7)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([f"cluster {c} – {sizes_text[c]}" for c in order], fontsize=7)
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- data for the Fig 3 kidney panels
FIGURE_CACHE = OUT / "results/figure_panels_cache.npz"
N_HEATMAP, N_VIOLIN = 60, 20_000


def figure_panel_data() -> dict:
    """CNV data for the Fig 3 kidney panels (p1t1 tumour profile, the 16 cells per k, r with the tumour profile).

    Cached in results/figure_panels_cache.npz (delete it to rebuild).
    """
    if FIGURE_CACHE.exists():
        return dict(np.load(FIGURE_CACHE, allow_pickle=True))
    rng = np.random.default_rng(0)
    obs = truth()
    cand = obs.index[obs["truth"] == "tumour_16"]
    epi = obs.index[obs["truth"] == "other_epithelial"]
    epi_heat = rng.choice(epi, N_HEATMAP, replace=False)
    epi_violin = rng.choice(epi, N_VIOLIN, replace=False)

    with h5py.File(P1T1, "r") as f:
        t_obs = read_elem(f["obs"])
    key, cluster = P1T1_TUMOUR
    Xt, chr_pos = read_cnv(P1T1)
    tumour = t_obs.index.astype(str)[t_obs[key].astype(str) == cluster]
    out = {"tumour_mean": Xt.loc[tumour].to_numpy().mean(0),
           "tumour_heat": Xt.loc[rng.choice(tumour, N_HEATMAP, replace=False)].to_numpy(),
           "chr_names": np.array(list(chr_pos)), "chr_starts": np.array(list(chr_pos.values())),
           "n_tumour": len(tumour), "n_epi": len(epi)}
    del Xt
    pc = out["tumour_mean"] - out["tumour_mean"].mean()

    def r_with_tumour(X):
        Xc = X - X.mean(1, keepdims=True)
        norms = np.linalg.norm(Xc, axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            return (Xc @ pc) / (norms * np.linalg.norm(pc))

    for k in K_VALUES:
        X, pos = read_cnv(result_path(k))
        if pos != chr_pos:
            raise ValueError(f"k={k}: CNV windows differ from the p1t1 run")
        out[f"k{k}_cand"] = X.loc[cand].to_numpy()
        out[f"k{k}_epi_mean"] = X.loc[epi].to_numpy().mean(0)
        r_all = r_with_tumour(X.loc[epi].to_numpy())
        r_cand = r_with_tumour(out[f"k{k}_cand"])
        ok = ~np.isnan(r_all)
        out[f"k{k}_auc"] = roc_auc_score(np.r_[np.ones(len(r_cand)), np.zeros(ok.sum())], np.r_[r_cand, r_all[ok]])
        out[f"k{k}_r_cand"] = r_cand
        out[f"k{k}_r_epi"] = r_with_tumour(X.loc[epi_violin].to_numpy())
        if k == 20:
            out["k20_epi_heat"] = X.loc[epi_heat].to_numpy()
        print(f"k={k} extracted", flush=True)
        del X

    with h5py.File(INPUT, "r") as f:
        xy = read_elem(f["obsm"]["spatial"])
    pos_in_input = pd.Series(np.arange(len(obs)), index=obs.index)
    out["xy"] = xy
    out["xy_cand"] = xy[pos_in_input[cand].to_numpy()]
    out["cand_group"] = obs.loc[cand, "truth_group"].astype(str).to_numpy()
    np.savez_compressed(FIGURE_CACHE, **out)
    return out
