"""Shared data loaders and drawing helpers for the rare-cell figure (Fig 3 + Supp; decisions W3-1, W3-2, W3-3).

Breast 1105 BL: ../Rare_cell_detection (pathology regions, per-method calls, InSituCNV k sweep).
Kidney p1n1:    ../Rare_cell_detection_kidney/k_sweep (sweep_common.py incl. the panel data cache, labels).

Kidney annotation: the new annotation (W3-3) once its sweep has finished and every k is labelled; until then the
previous annotation is used and the kidney panels are stamped PLACEHOLDER.
"""
import importlib.util
import os
import sys
from pathlib import Path

import h5py
import matplotlib
import matplotlib.patheffects as pe
import numpy as np
import pandas as pd
from anndata.io import read_elem
from matplotlib.colors import TwoSlopeNorm
from matplotlib.gridspec import SubplotSpec
from matplotlib.patches import Rectangle

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
BREAST = HERE / "../Rare_cell_detection"
KIDNEY = HERE / "../Rare_cell_detection_kidney"
SWEEP = KIDNEY / "k_sweep"
sys.path.insert(0, str(BREAST))
import rare_cells_utils as rc  # noqa: E402
OUT = HERE / "figures"
CACHE = HERE / "results"

# One colour scheme for both tissues (Augusta 2026-10-25): CNV-altered / tumour orange, normal blue.
TUMOUR, TUMOUR_DARK, NORMAL, NO_CALL, NON_EPI = "#D9622B", "#8C3A12", "#2F6DB5", "#4A4A4A", "#D9D9D9"
INVASIVE_LINE = "#B04A9C"
NORMAL_HE = "#00E5FF"  # breast normal calls, on the maps and on H&E (dark blue is hard to see on purple)
PATHOLOGY = "#1B3A93"  # pathology outline of the normal ducts (white halo on H&E)
CALL_COLOURS = {"tumour": TUMOUR, "normal": NORMAL, "no call": NO_CALL}
VMAX = 0.4
CNV_NORM = TwoSlopeNorm(0, vmin=-VMAX, vmax=VMAX)

plt.rcParams.update({"font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6,
                     "ytick.labelsize": 6, "legend.fontsize": 6, "pdf.fonttype": 42, "svg.fonttype": "none",
                     "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
                     "ytick.major.size": 2.5, "axes.titlepad": 3})
# Style of the earlier manuscript figures: large bold lowercase panel letters, chromosome band above heatmaps.
LETTER_SIZE = 13
CHR_SEP = "#9ecae1"


# ---------------------------------------------------------------- breast
def breast_cells() -> tuple[pd.DataFrame, pd.DataFrame]:
    """All 1105 BL cells (x, y, cell type, pathology region, per-method call) and the pathology polygons."""
    truth = pd.read_csv(BREAST / "results/truth_labels.csv", index_col="obs_name", dtype={"obs_name": str})
    calls = pd.read_csv(BREAST / "results/all_method_calls.csv", index_col="obs_name", dtype={"obs_name": str})
    truth = truth.join(calls.drop(columns=[c for c in calls.columns if c in truth.columns]))
    regions = pd.read_csv(BREAST / "data/1105_BL_pathology_regions.csv", comment="#")
    return truth, regions


def breast_scores(cells: pd.DataFrame) -> pd.DataFrame:
    """Per epithelial cell: r with the method's mean epithelial CNV profile, for k = 1 (infercnvpy) and the k sweep.

    Same score as ../Rare_cell_detection/04_evaluate_methods.ipynb (section 5); cached in results/breast_scores.csv.
    """
    path = CACHE / "breast_scores.csv"
    if path.exists():
        return pd.read_csv(path, index_col=0, dtype={0: str})
    epi = cells.index[cells["cell_type_oct25"] == "Epithelial"]
    # k = 1: same values as the earlier window-60 infercnvpy run
    runs = {"k1": rc.LABEL_FREE_RUNS["infercnvpy k=1 (window 60)"]} | \
        {f"k{k}": rc.LABEL_FREE_RUNS[f"InSituCNV k={k}"] for k in rc.K_VALUES}
    out = {}
    for name, run in runs.items():
        X = rc.cnv_matrix(run).loc[epi].to_numpy()
        ref = X.mean(axis=0) - X.mean()
        Xc = X - X.mean(axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[name] = (Xc @ ref) / (np.linalg.norm(Xc, axis=1) * np.linalg.norm(ref))
    CACHE.mkdir(exist_ok=True)
    scores = pd.DataFrame(out, index=epi)
    scores.to_csv(path)
    return scores


HSC_NATIVE = HERE / "../Testing_iCNV_methods/results/1105BL/runs/20261022T100215Z-2203f9da/methods/highspaclone/native"
SC_CK_RUN = HERE / "../Testing_iCNV_methods/results/1105BL/runs/20260828T122808Z-24b896d7/methods"  # rare-cell calls (05a)


def breast_method_cnv(method: str) -> tuple[pd.DataFrame, list, list, float]:
    """Per-cell CNV matrix of one method on 1105 BL: (cells x positions, chromosome names, start columns, neutral value).

    InSituCNV k = 20 / infercnvpy: X_cnv (windows). SCEVAN / CopyKAT-R / CopyKAT-Py: their CNA matrices from the WES-
    benchmark run the rare-cell calls come from (only the cells each method kept). highSpaClone: cna.data of the WES-benchmark run with the same
    settings as the rare-cell run (cells x chromosome segments, neutral 1). SlideCNA: each cell gets the profile of its
    spatio-molecular bin (dat_bin_scaled, bins x genes, neutral 1). Cached in results/breast_cnv_<method>.npz.
    """
    path = CACHE / f"breast_cnv_{method.replace(' ', '_').replace('=', '')}.npz"
    if path.exists():
        z = np.load(path, allow_pickle=True)
        return (pd.DataFrame(z["X"], index=z["cells"]), list(z["chr_names"]), list(z["chr_starts"]),
                float(z["centre"]))
    if method in ("InSituCNV k=20", "infercnvpy"):
        run = rc.LABEL_FREE_RUNS[method]
        X = rc.cnv_matrix(run)
        with h5py.File(run, "r") as f:
            chr_pos = {k: int(v) for k, v in read_elem(f["uns"]["cnv"]["chr_pos"]).items()}
        names, starts, centre = list(chr_pos), list(chr_pos.values()), 0.0
    elif method == "highSpaClone":
        X = pd.read_csv(HSC_NATIVE / "cna_data.tsv.gz", sep="\t", index_col=0)
        X.index = X.index.astype(str)
        chroms = [c.rsplit("_", 1)[0] for c in X.columns]
        names = list(dict.fromkeys(chroms))
        starts = [chroms.index(c) for c in names]
        centre = 1.0
    elif method == "SlideCNA":
        sl = BREAST / "results/methods/slidecna"
        md = pd.read_csv(sl / "md_bin.txt", sep=" ", dtype={"bc": str})
        d = pd.read_csv(sl / "dat_bin_scaled.txt", sep=" ", usecols=["variable", "GENE", "chr", "start", "value"])
        genes = d.drop_duplicates("GENE")[["GENE", "chr", "start"]]
        genes["n"] = genes["chr"].str.replace("chr", "").astype(int)
        genes = genes.sort_values(["n", "start"])
        bins = d.pivot_table(index="variable", columns="GENE", values="value")[genes["GENE"]]
        X = bins.reindex(md["bin_all"].to_numpy())
        X.index = md["bc"].to_numpy()
        chroms = genes["chr"].tolist()
        names = list(dict.fromkeys(chroms))
        starts = [chroms.index(c) for c in names]
        centre = 1.0
    elif method in ("CopyKAT-R", "CopyKAT-Py"):
        f = (SC_CK_RUN / "copykat_r/1105BL_copykat_final_results_bin_by_cell.txt" if method == "CopyKAT-R"
             else SC_CK_RUN / "copykat_py/native/1105BL_copykat_CNA_results.txt")
        d = pd.read_csv(f, sep="\t")
        chroms = [f"chr{int(c)}" if int(c) < 23 else "chrX" for c in d["chrom"]]
        X = d.drop(columns=["chrom", "chrompos", "abspos"]).T
        X.index = [c[1:] if c.startswith("X") else c for c in X.index.astype(str)]  # R prefixes numeric names
        names = list(dict.fromkeys(chroms))
        starts = [chroms.index(c) for c in names]
        centre = 0.0
    elif method == "SCEVAN":
        import pyreadr
        X = pyreadr.read_r(SC_CK_RUN / "scevan/1105BL_CNAmtx.RData")["CNA_mtx_relat"].T
        genes = pd.read_csv(SC_CK_RUN / "scevan/gene_profile.tsv", sep="\t").set_index("gene")
        chroms = genes.loc[X.columns, "chromosome"].tolist()
        names = list(dict.fromkeys(chroms))
        starts = [chroms.index(c) for c in names]
        centre = 0.0
    else:
        raise ValueError(method)
    X = X.astype(np.float32)
    CACHE.mkdir(exist_ok=True)
    np.savez_compressed(path, X=X.to_numpy(), cells=X.index.astype(str).to_numpy(), chr_names=np.array(names),
                        chr_starts=np.array(starts), centre=centre)
    return X, names, starts, centre


def outline_regions(ax, regions, lw=0.6, normal_only=False, normal_colour=PATHOLOGY, halo=False):
    for selection, poly in regions.groupby("Selection", sort=False):
        is_normal = selection.startswith("Normal")
        if normal_only and not is_normal:
            continue
        pts = poly[["X", "Y"]].to_numpy()
        pts = np.vstack([pts, pts[:1]])
        effects = [pe.Stroke(linewidth=lw + 1.4, foreground="white"), pe.Normal()] if halo else None
        ax.plot(pts[:, 0], pts[:, 1], lw=lw, c=normal_colour if is_normal else INVASIVE_LINE, path_effects=effects)


def call_map(ax, cells, method, size, normal_size=None, on_he=False):
    """Epithelial cells coloured by the method's call (normal drawn last and optionally larger)."""
    epi = cells["cell_type_oct25"] == "Epithelial"
    if not on_he:
        ax.scatter(cells.x[~epi], cells.y[~epi], s=size * 0.4, c=NON_EPI, linewidths=0, rasterized=True)
    for call in ["no call", "tumour", "normal"]:
        m = epi & (cells[method] == call)
        s = normal_size if (call == "normal" and normal_size) else size
        normal = call == "normal"
        colour = NORMAL_HE if normal else CALL_COLOURS[call]
        edge = "black" if normal else "white"
        width = 0.5 if on_he else (0.25 if normal else 0)
        ax.scatter(cells.x[m], cells.y[m], s=s, c=colour, rasterized=True,
                   linewidths=width, edgecolors=edge, zorder=3 if normal else 2)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


# ---------------------------------------------------------------- kidney
def _new_kidney_ready() -> bool:
    ann = SWEEP / "new_annotation/annotation"
    if not (SWEEP / "new_annotation/results/k200/cell_calls.tsv").exists():
        return False
    for k in [1, 5, 10, 20, 50, 100, 200]:
        p = ann / f"k{k}_clusters.csv"
        if not p.exists() or not (pd.read_csv(p)["chosen"] == "yes").any():
            return False
    return True


KIDNEY_ANNOTATION = os.environ.setdefault("KSWEEP_ANNOTATION", "new" if _new_kidney_ready() else "previous")
KIDNEY_PLACEHOLDER = KIDNEY_ANNOTATION != "new"
sys.path.insert(0, str(SWEEP))
import sweep_common as sc_  # noqa: E402


def kidney_data() -> dict:
    """CNV data of the kidney panels (k_sweep/sweep_common.figure_panel_data, cached) + per-cell blind-label membership."""
    d = sc_.figure_panel_data()
    obs = sc_.truth()
    cand = obs.index[obs["truth"] == "tumour_16"]
    order = np.argsort(obs.loc[cand, "truth_group"].astype(str).to_numpy(), kind="stable")
    in_tumour, cluster_size = {}, {}
    for k in sc_.K_VALUES:
        ann = pd.read_csv(sc_.OUT / f"annotation/k{k}_clusters.csv", dtype={"cluster": str})
        ann = ann[ann["chosen"] == "yes"]
        key = f"cnv_leiden_res{ann['resolution'].iloc[0]}"
        cl = pd.read_csv(sc_.OUT / f"results/clusters/k{k}.csv", index_col="cell_id", dtype={key: str})[key]
        cl.index = cl.index.astype(str)
        tumour = set(ann.loc[ann["label"] == "tumour", "cluster"])
        in_tumour[k] = cl.loc[cand].isin(tumour).to_numpy()[order]
        cluster_size[k] = cl.value_counts().loc[cl.loc[cand]].to_numpy()[order]
    d["label_in_tumour"], d["label_cluster_size"] = in_tumour, cluster_size
    d["label_groups"] = obs.loc[cand, "truth_group"].astype(str).to_numpy()[order]
    return d


def xe_crop(letter, crop_um=100):
    """Xenium Explorer image of a candidate group with the cells outlined (as ../Rare_cell_detection_kidney/05)."""
    from PIL import Image
    from scipy import ndimage
    um_per_px = {"A": 200 / 1698, "B": 200 / 1698, "C": 200 / 1698, "D": 100 / 1241}[letter]
    xe = KIDNEY / "xenium_explorer"
    red = np.asarray(Image.open(xe / f"p1n1_{letter}_redoutline.png").convert("RGB"))
    raw = np.asarray(Image.open(xe / f"p1n1_{letter}_nooutline.png").convert("RGB"))
    outline = np.abs(red.astype(int) - raw.astype(int)).sum(2) > 60
    ys, xs = np.nonzero(outline)
    cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
    half = int(crop_um / um_per_px / 2)
    sl = (slice(cy - half, cy + half), slice(cx - half, cx + half))
    img = raw[sl].copy()
    thick = ndimage.binary_dilation(outline[sl], iterations=max(1, round(0.3 / um_per_px)))
    img[thick] = tuple(int(TUMOUR[i:i + 2], 16) for i in (1, 3, 5))
    return img, img.shape[0] / crop_um


# ---------------------------------------------------------------- shared drawing
def _chr_edges(chr_names, chr_starts, n_windows):
    order = np.argsort(chr_starts)
    names, starts = np.asarray(chr_names)[order], np.asarray(chr_starts)[order]
    return names, np.r_[starts, n_windows]


def chr_axis(ax, chr_names, chr_starts, n_windows, top=False, min_width=8):
    """Chromosome separators + labels on the x axis (line plots and small heatmaps)."""
    names, edges = _chr_edges(chr_names, chr_starts, n_windows)
    for b in edges[1:-1]:
        ax.axvline(b - 0.5, c=CHR_SEP, lw=0.4)
    keep = np.diff(edges) >= min_width
    ax.set_xticks(((edges[:-1] + edges[1:]) / 2)[keep])
    ax.set_xticklabels([str(c).replace("chr", "") for c, k in zip(names, keep) if k], fontsize=5)
    ax.tick_params(axis="x", length=0, pad=1)
    if top:
        ax.xaxis.set_ticks_position("top")


def chr_band(ax, chr_names, chr_starts, n_windows, min_width=8):
    """Alternating black / grey chromosome band with labels above, as in the earlier figures."""
    names, edges = _chr_edges(chr_names, chr_starts, n_windows)
    for i, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        ax.add_patch(Rectangle((a - 0.5, 0), b - a, 1, color="black" if i % 2 == 0 else "#9a9a9a", lw=0))
        if b - a >= min_width or i == 0:
            label = str(names[i]) if i == 0 else str(names[i]).replace("chr", "")
            ax.text((a + b) / 2 - 0.5, 1.25, label, ha="center", va="bottom", fontsize=5)
    ax.set_xlim(-0.5, n_windows - 0.5)
    ax.set_ylim(0, 1)
    ax.set_axis_off()


def heat_blocks(fig, spec, blocks, chr_names, chr_starts, title=None, min_height=14, label_size=6, min_width=11,
                band_height=6, norm=None):
    """Stacked CNV heatmap: chromosome band on top, one row of axes per (label, matrix, colour) block."""
    n_windows = blocks[0][1].shape[1]
    heights = [band_height] + [max(len(X), min_height) for _, X, _ in blocks]
    sub = spec.subgridspec(len(blocks) + 1, 2, height_ratios=heights, width_ratios=[1, 40], hspace=0.04, wspace=0.015)
    band = fig.add_subplot(sub[0, 1])
    chr_band(band, chr_names, chr_starts, n_windows, min_width=min_width)
    if title:
        band.set_title(title, pad=9)
    names, edges = _chr_edges(chr_names, chr_starts, n_windows)
    im = None
    for i, (label, X, colour) in enumerate(blocks, start=1):
        bar, ax = fig.add_subplot(sub[i, 0]), fig.add_subplot(sub[i, 1])
        im = ax.imshow(X, aspect="auto", cmap="bwr", norm=norm or CNV_NORM, interpolation="nearest", rasterized=True)
        for b in edges[1:-1]:
            ax.axvline(b - 0.5, c=CHR_SEP, lw=0.4)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True); s.set_linewidth(0.4); s.set_color("#555555")
        bar.add_patch(Rectangle((0, 0), 1, 1, color=colour, transform=bar.transAxes))
        bar.set_axis_off()
        bar.text(-0.5, 0.5, label, transform=bar.transAxes, ha="right", va="center", fontsize=label_size)
    return im


def cnv_colorbar(fig, im, rect, orientation="vertical", ticks=None, label="CNV signal"):
    cax = fig.add_axes(rect)
    cb = fig.colorbar(im, cax=cax, orientation=orientation, ticks=ticks or [-VMAX, 0, VMAX])
    cb.outline.set_linewidth(0.4)
    cax.tick_params(labelsize=5, length=2, width=0.4)
    (cax.set_ylabel if orientation == "vertical" else cax.set_xlabel)(label, fontsize=6)
    return cax


def scale_bar(ax, x, y, length_um, text, colour="k", fontsize=6, below=True):
    """Horizontal scale bar starting at (x, y) in data units (y axis inverted for tissue maps)."""
    ax.plot([x, x + length_um], [y, y], c=colour, lw=1, solid_capstyle="butt")
    ax.text(x + length_um / 2, y, text, ha="center", va="top" if below else "bottom", fontsize=fontsize, color=colour)


def violins(ax, groups, background_colour, dot_colour, labels, aucs=None, dot_edge="white"):
    """One violin (background cells) + jittered dots (cells of interest) per position."""
    rng = np.random.default_rng(0)
    for i, (bg, dots) in enumerate(groups):
        bg = np.asarray(bg, dtype=float)
        parts = ax.violinplot(bg[~np.isnan(bg)], positions=[i], showextrema=False, widths=0.8)
        for body in parts["bodies"]:
            body.set_facecolor(background_colour); body.set_alpha(0.35); body.set_edgecolor("none")
        dots = np.asarray(dots, dtype=float)
        ax.scatter(i + rng.uniform(-0.13, 0.13, dots.size), dots, s=7, c=dot_colour, linewidths=0.3,
                   edgecolors=dot_edge, zorder=3)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(labels)
    ax.axvline(0.5, c="#888888", lw=0.5, ls=":")


def letter(fig, where, s, dx=-0.04, dy=0.006):
    bb = where.get_position(fig) if isinstance(where, SubplotSpec) else where.get_position()
    fig.text(bb.x0 + dx, bb.y1 + dy, s, fontsize=LETTER_SIZE, weight="bold", va="bottom")


def placeholder(fig, where):
    if KIDNEY_PLACEHOLDER:
        bb = where.get_position(fig) if isinstance(where, SubplotSpec) else where.get_position()
        fig.text(bb.x1, bb.y1 + 0.004, "PLACEHOLDER: previous annotation (new sweep / labels pending)",
                 ha="right", va="bottom", fontsize=5.5, color="#C00000", weight="bold")


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    for ext in ("pdf", "png", "svg"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.04)
    print(f"saved {OUT}/{name}.(pdf|png|svg)")


def read_section(path: Path):
    """X_cnv, res 0.1 clusters, cell types and chromosome positions of an InSituCNV section run."""
    with h5py.File(path, "r") as f:
        obs = read_elem(f["obs"])
        X = read_elem(f["obsm"]["X_cnv"])
        chr_pos = {k: int(v) for k, v in read_elem(f["uns"]["cnv"]["chr_pos"]).items()}
    X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
    return obs, X, chr_pos
