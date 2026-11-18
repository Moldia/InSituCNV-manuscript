"""Shared helpers for the InSituCNV kidney application notebooks."""

from __future__ import annotations

from pathlib import Path

import anndata as ad
import infercnvpy as cnv
import insitucnv as icv
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc

# Input data and the earlier result objects stay in the kidney project folder (outside this repo).
PROJECT_DIR = Path("/home/augusta/storage3/Prominent/Human Kidney/Xenium5K")
APP_DIR = Path(__file__).resolve().parent
RESULTS_DIR = APP_DIR / "results"
FIGURES_DIR = APP_DIR / "figures"

# Input for InSituCNV: p1n1 + p1t1 after QC and manual annotation (notebook 01), raw counts in
# X and layers["raw"], cell types in obs["cell_type_lvl1"] / obs["cell_type_lvl3"].
INPUT_H5AD = RESULTS_DIR / "p1_annotated.h5ad"
GENE_TABLE_H5AD = PROJECT_DIR / "data/maynard2020_3k.h5ad"  # infercnvpy GRCh38 gene positions

PATIENTS = {"p1": {"normal": "p1n1", "tumor": "p1t1"}}


def zarr_table(sample: str) -> Path:
    """Expression table of a section's SpatialData object (written by spatialdata_io.xenium)."""
    return PROJECT_DIR / f"SpatialDatas/{sample}/Xenium5K_human_kidney_{sample}.zarr/tables/table"

# InSituCNV settings (package defaults, used for every run).
SETTINGS = dict(
    smoothing_neighbors=20,
    window_size=60,
    step=10,
    lfc_clip=4.0,
    reference_key="cell_type_lvl1",
    reference_categories=["Immune", "Stromal"],
    resolutions=[0.1, 0.3, 0.5],
)

# GRCh38 centromere boundaries (UCSC centromere track): p arm ends / q arm starts.
ARMS = {"3p": ("chr3", 0, 90_504_854), "5q": ("chr5", 50_059_807, np.inf)}

ORIGINAL_CELLS_CSV = RESULTS_DIR / "original_cells.csv"


def load_sections(samples: list[str]) -> ad.AnnData:
    """Load the given sections with raw counts in X and layers['raw_counts']."""
    full = ad.read_h5ad(INPUT_H5AD, backed="r")
    adata = full[full.obs["sample"].isin(samples)].to_memory()
    full.file.close()

    raw = adata.layers["raw"]
    if not np.allclose(raw.data, np.round(raw.data)):
        raise ValueError("layers['raw'] does not contain integer counts.")
    adata = ad.AnnData(
        X=raw.copy(),
        obs=adata.obs[["cell_id", "sample", "cell_type_lvl1", "cell_type_lvl3", "total_counts"]].copy(),
        var=pd.DataFrame(index=adata.var_names),
        obsm={"spatial": adata.obsm["spatial"]},
        layers={"raw_counts": raw},
    )
    adata.obs["sample"] = adata.obs["sample"].astype(str).astype("category")
    return adata


def gene_reference() -> pd.DataFrame:
    var = ad.read_h5ad(GENE_TABLE_H5AD, backed="r").var
    return var[["gene_name", "chromosome", "start", "end"]].reset_index(drop=True)


def run_insitucnv(adata: ad.AnnData) -> ad.AnnData:
    """Smoothing -> inferCNV -> CNV neighbours -> Leiden at SETTINGS['resolutions'].

    Returns a compact AnnData (no expression layers) with X_cnv, CNV clusters
    (obs['cnv_leiden_res*']) and per-cell 3p/5q means (obs['cnv_3p'], obs['cnv_5q']).
    """
    s = SETTINGS
    adata = icv.tl.prepare_cnv_input(
        adata, raw_layer="raw_counts", smoothing_neighbors=s["smoothing_neighbors"], gene_reference=gene_reference()
    )
    icv.tl.run_infercnv(
        adata,
        reference_key=s["reference_key"],
        reference_categories=s["reference_categories"],
        window_size=s["window_size"],
        step=s["step"],
        lfc_clip=s["lfc_clip"],
    )
    for arm, values in arm_means(adata).items():
        adata.obs[f"cnv_{arm}"] = values
    icv.tl.compute_cnv_neighbors(adata)
    icv.tl.cluster_cnv_resolutions(adata, s["resolutions"])

    return ad.AnnData(
        obs=adata.obs.copy(),
        obsm={k: adata.obsm[k] for k in ("spatial", "X_cnv", "X_cnv_pca")},
        uns={"cnv": adata.uns["cnv"], "insitucnv": adata.uns["insitucnv"], "settings": {k: str(v) for k, v in s.items()}},
    )


def arm_means(adata: ad.AnnData) -> dict[str, np.ndarray]:
    """Per-cell mean of layers['gene_values_cnv'] over genes on each arm in ARMS."""
    values = adata.layers["gene_values_cnv"]
    var = adata.var
    out = {}
    for arm, (chrom, start, end) in ARMS.items():
        genes = ((var["chromosome"] == chrom) & (var["start"] >= start) & (var["start"] < end)).to_numpy()
        arm_values = values[:, genes]
        arm_values = arm_values.toarray() if hasattr(arm_values, "toarray") else np.asarray(arm_values, dtype=float)
        out[arm] = np.nanmean(arm_values, axis=1)
    return out


def add_original_cells(adata: ad.AnnData) -> None:
    """Add obs['original_set']: which earlier finding (if any) each cell belonged to."""
    # The 5 cells are a subset of the 59; keep the more specific label.
    original = pd.read_csv(ORIGINAL_CELLS_CSV).sort_values("n_in_set", ascending=False)
    original["key"] = original["sample"] + ":" + original["cell_id"]
    lookup = original.drop_duplicates("key", keep="last").set_index("key")["set"]
    keys = adata.obs["sample"].astype(str) + ":" + adata.obs["cell_id"].astype(str)
    adata.obs["original_set"] = pd.Categorical(keys.map(lookup).fillna("-"))


def cluster_summary(adata: ad.AnnData, cluster_key: str) -> pd.DataFrame:
    """Size, cells per section, mean 3p/5q and overlap with the original cells, per CNV cluster."""
    obs = adata.obs
    summary = pd.crosstab(obs[cluster_key], obs["sample"])
    summary.insert(0, "n_cells", summary.sum(axis=1))
    summary["mean_3p"] = obs.groupby(cluster_key, observed=True)["cnv_3p"].mean().round(3)
    summary["mean_5q"] = obs.groupby(cluster_key, observed=True)["cnv_5q"].mean().round(3)
    if "original_set" in obs:
        overlap = pd.crosstab(obs[cluster_key], obs["original_set"]).drop(columns="-", errors="ignore")
        summary = summary.join(overlap.add_prefix("orig_"))
    summary["top_cell_type"] = obs.groupby(cluster_key, observed=True)["cell_type_lvl3"].agg(
        lambda x: x.value_counts().index[0]
    )
    return summary.sort_values("n_cells", ascending=False)


def heatmap(adata: ad.AnnData, groupby: str, path: Path | None = None, title: str | None = None, **kwargs) -> None:
    """infercnvpy chromosome heatmap (bwr, ±0.4), optionally saved as PDF."""
    kwargs.setdefault("vmin", -0.4)
    kwargs.setdefault("vmax", 0.4)
    kwargs.setdefault("dendrogram", False)
    axes = cnv.pl.chromosome_heatmap(adata, groupby=groupby, show=False, figsize=(12, 6), **kwargs)
    if title:
        axes["heatmap_ax"].set_title(title)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(path, bbox_inches="tight")
    plt.show()


def spatial_highlight(adata: ad.AnnData, mask: np.ndarray, ax, title: str = "", size: float = 0.5, hit_size: float = 12):
    """All cells in light grey, highlighted cells in red on top."""
    xy = adata.obsm["spatial"]
    ax.scatter(xy[:, 0], xy[:, 1], s=size, c="#d9d9d9", linewidths=0, rasterized=True)
    ax.scatter(xy[mask, 0], xy[mask, 1], s=hit_size, c="#d62728", linewidths=0)
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(f"{title} (n={int(mask.sum())})")


def mean_profile(adata: ad.AnnData, mask: np.ndarray) -> np.ndarray:
    return np.asarray(adata.obsm["X_cnv"][mask].mean(axis=0)).ravel()


def sc_settings() -> None:
    sc.settings.set_figure_params(dpi=80, frameon=False, vector_friendly=True)
    sc.settings.verbosity = 1
