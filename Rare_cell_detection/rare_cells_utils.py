"""Shared paths and helpers for the breast rare-cell analysis (1105 BL).

Used by the notebooks 03_truth_and_blind_heatmaps and 04_evaluate_methods, and by ../Figure3_rare_cells.
"""
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from anndata.io import read_elem
from scipy import sparse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "../Testing_iCNV_methods/scripts"))
import _anndata_compat  # noqa: F401,E402  (reads h5ad files written with newer anndata)

H5AD = HERE / "../Breast_cancer_Xenium5K/01_InSituCNV/data/1105_BL.h5ad"
GENE_ANNOTATION = HERE / "../Breast_cancer_Xenium5K/01_InSituCNV/data/maynard2020_3k.h5ad"
# Copy of data_from_Kang/PREDI-HER2_H&E/1105_BL_coordinates.csv (pathologist annotation, Xenium Explorer export).
REGIONS = HERE / "data/1105_BL_pathology_regions.csv"
CELL_TYPE_KEY = "cell_type_oct25"

# CNV runs (outputs of 01_run_k_sweep.py and of the Fig 2 benchmark)
RUNS = HERE / "../Testing_iCNV_methods/results/1105BL/runs"
BENCH = RUNS / "20260828T122808Z-24b896d7/methods"  # CopyKAT-R/Py and SCEVAN
INFERCNVPY_RUN = RUNS / "20260831T092550Z-9c590a7f/methods/infercnvpy/infercnvpy_result.h5ad"
K_SWEEP = HERE / "results/k_sweep_fixed"
K_VALUES = [10, 20, 50, 100, 200]
# Runs that get blind cluster labels (file names in annotation/ and results/blind_clusters/)
BLIND_RUNS = {f"insitucnv_k{k}": K_SWEEP / f"k{k}/insitucnv_result.h5ad" for k in K_VALUES}
BLIND_RUNS["infercnvpy"] = INFERCNVPY_RUN
# Runs scored label-free; k = 1 is infercnvpy with the sweep settings (window 60, step 10, clip 4), Fig 3c
LABEL_FREE_RUNS = {f"InSituCNV k={k}": K_SWEEP / f"k{k}/insitucnv_result.h5ad" for k in K_VALUES}
LABEL_FREE_RUNS["infercnvpy"] = INFERCNVPY_RUN
LABEL_FREE_RUNS["infercnvpy k=1 (window 60)"] = K_SWEEP / "k1/infercnvpy_result.h5ad"


def cnv_matrix(path: Path) -> pd.DataFrame:
    """X_cnv for all cells, indexed by obs_name (read directly, no full AnnData load)."""
    with h5py.File(path, "r") as f:
        index_key = f["obs"].attrs["_index"]
        cells = read_elem(f["obs"][index_key]).astype(str)
        X = read_elem(f["obsm"]["X_cnv"])
    X = X.toarray() if sparse.issparse(X) else np.asarray(X)
    return pd.DataFrame(X, index=cells)


def native_calls(results: Path = HERE / "results") -> dict[str, pd.Series]:
    """Per-cell own tumour/normal calls of highSpaClone, CopyKAT-R/Py and SCEVAN, keyed by cell_id."""
    calls = {}
    hsc = pd.read_csv(results / "methods/highspaclone/cluster_raw.tsv", sep="\t", dtype={"cell.id": str})
    calls["highSpaClone"] = hsc.set_index("cell.id")["cell.label"]
    for method, label in [("copykat_r", "CopyKAT-R"), ("copykat_py", "CopyKAT-Py"), ("scevan", "SCEVAN")]:
        table = pd.read_csv(BENCH / method / "cell_calls.tsv", sep="\t", dtype={"cell_id": str})
        calls[label] = table.set_index("cell_id")["native_call"].astype(str)
    return calls


def draw_regions(ax, regions: pd.DataFrame, lw: float = 1) -> None:
    """Outline the pathology regions: normal breast in blue, invasive in magenta."""
    for selection, poly in regions.groupby("Selection", sort=False):
        pts = np.vstack([poly[["X", "Y"]].to_numpy(), poly[["X", "Y"]].to_numpy()[:1]])
        ax.plot(pts[:, 0], pts[:, 1], lw=lw, c="blue" if selection.startswith("Normal") else "m")
