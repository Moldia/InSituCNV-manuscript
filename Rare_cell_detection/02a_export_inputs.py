#!/usr/bin/env python3
"""Export 1105 BL as plain files for the R methods (highSpaClone, SlideCNA).

Writes results/methods/input/:
  counts.mtx      raw counts, genes x cells (MatrixMarket)
  genes.txt       gene symbols (rows of counts.mtx)
  cells.txt       cell ids = obs_names of 1105_BL.h5ad (columns of counts.mtx)
  location.csv    cell.id, x, y (micrometres, obsm["spatial"])
  annotation.csv  cell.id, cell.label (cell_type_oct25)
  beads.csv       SlideCNA metadata: bc, cluster_type (Epithelial = Malignant, else Normal),
                  pos_x, pos_y – the same prior every method gets (non-epithelial = reference)
  gene_pos.csv    SlideCNA gene table: GENE, chr, start, end, rel_gene_pos (same gene
                  annotation as the InSituCNV benchmark adapter)
No pathology labels are exported; methods only see expression, position and cell type.
Existing files are not rewritten.

Run with insitucnv_env:  python 02a_export_inputs.py
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "../Testing_iCNV_methods/scripts"))
import _anndata_compat  # noqa: F401,E402

import anndata as ad  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.io  # noqa: E402
from scipy import sparse  # noqa: E402

H5AD = HERE / "../Breast_cancer_Xenium5K/01_InSituCNV/data/1105_BL.h5ad"
GENE_ANNOTATION = HERE / "../Breast_cancer_Xenium5K/01_InSituCNV/data/maynard2020_3k.h5ad"
OUT = HERE / "results/methods/input"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    adata = ad.read_h5ad(H5AD)
    cells = adata.obs_names.astype(str)
    xy = adata.obsm["spatial"]
    cell_type = adata.obs["cell_type_oct25"].astype(str).to_numpy()

    if not (OUT / "counts.mtx").exists():
        counts = sparse.csr_matrix(adata.layers["raw_counts"]).T.tocoo()  # genes x cells
        scipy.io.mmwrite(OUT / "counts.mtx", counts, field="integer")
        pd.Series(adata.var_names.astype(str)).to_csv(OUT / "genes.txt", index=False, header=False)
        pd.Series(cells).to_csv(OUT / "cells.txt", index=False, header=False)
        pd.DataFrame({"cell.id": cells, "x": xy[:, 0], "y": xy[:, 1]}).to_csv(OUT / "location.csv", index=False)
        pd.DataFrame({"cell.id": cells, "cell.label": cell_type}).to_csv(OUT / "annotation.csv", index=False)

    if not (OUT / "gene_pos.csv").exists():
        pd.DataFrame({
            "bc": cells,
            "cluster_type": ["Malignant" if t == "Epithelial" else "Normal" for t in cell_type],
            "pos_x": xy[:, 0],
            "pos_y": xy[:, 1],
        }).to_csv(OUT / "beads.csv", index=False)
        ann = ad.read_h5ad(GENE_ANNOTATION, backed="r").var
        ann = ann[["gene_name", "chromosome", "start", "end"]].drop_duplicates("gene_name")
        ann = ann[ann["gene_name"].isin(adata.var_names)]
        ann = ann[ann["chromosome"].astype(str).str.fullmatch(r"chr([1-9]|1[0-9]|2[0-2])")]
        ann = ann.assign(start=pd.to_numeric(ann["start"]), end=pd.to_numeric(ann["end"]))
        ann = ann.rename(columns={"gene_name": "GENE", "chromosome": "chr"})
        ann["chr_num"] = ann["chr"].str.replace("chr", "").astype(int)
        ann = ann.sort_values(["chr_num", "start"])
        ann["rel_gene_pos"] = ann.groupby("chr").cumcount() + 1
        ann[["GENE", "chr", "start", "end", "rel_gene_pos"]].to_csv(OUT / "gene_pos.csv", index=False)
    print(f"exported {adata.n_obs} cells x {adata.n_vars} genes to {OUT}")


if __name__ == "__main__":
    main()
