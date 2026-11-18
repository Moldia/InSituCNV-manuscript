#!/usr/bin/env python3
"""Export the prepared benchmark h5ad as plain files for highSpaClone and SlideCNA.

Same files and gene table as Rare_cell_detection/02a_export_inputs.py, so the
benchmark runs match the rare-cell runs:
  counts.mtx      raw counts, genes x cells (MatrixMarket)
  genes.txt       gene symbols (rows of counts.mtx)
  cells.txt       cell ids (columns of counts.mtx)
  location.csv    cell.id, x, y (obsm["spatial"])
  annotation.csv  cell.id, cell.label (cell type; highSpaClone reference selection)
  beads.csv       SlideCNA metadata: bc, cluster_type (tumor status = Malignant, else Normal), pos_x, pos_y
  gene_pos.csv    SlideCNA gene table: GENE, chr, start, end, rel_gene_pos (autosomes only)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import _anndata_compat  # noqa: F401
import anndata as ad
import pandas as pd
import scipy.io
from scipy import sparse


def gene_positions(annotation_var: pd.DataFrame, genes) -> pd.DataFrame:
    ann = annotation_var[["gene_name", "chromosome", "start", "end"]].drop_duplicates("gene_name")
    ann = ann[ann["gene_name"].isin(set(genes))]
    ann = ann[ann["chromosome"].astype(str).str.fullmatch(r"chr([1-9]|1[0-9]|2[0-2])")]
    ann = ann.assign(start=pd.to_numeric(ann["start"]), end=pd.to_numeric(ann["end"]))
    ann = ann.rename(columns={"gene_name": "GENE", "chromosome": "chr"})
    ann["chr_num"] = ann["chr"].astype(str).str.replace("chr", "").astype(int)
    ann = ann.sort_values(["chr_num", "start"])
    ann["rel_gene_pos"] = ann.groupby("chr").cumcount() + 1
    return ann[["GENE", "chr", "start", "end", "rel_gene_pos"]].reset_index(drop=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h5ad", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--counts-layer", default="raw_counts")
    parser.add_argument("--cell-type-column", default="cell_type_oct25")
    parser.add_argument("--status-column", default="benchmark_status")
    parser.add_argument("--tumor-values", default="tumor")
    parser.add_argument("--coordinate-key", default="spatial")
    parser.add_argument("--gene-annotation-h5ad", required=True)
    args = parser.parse_args()

    out = Path(args.outdir) / "input"
    out.mkdir(parents=True, exist_ok=True)
    adata = ad.read_h5ad(args.h5ad)
    cells = adata.obs_names.astype(str)
    xy = adata.obsm[args.coordinate_key]
    cell_type = adata.obs[args.cell_type_column].astype(str).to_numpy()
    tumor = adata.obs[args.status_column].astype(str).isin(args.tumor_values.split(",")).to_numpy()

    counts = sparse.csr_matrix(adata.layers[args.counts_layer]).T.tocoo()
    scipy.io.mmwrite(out / "counts.mtx", counts, field="integer")
    pd.Series(adata.var_names.astype(str)).to_csv(out / "genes.txt", index=False, header=False)
    pd.Series(cells).to_csv(out / "cells.txt", index=False, header=False)
    pd.DataFrame({"cell.id": cells, "x": xy[:, 0], "y": xy[:, 1]}).to_csv(out / "location.csv", index=False)
    pd.DataFrame({"cell.id": cells, "cell.label": cell_type}).to_csv(out / "annotation.csv", index=False)
    pd.DataFrame({
        "bc": cells,
        "cluster_type": ["Malignant" if t else "Normal" for t in tumor],
        "pos_x": xy[:, 0],
        "pos_y": xy[:, 1],
    }).to_csv(out / "beads.csv", index=False)
    annotation = ad.read_h5ad(args.gene_annotation_h5ad, backed="r").var
    gene_pos = gene_positions(annotation, adata.var_names)
    gene_pos.to_csv(out / "gene_pos.csv", index=False)

    preparation = {
        "n_cells": int(adata.n_obs),
        "n_genes": int(adata.n_vars),
        "n_malignant": int(tumor.sum()),
        "n_genes_with_autosomal_position": int(len(gene_pos)),
    }
    (out / "preparation.json").write_text(json.dumps(preparation, indent=2) + "\n")
    print(f"[prepare] {preparation}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
