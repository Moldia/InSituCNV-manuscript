#!/usr/bin/env python3
"""Input for the k sweep on the NEW kidney annotation (KSWEEP_ANNOTATION=new, decision 2026-10-25).

p1n1 loaded with ../utils.load_sections (results/p1_annotated.h5ad, as ../02_insitucnv_per_section.ipynb).
Columns `truth` / `truth_group` as in ../method_comparison/01_prepare_input.py, with the cell types of the new
annotation:
  tumour_16         the 16 candidate cells (../results/xenium_explorer_p1n1_16cells.csv, groups A-D)
  other_epithelial  all other cell_type_lvl1 == Epithelial cells
  non_epithelial    everything else (reference = Immune + Stromal)

Output: new_annotation/results/input/p1n1.h5ad (raw counts in X and layers['raw_counts']). Not rewritten if present.
Run with insitucnv_env:  python 00_prepare_input_new.py
"""
import sys

import pandas as pd

import sweep_common as sc_

sys.path.insert(0, str(sc_.HERE.parent))
import utils  # noqa: E402  (current kidney annotation)

CANDIDATES_CSV = sc_.HERE / "../results/xenium_explorer_p1n1_16cells.csv"


def main() -> None:
    if not sc_.NEW:
        raise SystemExit("only for KSWEEP_ANNOTATION=new")
    if sc_.INPUT.exists():
        print(f"{sc_.INPUT} exists, not rewritten")
        return
    adata = utils.load_sections(["p1n1"])
    adata.obs_names = adata.obs_names.astype(str)
    group = adata.obs["cell_id"].astype(str).map(pd.read_csv(CANDIDATES_CSV).set_index("cell_id")["group"])
    epithelial = adata.obs["cell_type_lvl1"].astype(str) == "Epithelial"
    adata.obs["truth"] = pd.Categorical(
        ["tumour_16" if isinstance(g, str) else ("other_epithelial" if e else "non_epithelial")
         for g, e in zip(group, epithelial)])
    adata.obs["truth_group"] = group.fillna("").str.replace("CNV cluster ", "").to_numpy()
    n16 = int((adata.obs["truth"] == "tumour_16").sum())
    reference = adata.obs["cell_type_lvl1"].isin(utils.SETTINGS["reference_categories"])
    print(f"p1n1: {adata.n_obs} cells x {adata.n_vars} genes, candidate cells {n16}/16, "
          f"epithelial {int(epithelial.sum())}, reference {int(reference.sum())}")
    print(adata.obs["cell_type_lvl1"].value_counts().to_string())
    if n16 != 16:
        raise ValueError(f"expected 16 candidate cells, found {n16}")
    sc_.INPUT.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(sc_.INPUT, compression="gzip")
    print(f"written {sc_.INPUT}")


if __name__ == "__main__":
    main()
