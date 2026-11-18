#!/usr/bin/env python3
"""k sweep: InSituCNV on 1105 BL with different numbers of smoothing neighbours.

Answers reviewer R1 (2026): how does the number of transcriptomic neighbours (k)
used for smoothing trade resolution against robustness? Here measured as whether
the 11 pathology-annotated normal epithelial cells stay separable from tumour cells.

Each k runs the benchmark adapter `Testing_iCNV_methods/scripts/run_insitucnv.py`
with the same parameters as the WES benchmark (window 60, step 10, lfc_clip 4,
non-epithelial reference, CNV Leiden resolution 0.3); only --smooth-neighbors changes.
k = 1 (no smoothing) is an infercnvpy run with the same adapter and settings (--no-smoothing), as in the
kidney sweep; added 2026-10-27 for Supp Fig 2 (W1-1).
Outputs: results/k_sweep_fixed/k<k>/ (cell_calls.tsv, insitucnv_result.h5ad, ...).
Finished k values are skipped.

Run with insitucnv_env:  python 01_run_k_sweep.py
"""
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ADAPTER = HERE / "../Testing_iCNV_methods/scripts/run_insitucnv.py"
H5AD = HERE / "../Breast_cancer_Xenium5K/01_InSituCNV/data/1105_BL.h5ad"
GENE_ANNOTATION = HERE / "../Breast_cancer_Xenium5K/01_InSituCNV/data/maynard2020_3k.h5ad"
REFERENCE = "T_cells,B_cells,Myeloid,Plasma,Fibroblast,Endothelial,Adipocytes,PVLs"
K_VALUES = [1, 10, 20, 50, 100, 200]


def main() -> None:
    env = dict(os.environ, OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", MKL_NUM_THREADS="4")
    for k in K_VALUES:
        outdir = HERE / f"results/k_sweep_fixed/k{k}"
        if (outdir / "cell_calls.tsv").exists():
            print(f"k={k}: done, skipping")
            continue
        cmd = [
            sys.executable, str(ADAPTER),
            "--h5ad", str(H5AD),
            "--outdir", str(outdir),
            "--sample", f"1105BL_k{k}",
            "--gene-annotation-h5ad", str(GENE_ANNOTATION),
            "--reference-key", "cell_type_oct25",
            "--reference-values", REFERENCE,
            "--profile-obs-column", "cell_type_oct25",
            "--profile-obs-values", "Epithelial",
            "--window-size", "60",
            "--step", "10",
            "--lfc-clip", "4",
            "--clone-resolution", "0.3",
        ]
        cmd += ["--no-smoothing", "--method", "infercnvpy"] if k == 1 else \
            ["--smooth-neighbors", str(k), "--method", "insitucnv"]
        print(f"k={k}: running")
        subprocess.run(cmd, check=True, env=env)


if __name__ == "__main__":
    main()
