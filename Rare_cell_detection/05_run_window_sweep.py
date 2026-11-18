#!/usr/bin/env python3
"""Window-size sweep: InSituCNV on 1105 BL with the fixed smoothing (k = 20) and different inferCNV windows.

Fixed-package version of Breast_cancer_Xenium5K/01_InSituCNV/testing_different_window_sizes/ (that notebook is
valid: it rebuilt a 20-neighbour graph before smoothing, W5-4). Same adapter and parameters as 01_run_k_sweep.py
(step 10, lfc_clip 4, non-epithelial reference, CNV Leiden resolution 0.3, k = 20); only --window-size changes.
The tumour profile is the mean over all epithelial cells (as in the k sweep and the Fig 2 benchmark), not over
manually annotated tumour clusters as in the old notebook.
Outputs: results/window_sweep_fixed/w<w>/ (gene_profile.tsv, cell_calls.tsv, ...). Finished windows are skipped.

Run with insitucnv_env:  python 05_run_window_sweep.py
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
WINDOWS = [5, 10, 40, 60, 80, 100, 300]  # as in the manuscript's Supp Fig 2c-d
K = 20


def main() -> None:
    env = dict(os.environ, OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", MKL_NUM_THREADS="4")
    for w in WINDOWS:
        outdir = HERE / f"results/window_sweep_fixed/w{w}"
        if (outdir / "cell_calls.tsv").exists():
            print(f"w={w}: done, skipping")
            continue
        cmd = [
            sys.executable, str(ADAPTER),
            "--h5ad", str(H5AD),
            "--outdir", str(outdir),
            "--sample", f"1105BL_k{K}_w{w}",
            "--gene-annotation-h5ad", str(GENE_ANNOTATION),
            "--reference-key", "cell_type_oct25",
            "--reference-values", REFERENCE,
            "--profile-obs-column", "cell_type_oct25",
            "--profile-obs-values", "Epithelial",
            "--smooth-neighbors", str(K),
            "--window-size", str(w),
            "--step", "10",
            "--lfc-clip", "4",
            "--clone-resolution", "0.3",
            "--method", "insitucnv",
        ]
        print(f"w={w}: running", flush=True)
        subprocess.run(cmd, check=True, env=env)
    print("ALL WINDOWS FINISHED", flush=True)


if __name__ == "__main__":
    main()
