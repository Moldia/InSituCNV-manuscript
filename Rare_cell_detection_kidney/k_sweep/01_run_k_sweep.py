#!/usr/bin/env python3
"""k sweep on the normal kidney section p1n1: InSituCNV with k = 5, 10, 20, 50, 100, 200 neighbours.

k = 1 (no smoothing) is an infercnvpy run with the same adapter and settings: run here for the new
annotation; for the previous annotation it is the method-comparison run. Annotation: see sweep_common.py.
Every k uses the benchmark adapter Testing_iCNV_methods/scripts/run_insitucnv.py (fixed InSituCNV
package: graph with exactly k neighbours built on p1n1) on sweep_common.INPUT (new annotation:
new_annotation/results/input/p1n1.h5ad from 00_prepare_input_new.py), with the kidney
settings: window 60, step 10, lfc_clip 4, reference cell_type_lvl1 in {Immune, Stromal}.
k = 20 is rerun here (Augusta's own k = 20 run used the package wrapper) so only k differs between runs.

Outputs: results/k<k>/ (insitucnv_result.h5ad, cell_calls.tsv, method_metadata.json), logs/k<k>.log
with /usr/bin/time wall time + peak memory. Finished k values are skipped.
Run with insitucnv_env, in tmux:  python 01_run_k_sweep.py
"""
import subprocess
import sys
from pathlib import Path

import sweep_common as sc_

ADAPTER = sc_.HERE / "../../Testing_iCNV_methods/scripts/run_insitucnv.py"
GENE_TABLE = Path("/home/augusta/storage3/Prominent/Human Kidney/Xenium5K/data/maynard2020_3k.h5ad")


def main() -> None:
    (sc_.OUT / "logs").mkdir(parents=True, exist_ok=True)
    for k in sc_.K_VALUES if sc_.NEW else sc_.K_VALUES[1:]:
        outdir = sc_.OUT / f"results/k{k}"
        if (outdir / "cell_calls.tsv").exists():
            print(f"k={k}: done, skipping", flush=True)
            continue
        cmd = ["/usr/bin/time", "-v", sys.executable, str(ADAPTER),
               "--h5ad", str(sc_.INPUT), "--outdir", str(outdir), "--sample", f"p1n1_k{k}",
               "--gene-annotation-h5ad", str(GENE_TABLE), "--counts-layer", "raw_counts",
               "--reference-key", "cell_type_lvl1", "--reference-values", "Immune,Stromal",
               "--profile-obs-column", "cell_type_lvl1", "--profile-obs-values", "Epithelial",
               "--window-size", "60", "--step", "10", "--lfc-clip", "4"]
        cmd += ["--no-smoothing", "--method", "infercnvpy"] if k == 1 else \
            ["--smooth-neighbors", str(k), "--method", "insitucnv"]
        print(f"k={k}: running", flush=True)
        with open(sc_.OUT / f"logs/k{k}.log", "w") as log:
            result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        print(f"k={k}: {'ok' if result.returncode == 0 else f'FAILED (exit {result.returncode})'}", flush=True)


if __name__ == "__main__":
    main()
