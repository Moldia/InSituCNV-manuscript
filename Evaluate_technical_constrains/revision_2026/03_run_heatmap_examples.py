"""Rerun a few example conditions (smoothing arm) and keep the windowed CNV matrix for heatmaps.

Same steps and settings as run_one in 02_run_insitucnv.py (InSituCNV smoothing k = 20, then infercnvpy with the
panel's window/step), but the output keeps X_cnv and uns['cnv'] so infercnvpy heatmaps can be drawn. The slim
outputs of 02 are not touched. Output: data/runs_rev2_heatmaps/<run_id>_smooth_k20_CNVinf.h5ad.

Usage: python 03_run_heatmap_examples.py [--template T02]
"""

import argparse
import time

import infercnvpy as cnv
import insitucnv.tl  # noqa: F401  (installed fixed package; submodules are not auto-imported)
import insitucnv as icv
import scanpy as sc

from _common import CONFIG, ROOT, input_path

OUT_DIR = ROOT / "data/runs_rev2_heatmaps"
CONDITIONS = ["C100_full", "C100_xenium_prime_5k", "C10_xenium_prime_5k", "C10_cosmx_wtx", "C100_xenium_v1_377"]
SMOOTHING_NEIGHBORS = CONFIG["arms"]["smooth_k20"]["smoothing_neighbors"]


def heatmap_output(run_id):
    return OUT_DIR / f"{run_id}_smooth_k20_CNVinf.h5ad"


def run(run_id, panel):
    params = CONFIG["insitucnv"]
    spec = CONFIG["panels"][panel]
    adata = sc.read_h5ad(input_path(run_id))
    adata = adata[:, adata.var["chromosome"].notna()].copy()
    adata.X = adata.layers["CNV_simulated_raw"].copy()
    icv.tl.prepare_cnv_input(adata, raw_layer="CNV_simulated_raw", target_sum=params["target_sum"],
                             smoothing_neighbors=SMOOTHING_NEIGHBORS, add_gene_positions=False)
    cnv.tl.infercnv(adata, reference_key=params["reference_key"], reference_cat=params["reference_cat"],
                    window_size=spec["window_size"], step=spec["step"], lfc_clip=params["lfc_clip"])
    out = sc.AnnData(obs=adata.obs[["cell_type", "simulated_subclone"]].copy())
    out.obsm["X_cnv"] = adata.obsm["X_cnv"]
    out.uns["cnv"] = adata.uns["cnv"]
    out.uns["infercnv"] = {"window_size": int(spec["window_size"]), "step": int(spec["step"]),
                           "lfc_clip": float(params["lfc_clip"]), "smoothing_neighbors": SMOOTHING_NEIGHBORS}
    out.write_h5ad(heatmap_output(run_id), compression="gzip")


def main(template):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for cond in CONDITIONS:
        run_id = f"{template}_{cond}"
        if heatmap_output(run_id).exists():
            print(f"skip {run_id}")
            continue
        t0 = time.time()
        run(run_id, cond.split("_", 1)[1])
        print(f"{run_id}: {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--template", default="T02")
    main(parser.parse_args().template)
