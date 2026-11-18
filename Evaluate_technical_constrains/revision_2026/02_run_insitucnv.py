"""Run InSituCNV (fixed package: smoothing -> infercnvpy) or plain infercnvpy on each run input.

Arms (config_revision.yaml): smooth_k20 = InSituCNV smoothing with k = 20; nosmooth (k = 1) =
normalize + log1p only, as the --no-smoothing mode of the benchmark adapter
(Testing_iCNV_methods/.../run_insitucnv.py). inferCNV step/lfc_clip as in HER2 practice.
Leiden clustering at fixed resolutions (no tuning towards the true number of subclones).
Writes a slim output per run x arm; resumable (existing outputs are skipped).

Usage: python 02_run_insitucnv.py [--templates T01 ...] [--arms smooth_k20 nosmooth]
                                  [--run-ids ID ...] [--n-jobs 4]
"""

import argparse
import time

import infercnvpy as cnv
import insitucnv.tl  # noqa: F401  (installed fixed package; submodules are not auto-imported)
import insitucnv as icv
import numpy as np
import pandas as pd
import scanpy as sc
from joblib import Parallel, delayed
from scipy import sparse

from _common import CONFIG, RUNS_MANIFEST, input_path, log_status, output_path


def run_one(run_id, arm, smoothing_neighbors, window_size, step):
    if output_path(run_id, arm).exists():
        return run_id, arm, "skipped"
    t0 = time.time()
    try:
        params = CONFIG["insitucnv"]
        adata = sc.read_h5ad(input_path(run_id))
        adata = adata[:, adata.var["chromosome"].notna()].copy()
        adata.X = adata.layers["CNV_simulated_raw"].copy()

        if smoothing_neighbors > 1:
            icv.tl.prepare_cnv_input(
                adata,
                raw_layer="CNV_simulated_raw",
                target_sum=params["target_sum"],
                smoothing_neighbors=smoothing_neighbors,
                add_gene_positions=False,
            )
            graph_k = int(adata.uns["cnv_smoothing"]["params"]["n_neighbors"])
        else:
            sc.pp.normalize_total(adata, target_sum=params["target_sum"])
            sc.pp.log1p(adata)
            graph_k = 1
        cnv.tl.infercnv(
            adata,
            reference_key=params["reference_key"],
            reference_cat=params["reference_cat"],
            window_size=window_size,
            step=step,
            lfc_clip=params["lfc_clip"],
            calculate_gene_values=True,
        )
        cnv.tl.pca(adata)
        cnv.pp.neighbors(adata)
        for res in CONFIG["evaluation"]["leiden_resolutions"]:
            cnv.tl.leiden(adata, resolution=res, key_added=f"cnv_leiden_res{res}")

        out = sc.AnnData(obs=adata.obs.copy(), var=adata.var[["feature_name", "chromosome", "start", "end"]].copy())
        out.obsm["X_cnv_pca"] = adata.obsm["X_cnv_pca"]
        gene_values = adata.layers["gene_values_cnv"]
        gene_values = gene_values.toarray() if sparse.issparse(gene_values) else np.asarray(gene_values)
        out.layers["gene_values_cnv"] = gene_values.astype(np.float32)
        out.layers["CNV_GT"] = adata.layers["CNV_GT"]
        out.layers["CNV_simulated_raw"] = adata.layers["CNV_simulated_raw"]
        out.uns["run"] = adata.uns["run"]
        out.uns["arm"] = arm
        out.uns["smoothing_graph_n_neighbors"] = graph_k
        out.uns["infercnv"] = {"window_size": int(window_size), "step": int(step), "lfc_clip": float(params["lfc_clip"])}
        out.write_h5ad(output_path(run_id, arm), compression="gzip")
        log_status(f"{run_id}_{arm}", "infercnv", "success", time.time() - t0)
        return run_id, arm, "success"
    except Exception as e:  # keep the batch running; failures are logged
        log_status(f"{run_id}_{arm}", "infercnv", "failed", time.time() - t0, repr(e))
        return run_id, arm, f"failed: {e!r}"


def main(template_ids, arms, run_ids, n_jobs):
    runs = pd.read_csv(RUNS_MANIFEST)
    if template_ids:
        runs = runs[runs["template_id"].isin(template_ids)]
    if arms:
        runs = runs[runs["arm"].isin(arms)]
    if run_ids:
        runs = runs[runs["run_id"].isin(run_ids)]
    results = Parallel(n_jobs=n_jobs)(
        delayed(run_one)(r.run_id, r.arm, int(r.smoothing_neighbors), int(r.window_size), int(r.step))
        for r in runs.itertuples(index=False)
    )
    print(pd.Series([s.split(":")[0] for *_, s in results]).value_counts().to_string())
    for run_id, arm, status in results:
        if status.startswith("failed"):
            print(run_id, arm, status)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--templates", nargs="*", default=None)
    parser.add_argument("--arms", nargs="*", default=None)
    parser.add_argument("--run-ids", nargs="*", default=None)
    parser.add_argument("--n-jobs", type=int, default=CONFIG["n_jobs"])
    args = parser.parse_args()
    main(args.templates, args.arms, args.run_ids, args.n_jobs)
