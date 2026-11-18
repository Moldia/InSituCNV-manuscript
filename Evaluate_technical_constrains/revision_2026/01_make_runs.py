"""Build the run manifest (run x arm) and slim run inputs (template x count fraction x real panel).

Count downsampling is identical to 03_apply_technical_constraints.ipynb (whole
transcriptome, scanpy.pp.downsample_counts, seed 202); the real panel is applied after
downsampling. Only raw counts (CNV_simulated_raw) and the ground truth are stored;
normalisation and smoothing happen in 02_run_insitucnv.py.

Usage: python 01_make_runs.py [--templates T01 T02 ...]
"""

import argparse
import time

import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse

from _common import CONFIG, RUNS_DIR, RUNS_MANIFEST, TEMPLATE_INDEX, input_path, log_status, panel_genes


def downsample(adata, fraction, seed):
    # Same as apply_count_subsample in 03_apply_technical_constraints.ipynb, without normalisation.
    new = adata.copy()
    new.X = new.layers["CNV_simulated"].copy()
    if fraction != 1.0:
        total_counts = int(fraction * new.X.sum())
        new = sc.pp.downsample_counts(new, total_counts=total_counts, random_state=seed, copy=True)
    return new.X


def build_manifest(templates):
    """One row per run x arm. An arm without its own panels/counts_fractions runs on the full grid."""
    rows = []
    for t in templates.itertuples(index=False):
        for c in CONFIG["counts_fractions"]:
            for panel, spec in CONFIG["panels"].items():
                run_id = f"{t.template_id}_C{c}_{panel}"
                for arm, arm_spec in CONFIG["arms"].items():
                    if c not in arm_spec.get("counts_fractions", [c]) or panel not in arm_spec.get("panels", [panel]):
                        continue
                    rows.append({"run_id": run_id, "arm": arm, "smoothing_neighbors": arm_spec["smoothing_neighbors"],
                                 "template_id": t.template_id, "template_h5ad": t.output_h5ad,
                                 "count_fraction": c, "panel": panel, "window_size": spec["window_size"],
                                 "step": spec["step"], "seed_counts": CONFIG["seeds"]["count_sampling"]})
    return pd.DataFrame(rows)


def main(template_ids):
    templates = pd.read_csv(TEMPLATE_INDEX)
    if template_ids:
        templates = templates[templates["template_id"].isin(template_ids)]
    manifest = build_manifest(templates)

    if RUNS_MANIFEST.exists():
        old = pd.read_csv(RUNS_MANIFEST)
        manifest = pd.concat([old[~old["run_id"].isin(manifest["run_id"])], manifest], ignore_index=True)
    manifest.to_csv(RUNS_MANIFEST, index=False)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    # Inputs (raw counts + truth) are shared by both arms.
    inputs = manifest.drop_duplicates("run_id")
    panels = {p: panel_genes(p) for p in CONFIG["panels"]}
    for t in templates.itertuples(index=False):
        template = sc.read_h5ad(t.output_h5ad)
        todo = inputs[(inputs["template_id"] == t.template_id)]
        for frac, runs in todo.groupby("count_fraction"):
            if all(input_path(r).exists() for r in runs["run_id"]):
                continue
            t0 = time.time()
            counts = sparse.csr_matrix(downsample(template, frac / 100, CONFIG["seeds"]["count_sampling"]))
            for r in runs.itertuples(index=False):
                if input_path(r.run_id).exists():
                    continue
                run = sc.AnnData(X=counts, obs=template.obs[["cell_type", "simulated_subclone"]].copy(),
                                 var=template.var[["feature_name", "chromosome", "start", "end"]].copy())
                run.layers["CNV_simulated_raw"] = counts
                run.layers["CNV_GT"] = sparse.csr_matrix(np.asarray(template.layers["CNV_GT"], dtype=np.int8))
                if panels[r.panel] is not None:
                    run = run[:, panels[r.panel]].copy()
                run.X = None
                run.uns["run"] = {"run_id": r.run_id, "template_id": r.template_id, "count_fraction": int(frac),
                                  "panel": r.panel, "window_size": int(r.window_size), "step": int(r.step)}
                run.write_h5ad(input_path(r.run_id), compression="gzip")
                log_status(r.run_id, "make_run", "success", time.time() - t0)
        print(f"{t.template_id}: inputs written")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--templates", nargs="*", default=None)
    main(parser.parse_args().templates)
