#!/usr/bin/env python3
"""InSituCNV benchmark adapter.

Reproduces the established 1105BL InSituCNV notebook. With ``--no-smoothing`` it
runs the same pipeline without InSituCNV's neighbour-based expression smoothing,
which is the plain infercnvpy method InSituCNV is built on (``--method infercnvpy``).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _anndata_compat  # noqa: F401,E402  registers a null-uns reader for anndata<0.12

import anndata as ad
import infercnvpy as cnv
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse


# Use the installed InSituCNV package (insituCNV_package/InSituCNV, editable install in
# insitucnv_env), not the older copy in this repo: that copy silently ignored
# n_neighbors larger than the neighbor graph stored in the h5ad (see
# insituCNV_package/smoothing_fix_manuscript_plan.md).
import insitucnv as icv  # noqa: E402
import insitucnv.pp  # noqa: E402,F401  (submodules are not auto-imported by insitucnv.__init__)
import insitucnv.tl  # noqa: E402,F401


def _csv_values(value: str) -> list[str]:
    return [part.strip() for part in str(value).split(",") if part.strip()]


def _add_genomic_positions(adata: ad.AnnData, annotation_h5ad: Path) -> ad.AnnData:
    annotation = ad.read_h5ad(annotation_h5ad, backed="r")
    table = annotation.var[["gene_name", "gene_id", "ensg", "chromosome", "start", "end"]].copy()
    table = table.drop_duplicates("gene_name", keep="first").set_index("gene_name")
    shared = adata.var_names.intersection(table.index)
    adata = adata[:, adata.var_names.isin(shared)].copy()
    aligned = table.reindex(adata.var_names)
    adata.var["gene_id"] = aligned["gene_id"].to_numpy()
    adata.var["ensg"] = aligned["ensg"].to_numpy()
    adata.var["chromosome"] = aligned["chromosome"].to_numpy()
    adata.var["start"] = pd.to_numeric(aligned["start"]).to_numpy()
    adata.var["end"] = pd.to_numeric(aligned["end"]).to_numpy()
    return adata


def run(args) -> dict:
    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    result_path = outdir / f"{args.method}_result.h5ad"
    reference_values = _csv_values(args.reference_values)
    profile_values = _csv_values(args.profile_obs_values)
    if args.reuse_native_output:
        if not result_path.exists():
            raise FileNotFoundError(f"InSituCNV native result is missing: {result_path}")
        adata = ad.read_h5ad(result_path)
        base_neighbors = adata.uns.get("benchmark_native", {}).get(
            "input_neighbor_graph_n_neighbors"
        )
        base_neighbors = None if base_neighbors is None else int(base_neighbors)
    else:
        adata = ad.read_h5ad(Path(args.h5ad).resolve())
        if args.counts_layer not in adata.layers:
            raise KeyError(f"Missing counts layer: {args.counts_layer}")
        if args.reference_key not in adata.obs:
            raise KeyError(f"Missing reference column: {args.reference_key}")
        base_neighbors = adata.uns.get("neighbors", {}).get("params", {}).get("n_neighbors")
        base_neighbors = None if base_neighbors is None else int(base_neighbors)
        if args.no_smoothing:
            # Plain infercnvpy: no InSituCNV neighbour-based expression smoothing.
            adata.X = adata.layers[args.counts_layer].copy()
            sc.pp.normalize_total(adata, target_sum=args.target_sum)
            sc.pp.log1p(adata)
        else:
            # normalize -> kNN graph with exactly smooth_neighbors, built on this sample
            # (log1p -> 50 PCs) -> smoothing -> normalize + log1p into adata.X.
            icv.tl.prepare_cnv_input(
                adata,
                raw_layer=args.counts_layer,
                target_sum=args.target_sum,
                smoothing_neighbors=args.smooth_neighbors,
                add_gene_positions=False,
            )
        adata = _add_genomic_positions(adata, Path(args.gene_annotation_h5ad).resolve())

        cnv.tl.infercnv(
            adata,
            window_size=args.window_size,
            step=args.step,
            lfc_clip=args.lfc_clip,
            reference_key=args.reference_key,
            reference_cat=reference_values,
            chunksize=args.chunksize,
            calculate_gene_values=True,
        )
        cnv.tl.pca(adata)
        cnv.pp.neighbors(adata)
        cnv.tl.leiden(adata, resolution=args.clone_resolution, key_added="cnv_clone")
        adata.uns["benchmark_native"] = {
            "method": args.method,
            "smoothing_applied": not args.no_smoothing,
            "input_neighbor_graph_n_neighbors": base_neighbors,
            "window_size": args.window_size,
            "step": args.step,
            "lfc_clip": args.lfc_clip,
        }
        adata.write_h5ad(result_path, compression="gzip")

    if args.reference_key not in adata.obs:
        raise KeyError(f"Missing reference column: {args.reference_key}")
    reference_mask = adata.obs[args.reference_key].astype(str).isin(reference_values)
    if not reference_mask.any():
        raise ValueError("No configured InSituCNV reference cells are present.")
    if args.native_only:
        native_metadata = {
            "method": args.method,
            "sample_id": args.sample,
            "native_result": str(result_path),
            "n_cells": int(adata.n_obs),
            "n_genes": int(adata.n_vars),
            "window_size": args.window_size,
            "step": args.step,
        }
        (outdir / "native_metadata.json").write_text(
            json.dumps(native_metadata, indent=2) + "\n"
        )
        return native_metadata

    profile_mask = adata.obs[args.profile_obs_column].astype(str).isin(profile_values).to_numpy()
    if not profile_mask.any():
        raise ValueError("No configured InSituCNV profile cells remain.")
    gene_values = adata.layers["gene_values_cnv"]
    mean_values = np.asarray(gene_values[profile_mask].mean(axis=0)).ravel()
    profile = pd.DataFrame(
        {
            "gene": adata.var_names.astype(str),
            "chromosome": adata.var["chromosome"].astype(str).to_numpy(),
            "start": adata.var["start"].to_numpy(),
            "end": adata.var["end"].to_numpy(),
            "CNV_value": mean_values,
            "n_profile_cells": int(profile_mask.sum()),
        }
    )
    profile.to_csv(outdir / "gene_profile.tsv", sep="\t", index=False)

    clone = adata.obs["cnv_clone"].astype(str)
    adata.obs["benchmark_clone"] = pd.Categorical(
        np.where(profile_mask, "clone_" + clone, "normal")
    )
    calls = pd.DataFrame({"cell_id": adata.obs_names.astype(str)})
    calls["clone_id"] = np.where(profile_mask, clone, "normal")
    calls["cnv_call"] = np.where(profile_mask, "clone_" + clone, "normal")
    calls.to_csv(outdir / "cell_calls.tsv", sep="\t", index=False)
    adata.write_h5ad(result_path, compression="gzip")

    metadata = {
        "method": args.method,
        "sample_id": args.sample,
        "parameter_policy": "established_1105BL_notebook",
        "smoothing_applied": not args.no_smoothing,
        "counts_layer": args.counts_layer,
        "target_sum": args.target_sum,
        "smooth_neighbors_requested": None if args.no_smoothing else args.smooth_neighbors,
        "smoothing_graph": None if args.no_smoothing else adata.uns.get("insitucnv", {}).get("cnv_input"),
        "insitucnv_package": f"{icv.__version__} ({Path(icv.__file__).parent})",
        "input_neighbor_graph_n_neighbors": base_neighbors,
        "window_size": args.window_size,
        "step": args.step,
        "lfc_clip": args.lfc_clip,
        "reference_key": args.reference_key,
        "reference_values": reference_values,
        "profile_selection": f"{args.profile_obs_column} in {profile_values}",
        "n_input_cells": int(adata.n_obs),
        "n_reference_cells": int(reference_mask.sum()),
        "n_profile_cells": int(profile_mask.sum()),
        "n_profile_genes": int(len(profile)),
    }
    (outdir / "method_metadata.json").write_text(json.dumps(metadata, indent=2, default=str) + "\n")
    return metadata


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h5ad", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--sample", required=True)
    parser.add_argument("--gene-annotation-h5ad", required=True)
    parser.add_argument("--counts-layer", default="raw_counts")
    parser.add_argument("--reference-key", default="cell_type_oct25")
    parser.add_argument("--reference-values", required=True)
    parser.add_argument("--profile-obs-column", default="benchmark_status")
    parser.add_argument("--profile-obs-values", default="tumor")
    parser.add_argument("--target-sum", type=float, default=10000)
    parser.add_argument("--smooth-neighbors", type=int, default=100)
    parser.add_argument("--window-size", type=int, default=60)
    parser.add_argument("--step", type=int, default=10)
    parser.add_argument("--lfc-clip", type=float, default=4)
    parser.add_argument("--chunksize", type=int, default=1000)
    parser.add_argument("--clone-resolution", type=float, default=0.3)
    parser.add_argument("--method", default="insitucnv", help="method id for metadata/output")
    parser.add_argument(
        "--no-smoothing",
        action="store_true",
        help="skip InSituCNV expression smoothing (plain infercnvpy)",
    )
    parser.add_argument("--native-only", action="store_true")
    parser.add_argument("--reuse-native-output", action="store_true")
    args = parser.parse_args()
    metadata = run(args)
    if args.native_only:
        print(f"[{args.method}] native inference done: {metadata['native_result']}")
    else:
        print(f"[{args.method}] done: {metadata['n_profile_genes']} genes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
