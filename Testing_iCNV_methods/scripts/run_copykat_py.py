#!/usr/bin/env python3
"""Run the official CopyKAT-Python implementation and standardize outputs."""

from __future__ import annotations

import argparse
import json
import os
import pickle
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


def _csv_values(value: str) -> list[str]:
    return [part.strip() for part in str(value).split(",") if part.strip()]


def _first_column(frame: pd.DataFrame, names: list[str]) -> str:
    for name in names:
        if name in frame:
            return name
    raise ValueError(f"CopyKAT-Python output is missing columns; expected one of {names}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h5ad", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--sample", required=True)
    parser.add_argument("--counts-layer", default="raw_counts")
    parser.add_argument("--profile-obs-column", default="benchmark_status")
    parser.add_argument("--profile-obs-values", default="tumor")
    parser.add_argument("--n-cores", type=int, default=4)
    parser.add_argument("--native-only", action="store_true")
    parser.add_argument("--reuse-native-output", action="store_true")
    args = parser.parse_args()

    outdir = Path(args.outdir).resolve()
    native_dir = outdir / "native"
    native_dir.mkdir(parents=True, exist_ok=True)
    adata = ad.read_h5ad(Path(args.h5ad).resolve())
    if args.counts_layer not in adata.layers:
        raise KeyError(f"Missing counts layer: {args.counts_layer}")
    if args.profile_obs_column not in adata.obs:
        raise KeyError(f"Missing profile column: {args.profile_obs_column}")
    counts = adata.layers[args.counts_layer]
    result_path = outdir / "copykat_py_result.pkl"
    if args.reuse_native_output:
        if not result_path.exists():
            raise FileNotFoundError(f"CopyKAT-Python native result is missing: {result_path}")
        with result_path.open("rb") as handle:
            result = pickle.load(handle)
    else:
        try:
            from copykat_py import copykat
        except ImportError as exc:
            raise ImportError(
                "CopyKAT-Python is unavailable. Install the pinned official v1.0.0 source environment."
            ) from exc
        rawmat = {
            "matrix": sparse.csc_matrix(counts.T),
            "genes": adata.var_names.astype(str).to_numpy(),
            "barcodes": adata.obs_names.astype(str).to_numpy(),
        }
        old_cwd = Path.cwd()
        try:
            os.chdir(native_dir)
            result = copykat(
                rawmat=rawmat,
                id_type="S",
                sam_name=args.sample,
                genome="hg20",
                distance="euclidean",
                n_cores=args.n_cores,
            )
        finally:
            os.chdir(old_cwd)
        with result_path.open("wb") as handle:
            pickle.dump(result, handle, protocol=pickle.HIGHEST_PROTOCOL)
    if args.native_only:
        print(f"[copykat_py] native inference done: {result_path}")
        return 0

    prediction = result.get("prediction")
    if not isinstance(prediction, pd.DataFrame):
        raise ValueError("CopyKAT-Python did not return a prediction DataFrame.")
    cell_column = _first_column(prediction, ["cell.names", "cell", "cell_id"])
    call_column = _first_column(prediction, ["copykat.pred", "prediction"])
    native_call = prediction[call_column].astype(str)
    lower = native_call.str.lower()
    calls = pd.DataFrame(
        {
            "cell_id": prediction[cell_column].astype(str),
            "native_call": native_call,
            "cnv_call": np.where(
                lower.eq("aneuploid"), "tumor",
                np.where(lower.eq("diploid"), "normal", "unassigned"),
            ),
        }
    )
    calls.to_csv(outdir / "cell_calls.tsv", sep="\t", index=False)

    profile_values = _csv_values(args.profile_obs_values)
    profile_ids = set(
        adata.obs_names[
            adata.obs[args.profile_obs_column].astype(str).isin(profile_values)
        ].astype(str)
    )
    # CopyKAT-Python's in-memory result["CNAmat"] is bin-level (chrom/chrompos/abspos
    # + cells) with no per-gene annotation. The gene-level CNA that the WES
    # comparison needs is only written to disk as
    # <sample>_copykat_CNA_raw_results_gene_by_cell.txt. Read that instead - this
    # mirrors run_copykat.R and does not touch native inference.
    gene_cna_hits = sorted(native_dir.glob("*_raw_results_gene_by_cell.txt"))
    if not gene_cna_hits:
        raise FileNotFoundError(
            f"CopyKAT-Python gene-by-cell CNA output not found under {native_dir}"
        )
    gene_cna = pd.read_csv(gene_cna_hits[0], sep="\t")
    gene_cna.columns = gene_cna.columns.map(str)
    annotation_columns = ["chromosome_name", "start_position", "end_position", "hgnc_symbol"]
    missing = [c for c in annotation_columns if c not in gene_cna.columns]
    if missing:
        raise ValueError(f"CopyKAT-Python gene CNA table is missing columns: {missing}")
    profile_cells = sorted(profile_ids.intersection(map(str, gene_cna.columns)))
    if not profile_cells:
        raise ValueError("No evaluation Epithelial cells are present in CopyKAT-Python's CNA matrix.")
    values = gene_cna[profile_cells].apply(pd.to_numeric, errors="coerce").mean(axis=1)
    profile = pd.DataFrame(
        {
            "gene": gene_cna["hgnc_symbol"].astype(str),
            "chromosome": gene_cna["chromosome_name"].astype(str).map(
                lambda value: value if value.startswith("chr") else f"chr{value}"
            ),
            "start": pd.to_numeric(gene_cna["start_position"], errors="coerce"),
            "end": pd.to_numeric(gene_cna["end_position"], errors="coerce"),
            "CNV_value": values,
            "n_profile_cells": len(profile_cells),
        }
    ).dropna()
    profile = profile[profile["gene"].str.len() > 0]
    if profile.empty:
        raise ValueError("CopyKAT-Python gene profile is empty after annotation.")
    profile.to_csv(outdir / "gene_profile.tsv", sep="\t", index=False)
    metadata = {
        "method": "copykat_py",
        "version_policy": "official_v1.0.0_under_internal_testing",
        "support_class": "author_demonstrated_Xenium_whole_transcript_targeted_panel_caveat",
        "parameter_policy": "native_biological_defaults",
        "counts_layer": args.counts_layer,
        "n_input_cells": int(adata.n_obs),
        "n_input_genes": int(adata.n_vars),
        "n_prediction_cells": int(len(calls)),
        "n_profile_cells": int(len(profile_cells)),
        "n_profile_genes": int(len(profile)),
    }
    (outdir / "method_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"[copykat_py] done: {outdir / 'gene_profile.tsv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
