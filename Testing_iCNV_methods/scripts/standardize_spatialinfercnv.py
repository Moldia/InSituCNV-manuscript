#!/usr/bin/env python3
"""Chunked standardization of SpatialInferCNV per-cell HMM output."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


def _csv_values(value: str) -> list[str]:
    return [part.strip() for part in str(value).split(",") if part.strip()]


def _find_hmm(native_dir: Path) -> Path:
    candidates = sorted(native_dir.rglob("*pred_cnv_genes.dat"))
    preferred = [path for path in candidates if "HMMi6" in path.name]
    candidates = preferred or candidates
    if not candidates:
        raise FileNotFoundError("No SpatialInferCNV per-cell HMM gene output was found.")
    return candidates[0]


def standardize_spatialinfercnv(
    *,
    native_dir: Path,
    input_dir: Path,
    obs_path: Path,
    var_path: Path,
    gene_order_path: Path,
    outdir: Path,
    profile_obs_column: str,
    profile_obs_values: list[str],
    chunksize: int = 250_000,
) -> dict:
    outdir.mkdir(parents=True, exist_ok=True)
    hmm_path = _find_hmm(native_dir)
    obs = pd.read_csv(obs_path, sep="\t", dtype=str)
    if profile_obs_column not in obs:
        raise KeyError(f"Profile column is absent from obs: {profile_obs_column}")
    cell_column = obs.columns[0]
    profile_ids = set(
        obs.loc[obs[profile_obs_column].isin(profile_obs_values), cell_column].astype(str)
    )

    var = pd.read_csv(var_path, sep="\t", dtype=str)
    if "gene_ids" not in var:
        raise KeyError("Shared var table must contain the Ensembl column 'gene_ids'.")
    symbol_column = var.columns[0]
    var["gene_id_clean"] = var["gene_ids"].str.replace(r"\..*$", "", regex=True)
    symbol_by_ensembl = dict(zip(var["gene_id_clean"], var[symbol_column]))

    gene_order = pd.read_csv(
        gene_order_path,
        sep="\t",
        header=None,
        names=["gene_id", "chromosome", "start", "end"],
        dtype={"gene_id": str, "chromosome": str},
    )
    gene_order["gene_id"] = gene_order["gene_id"].str.replace(r"\..*$", "", regex=True)
    gene_order = gene_order.drop_duplicates("gene_id", keep="first")

    retained_path = input_dir / "retained_cells.tsv"
    retained = (
        set(pd.read_csv(retained_path, sep="\t", dtype=str).iloc[:, 0])
        if retained_path.exists() else set()
    )
    profile_cells = profile_ids.intersection(retained) if retained else set()
    gene_sums: defaultdict[str, float] = defaultdict(float)
    event_counts: Counter[str] = Counter()
    observed_cells = set()
    n_rows = 0
    n_chunks = 0
    required = {"cell_group_name", "state", "gene"}

    reader = pd.read_csv(
        hmm_path,
        sep="\t",
        usecols=lambda name: name in required,
        dtype={"cell_group_name": str, "gene": str},
        chunksize=chunksize,
    )
    for chunk in reader:
        if required.difference(chunk.columns):
            raise ValueError(
                f"SpatialInferCNV HMM output is missing columns: {sorted(required.difference(chunk.columns))}"
            )
        n_chunks += 1
        n_rows += len(chunk)
        chunk["cell_group_name"] = chunk["cell_group_name"].astype(str)
        chunk["gene_id"] = chunk["gene"].astype(str).str.replace(r"\..*$", "", regex=True)
        chunk["centered_state"] = pd.to_numeric(chunk["state"], errors="raise") - 3
        observed_cells.update(chunk["cell_group_name"].unique())
        event_counts.update(chunk["cell_group_name"].value_counts().to_dict())
        if not profile_cells and not retained:
            selected = chunk[chunk["cell_group_name"].isin(profile_ids)]
        else:
            selected = chunk[chunk["cell_group_name"].isin(profile_cells)]
        sums = selected.groupby("gene_id", sort=False)["centered_state"].sum()
        for gene_id, value in sums.items():
            gene_sums[str(gene_id)] += float(value)

    if n_rows == 0:
        raise ValueError("SpatialInferCNV HMM output is empty.")
    if not retained:
        retained = observed_cells
        profile_cells = profile_ids.intersection(retained)
    if not profile_cells:
        raise ValueError("No evaluation tumor cells remain after SpatialInferCNV QC.")

    assay_gene_ids = set(var["gene_id_clean"])
    profile = gene_order[gene_order["gene_id"].isin(assay_gene_ids)].copy()
    profile["gene"] = profile["gene_id"].map(symbol_by_ensembl).fillna(profile["gene_id"])
    profile["CNV_value"] = profile["gene_id"].map(gene_sums).fillna(0.0) / len(profile_cells)
    profile["n_profile_cells"] = len(profile_cells)
    profile[["gene", "chromosome", "start", "end", "CNV_value", "n_profile_cells"]].to_csv(
        outdir / "gene_profile.tsv", sep="\t", index=False
    )

    scores = pd.DataFrame({"cell_id": sorted(retained)})
    scores["n_altered_genes"] = scores["cell_id"].map(event_counts).fillna(0).astype(int)
    scores["fraction_altered_genes"] = scores["n_altered_genes"] / max(1, len(profile))
    scores.to_csv(outdir / "cell_scores.tsv", sep="\t", index=False)
    metadata = {
        "method": "spatialinfercnv",
        "standardizer": "chunked_python",
        "native_hmm_file": str(hmm_path),
        "native_hmm_bytes": int(hmm_path.stat().st_size),
        "native_hmm_rows": int(n_rows),
        "chunks": int(n_chunks),
        "chunksize": int(chunksize),
        "n_retained_cells": len(retained),
        "n_profile_cells": len(profile_cells),
        "n_profile_genes": len(profile),
        "profile_selection": f"{profile_obs_column} in {profile_obs_values}",
    }
    (outdir / "method_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-dir", required=True)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--obs", required=True)
    parser.add_argument("--var", required=True)
    parser.add_argument("--gene-order-file", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--profile-obs-column", required=True)
    parser.add_argument("--profile-obs-values", default="tumor")
    parser.add_argument("--chunksize", type=int, default=250_000)
    args = parser.parse_args()
    metadata = standardize_spatialinfercnv(
        native_dir=Path(args.native_dir).resolve(),
        input_dir=Path(args.input_dir).resolve(),
        obs_path=Path(args.obs).resolve(),
        var_path=Path(args.var).resolve(),
        gene_order_path=Path(args.gene_order_file).resolve(),
        outdir=Path(args.outdir).resolve(),
        profile_obs_column=args.profile_obs_column,
        profile_obs_values=_csv_values(args.profile_obs_values),
        chunksize=args.chunksize,
    )
    print(f"[spatialinfercnv] standardized {metadata['native_hmm_rows']:,} HMM rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
