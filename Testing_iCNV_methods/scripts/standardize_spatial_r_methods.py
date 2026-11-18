#!/usr/bin/env python3
"""Standardize highSpaClone and SlideCNA native output to gene_profile.tsv.

Both methods report a ratio to the reference (1 = neutral). The tumour profile is
put on the benchmark's zero-centred scale as log2 of the mean ratio, per gene:

- highSpaClone: obj@cna.data is cells x bins (running mean over `window_size`
  genes, every `step`-th window, per chromosome). Mean over the profile cells,
  log2, and each gene takes the value of the bin whose centre is nearest to it.
- SlideCNA: dat_bin_scaled is gene x bin (bins of ~12 cells, built within the
  Malignant label). Per gene, mean of the bin values weighted by cells per bin
  (= mean over cells), then log2.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

EXCLUDED_CHROMOSOMES = {"chrX", "chrY", "chrM"}


def _chromosome_number(name: str) -> int:
    digits = "".join(ch for ch in str(name) if ch.isdigit())
    return int(digits) if digits else 10**6


def highspaclone_gene_bins(gene_order: pd.DataFrame, window_size: int, step: int) -> pd.DataFrame:
    """Assign each gene to its highSpaClone bin (`chr_k` column of cna.data).

    Mirrors highSpaClone's running_mean: per chromosome the filter output has
    n_genes - window_size + 1 positions and every `step`-th is kept, so bin k
    (1-based) is centred on gene (k - 1) * step + (window_size + 1) / 2.
    Chromosomes with no more genes than the window are averaged into one bin.
    """
    rows = []
    genes = gene_order[~gene_order["chromosome"].isin(EXCLUDED_CHROMOSOMES)]
    for chromosome in sorted(genes["chromosome"].unique(), key=_chromosome_number):
        chrom = genes[genes["chromosome"] == chromosome]
        n_genes = len(chrom)
        if window_size < n_genes:
            n_bins = len(range(0, n_genes - window_size + 1, step))
            centres = np.arange(n_bins) * step + (window_size - 1) / 2
            position = np.arange(n_genes)
            bin_index = np.abs(position[:, None] - centres[None, :]).argmin(axis=1)
        else:
            bin_index = np.zeros(n_genes, dtype=int)
        rows.append(chrom.assign(bin=[f"{chromosome}_{k + 1}" for k in bin_index]))
    return pd.concat(rows, ignore_index=True)


def highspaclone_profile(
    cna: pd.DataFrame, gene_order: pd.DataFrame, cells, window_size: int, step: int
) -> pd.DataFrame:
    """cna: cells x bins (index = cell id). Returns the per-gene log2 profile."""
    profile_cells = cna.index.intersection(pd.Index(cells))
    if len(profile_cells) == 0:
        raise ValueError("No profile cells remain in highSpaClone's CNA matrix.")
    mean_ratio = cna.loc[profile_cells].mean(axis=0)
    gene_bins = highspaclone_gene_bins(gene_order, window_size, step)
    expected, observed = set(gene_bins["bin"]), set(cna.columns)
    if expected != observed:
        raise ValueError(
            "Bin layout does not match highSpaClone output; "
            f"missing {sorted(expected - observed)[:5]}, unexpected {sorted(observed - expected)[:5]}"
        )
    with np.errstate(divide="ignore", invalid="ignore"):
        log_ratio = np.log2(mean_ratio)
    return pd.DataFrame({
        "gene": gene_bins["gene"].to_numpy(),
        "chromosome": gene_bins["chromosome"].to_numpy(),
        "start": gene_bins["start"].to_numpy(),
        "end": gene_bins["end"].to_numpy(),
        "CNV_value": log_ratio.reindex(gene_bins["bin"]).to_numpy(),
        "n_profile_cells": len(profile_cells),
    })


def slidecna_profile(bins: pd.DataFrame) -> pd.DataFrame:
    """bins: long table (bin, GENE, chr, start, end, N_bin, value) of Malignant bins."""
    weighted = bins.assign(weighted=bins["value"] * bins["N_bin"])
    grouped = weighted.groupby(["GENE", "chr", "start", "end"], sort=False)
    mean_ratio = grouped["weighted"].sum() / grouped["N_bin"].sum()
    n_cells = int(bins.drop_duplicates("bin")["N_bin"].sum())
    with np.errstate(divide="ignore", invalid="ignore"):
        log_ratio = np.log2(mean_ratio)
    profile = log_ratio.rename("CNV_value").reset_index().rename(
        columns={"GENE": "gene", "chr": "chromosome"}
    )
    profile["n_profile_cells"] = n_cells
    return profile


def _finite(profile: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    keep = np.isfinite(profile["CNV_value"].to_numpy(float))
    return profile[keep], int((~keep).sum())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=["highspaclone", "slidecna"])
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--obs")
    parser.add_argument("--profile-obs-column", default="benchmark_status")
    parser.add_argument("--profile-obs-values", default="tumor")
    parser.add_argument("--window-size", type=int, default=101)
    parser.add_argument("--step", type=int, default=50)
    parser.add_argument("--source-revision", default="unknown")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    native = outdir / "native"
    metadata = {"method": args.method, "source_revision": args.source_revision,
                "profile_scale": "log2 of mean ratio to reference"}

    if args.method == "highspaclone":
        obs = pd.read_csv(args.obs, sep="\t", index_col=0)
        obs.index = obs.index.astype(str)
        values = set(args.profile_obs_values.split(","))
        cells = obs.index[obs[args.profile_obs_column].astype(str).isin(values)]
        cna = pd.read_csv(native / "cna_data.tsv.gz", sep="\t", index_col=0)
        cna.index = cna.index.astype(str)
        gene_order = pd.read_csv(native / "gene_order.tsv", sep="\t")
        profile = highspaclone_profile(cna, gene_order, cells, args.window_size, args.step)

        cluster = pd.read_csv(native / "cluster.tsv", sep="\t")
        cluster["cell.id"] = cluster["cell.id"].astype(str)
        native_tumor = cluster.loc[cluster["cell.label"] == "Tumor", "cell.id"]
        native_profile, _ = _finite(
            highspaclone_profile(cna, gene_order, native_tumor, args.window_size, args.step)
        )
        native_profile.to_csv(outdir / "gene_profile_native_tumor.tsv", sep="\t", index=False)

        call = cluster.set_index("cell.id")["cell.label"].map({"Tumor": "tumor", "Other": "normal"})
        calls = pd.DataFrame({"cell_id": obs.index})
        calls["native_call"] = calls["cell_id"].map(cluster.set_index("cell.id")["cell.label"]).fillna("filtered")
        calls["cnv_call"] = calls["cell_id"].map(call).fillna("filtered")
        calls[["cell_id", "cnv_call", "native_call"]].to_csv(outdir / "cell_calls.tsv", sep="\t", index=False)
        metadata.update(window_size=args.window_size, step=args.step,
                        n_cells_returned=int(len(cna)), n_bins=int(cna.shape[1]),
                        profile_selection=f"{args.profile_obs_column} in [{args.profile_obs_values}]")
    else:
        bins = pd.read_csv(native / "malignant_bins.tsv.gz", sep="\t")
        profile = slidecna_profile(bins)
        error_file = native / "slidecna_error.txt"
        metadata.update(n_malignant_bins=int(bins["bin"].nunique()),
                        profile_selection="SlideCNA Malignant bins (= benchmark tumour status)",
                        native_error_after_cna=error_file.read_text().strip() if error_file.exists() else None)

    profile, n_dropped = _finite(profile)
    if profile.empty:
        raise ValueError(f"{args.method}: no finite gene values in the standardized profile.")
    profile.to_csv(outdir / "gene_profile.tsv", sep="\t", index=False)
    metadata.update(n_profile_genes=int(len(profile)), n_non_finite_dropped=n_dropped,
                    n_profile_cells=int(profile["n_profile_cells"].iloc[0]))
    (outdir / "method_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"[standardize] {metadata}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
