#!/usr/bin/env python3
"""Run the method-authored STmut-hires workflow on reformatted Xenium cells."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _anndata_compat  # noqa: F401,E402  registers a null-uns reader for anndata<0.12

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.signal import find_peaks
from scipy.stats import gaussian_kde


def _csv_values(value: str | None) -> list[str]:
    if value is None or not str(value).strip():
        return []
    return [part.strip() for part in str(value).split(",") if part.strip()]


def _git_revision(path: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def _write_string_dataset(group, name: str, values) -> None:
    dtype = h5py.string_dtype(encoding="utf-8")
    group.create_dataset(name, data=np.asarray(values, dtype=object), dtype=dtype)


def _write_10x_h5(
    path: Path,
    matrix,
    barcodes: np.ndarray,
    gene_ids: np.ndarray,
    gene_names: np.ndarray,
) -> None:
    # 10x stores a genes x barcodes CSC matrix.
    matrix = sparse.csc_matrix(matrix.T)
    with h5py.File(path, "w") as handle:
        group = handle.create_group("matrix")
        group.create_dataset("data", data=matrix.data.astype(np.int32, copy=False))
        group.create_dataset("indices", data=matrix.indices.astype(np.int64, copy=False))
        group.create_dataset("indptr", data=matrix.indptr.astype(np.int64, copy=False))
        group.create_dataset("shape", data=np.asarray(matrix.shape, dtype=np.int64))
        _write_string_dataset(group, "barcodes", barcodes)
        features = group.create_group("features")
        _write_string_dataset(features, "id", gene_ids)
        _write_string_dataset(features, "name", gene_names)
        _write_string_dataset(features, "feature_type", np.repeat("Gene Expression", len(gene_ids)))
        _write_string_dataset(features, "genome", np.repeat("GRCh38", len(gene_ids)))


def prepare_stmut_inputs(
    h5ad_path: Path,
    input_dir: Path,
    *,
    counts_layer: str,
    cluster_obs_column: str,
    status_obs_column: str,
    manual_cutoff: int | None = None,
    gene_annotation_h5ad: Path | None = None,
) -> dict:
    input_dir.mkdir(parents=True, exist_ok=True)
    adata = ad.read_h5ad(h5ad_path)
    adata.obs_names_make_unique()
    if counts_layer not in adata.layers:
        raise KeyError(f"counts_layer={counts_layer!r} is absent from the AnnData object.")
    for column in (cluster_obs_column, status_obs_column):
        if column not in adata.obs:
            raise KeyError(f"AnnData obs column is missing: {column!r}")
    if "spatial" not in adata.obsm:
        raise KeyError("AnnData obsm['spatial'] is required by STmut-hires.")
    n_genes_before_mapping = int(adata.n_vars)
    mapping_source = "AnnData.var['gene_ids']"
    unmapped_genes: list[str] = []
    if "gene_ids" not in adata.var:
        if gene_annotation_h5ad is None:
            raise KeyError(
                "AnnData var['gene_ids'] is absent; provide --gene-annotation-h5ad "
                "for an explicit symbol-to-Ensembl format conversion."
            )
        annotation_path = Path(gene_annotation_h5ad).expanduser().resolve()
        if not annotation_path.exists():
            raise FileNotFoundError(f"Gene annotation h5ad is missing: {annotation_path}")
        annotation = ad.read_h5ad(annotation_path, backed="r")
        required = {"gene_name", "ensg"}
        if not required.issubset(annotation.var.columns):
            raise KeyError(
                "Gene annotation h5ad must provide var columns 'gene_name' and 'ensg'."
            )
        symbol_to_ensembl = (
            annotation.var[["gene_name", "ensg"]]
            .dropna()
            .drop_duplicates("gene_name", keep="first")
            .set_index("gene_name")["ensg"]
        )
        mapped = pd.Series(adata.var_names.astype(str), index=adata.var_names).map(
            symbol_to_ensembl
        )
        unmapped_genes = adata.var_names[mapped.isna()].astype(str).tolist()
        keep = mapped.notna().to_numpy()
        adata = adata[:, keep].copy()
        adata.var["gene_ids"] = mapped[keep].astype(str).to_numpy()
        mapping_source = str(annotation_path)

    matrix = adata.layers[counts_layer]
    values = np.asarray(matrix.data if sparse.issparse(matrix) else matrix).ravel()
    if values.size and (np.min(values) < 0 or not np.allclose(values, np.rint(values), atol=1e-6)):
        raise ValueError("STmut-hires requires non-negative integer raw counts.")

    cell_ids = adata.obs_names.astype(str).to_numpy()
    # CSV readers may coerce numeric Xenium identifiers to integers while HDF5
    # preserves them as strings.  Use an adapter-only, nonnumeric barcode and
    # keep the original identifier in the reversible key.
    stmut_barcodes = np.asarray(
        [f"istcell_{index:08d}" for index in range(adata.n_obs)], dtype=str
    )
    # A shared var["gene_ids"] (added during input preparation) can carry blank
    # entries for symbols the annotation did not map and, rarely, two symbols
    # sharing one Ensembl id. STmut-hires needs unique, non-empty gene ids, so
    # drop those genes here (keep first) rather than aborting the run.
    _ids = (
        adata.var["gene_ids"].astype(str).str.replace(r"\..*$", "", regex=True)
    )
    _blank = _ids.isin(["", "nan", "None", "<NA>", "NaN"])
    _dup = _ids.duplicated(keep="first")
    _drop = (_blank | _dup).to_numpy()
    if _drop.any():
        print(
            f"[stmut] dropping {_drop.sum()} genes with missing/duplicate Ensembl ids "
            f"({int(_blank.sum())} blank, {int(_dup.sum())} duplicate)"
        )
        adata = adata[:, ~_drop].copy()
        matrix = adata.layers[counts_layer]
    gene_names = adata.var_names.astype(str).to_numpy()
    gene_ids = (
        adata.var["gene_ids"].astype(str).str.replace(r"\..*$", "", regex=True).to_numpy()
    )
    if pd.Series(gene_ids).duplicated().any():
        raise ValueError("STmut-hires input contains duplicated Ensembl gene identifiers.")

    h5_path = input_dir / "filtered_feature_bc_matrix.h5"
    _write_10x_h5(h5_path, matrix, stmut_barcodes, gene_ids, gene_names)

    cluster_values = adata.obs[cluster_obs_column].astype("string")
    status_values = adata.obs[status_obs_column].astype("string")
    if cluster_values.isna().any() or status_values.isna().any():
        raise ValueError("STmut-hires cluster and tumor/normal annotations cannot contain missing values.")
    categories = sorted(cluster_values.astype(str).unique())
    category_map = {category: index + 1 for index, category in enumerate(categories)}
    cluster_number = cluster_values.astype(str).map(category_map).astype(int)

    cluster_file = input_dir / "Graph-Based.csv"
    pd.DataFrame(
        {
            "Barcode": stmut_barcodes,
            "Graph-based": [f"Cluster {value}" for value in cluster_number],
        }
    ).to_csv(cluster_file, index=False)

    spatial = np.asarray(adata.obsm["spatial"])[:, :2].astype(float)
    if not np.all(np.isfinite(spatial)):
        raise ValueError("STmut-hires requires finite two-dimensional coordinates for every cell.")
    spatial_file = input_dir / "tissue_positions.parquet"
    pd.DataFrame(
        {
            "barcode": stmut_barcodes,
            "array_row": spatial[:, 1],
            "array_col": spatial[:, 0],
        }
    ).to_parquet(spatial_file, index=False)

    cell_key = pd.DataFrame(
        {
            "cell_id": cell_ids,
            "stmut_barcode": stmut_barcodes,
            "source_cluster": cluster_values.astype(str).to_numpy(),
            "stmut_cluster": [f"cluster{value}" for value in cluster_number],
            "status": status_values.astype(str).to_numpy(),
            "x": spatial[:, 0],
            "y": spatial[:, 1],
        }
    )
    status_counts = cell_key.groupby("stmut_cluster")["status"].nunique()
    mixed = status_counts[status_counts > 1]
    if len(mixed):
        raise ValueError(
            "STmut-hires requires a single tumor/normal annotation per expression cluster; "
            f"mixed clusters: {mixed.index.tolist()}"
        )
    annotation = (
        cell_key.groupby("stmut_cluster", as_index=False)["status"]
        .first()
        .rename(columns={"stmut_cluster": "cluster", "status": "annotate"})
    )
    if not set(annotation["annotate"]).issubset({"normal", "tumor"}):
        raise ValueError("STmut-hires annotations must use exactly 'normal' and 'tumor'.")
    annotation_file = input_dir / "annotate.csv"
    annotation.to_csv(annotation_file, index=False)
    cell_key.to_csv(input_dir / "cell_cluster_key.tsv", sep="\t", index=False)
    pd.DataFrame(
        {
            "source_cluster": categories,
            "stmut_cluster": [f"cluster{category_map[value]}" for value in categories],
        }
    ).to_csv(input_dir / "cluster_key.tsv", sep="\t", index=False)

    detected_genes = np.asarray(
        matrix.getnnz(axis=1) if sparse.issparse(matrix) else np.count_nonzero(matrix, axis=1)
    ).ravel()
    if manual_cutoff is None:
        # Audit-only preview of STmut-hires' unchanged native KDE rule
        # (FilterOutCrappyData.get_filter_cutoff, default bw_method=0.1).
        kde = gaussian_kde(detected_genes, bw_method=0.1)
        x_axis = np.linspace(0, max(detected_genes), 1000)
        valleys, _ = find_peaks(-kde(x_axis))
        effective_cutoff = float(
            x_axis[valleys[0]] if len(valleys) else np.percentile(detected_genes, 5)
        )
        cutoff_source = "native_STmut_KDE_preview_bw_0.1"
    else:
        effective_cutoff = float(manual_cutoff)
        cutoff_source = "documented_manual_cutoff"
    retained_at_effective_cutoff = int(np.sum(detected_genes >= effective_cutoff))
    preparation = {
        "input_adapter": "Xenium_iST_AnnData_to_VisiumHD_shaped_contract",
        "official_xenium_support": False,
        "counts_layer": counts_layer,
        "cluster_obs_column": cluster_obs_column,
        "status_obs_column": status_obs_column,
        "barcode_policy": "adapter_generated_nonnumeric_with_reversible_key",
        "n_cells_input": int(adata.n_obs),
        "n_genes_input": int(adata.n_vars),
        "n_genes_before_ensembl_mapping": n_genes_before_mapping,
        "n_genes_after_ensembl_mapping": int(adata.n_vars),
        "n_genes_dropped_missing_ensembl": len(unmapped_genes),
        "genes_dropped_missing_ensembl": unmapped_genes,
        "ensembl_mapping_source": mapping_source,
        "detected_genes_min": int(detected_genes.min()),
        "detected_genes_median": float(np.median(detected_genes)),
        "manual_cutoff": manual_cutoff,
        "effective_filter_cutoff_preview": effective_cutoff,
        "effective_filter_cutoff_source": cutoff_source,
        "n_cells_meeting_effective_filter_cutoff": retained_at_effective_cutoff,
        "n_cells_meeting_manual_cutoff": (
            int(np.sum(detected_genes >= int(manual_cutoff)))
            if manual_cutoff is not None else None
        ),
    }
    (input_dir / "preparation.json").write_text(json.dumps(preparation, indent=2) + "\n")

    return {
        "h5": h5_path,
        "cluster_file": cluster_file,
        "spatial_file": spatial_file,
        "annotation_file": annotation_file,
        "cell_key": cell_key,
        "n_cells": int(adata.n_obs),
        "n_genes": int(adata.n_vars),
        "preparation": preparation,
    }


def load_prepared_stmut_inputs(input_dir: Path) -> dict:
    input_dir = Path(input_dir)
    paths = {
        "h5": input_dir / "filtered_feature_bc_matrix.h5",
        "cluster_file": input_dir / "Graph-Based.csv",
        "spatial_file": input_dir / "tissue_positions.parquet",
        "annotation_file": input_dir / "annotate.csv",
    }
    required = [*paths.values(), input_dir / "cell_cluster_key.tsv", input_dir / "preparation.json"]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Prepared STmut inputs are missing: {missing}")
    cell_key = pd.read_csv(input_dir / "cell_cluster_key.tsv", sep="\t", dtype=str)
    preparation = json.loads((input_dir / "preparation.json").read_text())
    return {
        **paths,
        "cell_key": cell_key,
        "n_cells": int(preparation["n_cells_input"]),
        "n_genes": int(preparation["n_genes_input"]),
        "preparation": preparation,
    }


def _load_stmut_gene_info(stmut_dir: Path) -> pd.DataFrame:
    path = stmut_dir / "src" / "stmut_hires" / "data" / "ensembl-gene-info.hg38.tsv"
    if not path.exists():
        raise FileNotFoundError(f"STmut-hires bundled hg38 gene annotation is missing: {path}")
    info = pd.read_csv(path, sep="\t", low_memory=False)
    required = {
        "Gene stable ID", "Chromosome/scaffold name", "Gene start (bp)",
        "Gene end (bp)", "Gene name",
    }
    missing = required.difference(info.columns)
    if missing:
        raise ValueError(f"Unexpected STmut-hires gene annotation schema: {sorted(missing)}")
    info = info.rename(
        columns={
            "Gene stable ID": "gene_id",
            "Chromosome/scaffold name": "chromosome",
            "Gene start (bp)": "start",
            "Gene end (bp)": "end",
            "Gene name": "gene",
        }
    )[["gene_id", "chromosome", "start", "end", "gene"]]
    info["gene_id"] = info["gene_id"].astype(str).str.replace(r"\..*$", "", regex=True)
    chrom_number = pd.to_numeric(info["chromosome"], errors="coerce")
    info = info.loc[chrom_number.between(1, 22)].copy()
    info["chromosome"] = "chr" + chrom_number.loc[info.index].astype(int).astype(str)
    info = (
        info.sort_values(["gene_id", "start", "end"])
        .groupby("gene_id", as_index=False)
        .agg(
            chromosome=("chromosome", "first"),
            start=("start", "min"),
            end=("end", "max"),
            gene=("gene", "first"),
        )
    )
    return info


def standardize_stmut_outputs(
    native_dir: Path,
    input_dir: Path,
    stmut_dir: Path,
    outdir: Path,
    profile_values: list[str],
) -> dict:
    cdt_path = native_dir / "tables" / "CNVs_OrganizedByGEcluster_UMIcount.cdt"
    summary_path = native_dir / "tables" / "cluster_barcodes_summary.csv"
    if not cdt_path.exists() or not summary_path.exists():
        raise FileNotFoundError(
            "STmut-hires completed without its cluster-sorted CNV table or barcode-group summary."
        )
    cdt = pd.read_csv(cdt_path, sep="\t", low_memory=False)
    if cdt.shape[1] < 3:
        raise ValueError("STmut-hires CNV table has an unexpected schema.")
    meta_columns = list(cdt.columns[:2])
    value_columns = list(cdt.columns[2:])
    ensg_fraction = {
        column: cdt[column].astype(str).str.match(r"^ENSG\d+").mean()
        for column in meta_columns
    }
    ensg_column = max(ensg_fraction, key=ensg_fraction.get)
    if ensg_fraction[ensg_column] >= 0.5:
        cdt["gene_key"] = cdt[ensg_column].astype(str).str.replace(r"\..*$", "", regex=True)
        gene_info_key = "gene_id"
    elif "NAME" in cdt.columns:
        # STmut-hires' .cdt identifies genes in the NAME column as
        # "chrom:start-end:symbol" (no Ensembl IDs anywhere). Take the trailing
        # gene symbol and attach coordinates from the bundled annotation by symbol.
        cdt["gene_key"] = (
            cdt["NAME"].astype(str).str.split(":", n=2, expand=True)[2].str.strip()
        )
        gene_info_key = "gene"
    else:
        raise ValueError("STmut-hires CNV table has no recognizable gene identifier column.")

    units = pd.read_csv(summary_path)
    if "main_barcode" not in units or "merged_barcodes" not in units:
        raise ValueError("STmut-hires barcode summary has an unexpected schema.")
    units["main_barcode"] = units["main_barcode"].astype(str)
    units["n_merged_cells"] = (
        units["merged_barcodes"].fillna("").astype(str).str.split(",").map(len).clip(lower=1)
    )
    cell_key = pd.read_csv(input_dir / "cell_cluster_key.tsv", sep="\t", dtype={"cell_id": str})
    if "stmut_barcode" not in cell_key:
        # Backward compatibility for already completed adapter outputs.
        cell_key["stmut_barcode"] = cell_key["cell_id"].astype(str)
    units = units.merge(
        cell_key[["cell_id", "stmut_barcode", "status", "source_cluster", "stmut_cluster", "x", "y"]],
        left_on="main_barcode",
        right_on="stmut_barcode",
        how="left",
        validate="many_to_one",
    )
    units.to_csv(outdir / "analysis_units.tsv", sep="\t", index=False)

    profile_units = units.loc[units["status"].astype(str).isin(profile_values)].copy()
    available_units = [value for value in profile_units["main_barcode"] if value in value_columns]
    if not available_units:
        raise ValueError("No shared evaluation tumor units are present in STmut-hires's CNV matrix.")
    weights = (
        profile_units.set_index("main_barcode").loc[available_units, "n_merged_cells"].to_numpy(dtype=float)
    )
    weights /= weights.sum()
    values = cdt[available_units].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    profile_values_array = np.nansum(values * weights[np.newaxis, :], axis=1)

    gene_info = _load_stmut_gene_info(stmut_dir)
    if gene_info_key == "gene":
        # Collapse the Ensembl-keyed annotation to one row per gene symbol.
        gene_info = (
            gene_info.sort_values(["gene", "start", "end"])
            .groupby("gene", as_index=False)
            .agg(chromosome=("chromosome", "first"), start=("start", "min"), end=("end", "max"))
        )

    profile = pd.DataFrame({"gene_key": cdt["gene_key"], "CNV_value": profile_values_array})
    profile = profile.merge(
        gene_info, left_on="gene_key", right_on=gene_info_key, how="inner"
    )
    profile["n_profile_units"] = len(available_units)
    profile["n_profile_cells"] = int(
        profile_units.set_index("main_barcode").loc[available_units, "n_merged_cells"].sum()
    )
    profile = profile[
        [
            "gene", "chromosome", "start", "end", "CNV_value",
            "n_profile_units", "n_profile_cells",
        ]
    ].dropna()
    if profile.empty:
        raise ValueError(
            "STmut-hires gene profile is empty after annotation: no genes from the CNV "
            f"table matched the bundled hg38 annotation on {gene_info_key!r}."
        )
    profile.to_csv(outdir / "gene_profile.tsv", sep="\t", index=False)
    return {
        "n_analysis_units": int(len(units)),
        "n_profile_units": int(len(available_units)),
        "n_profile_cells": int(profile["n_profile_cells"].iloc[0]),
        "n_profile_genes": int(len(profile)),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h5ad", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--sample", required=True)
    parser.add_argument("--stmut-dir", required=True)
    parser.add_argument("--stmut-python", required=True)
    parser.add_argument("--counts-layer", default="raw_counts")
    parser.add_argument("--cluster-obs-column", default="cell_type")
    parser.add_argument("--status-obs-column", default="status")
    parser.add_argument("--gene-annotation-h5ad")
    parser.add_argument("--profile-obs-values", default="tumor")
    parser.add_argument("--cores", type=int, default=4)
    parser.add_argument("--num-processes", type=int)
    parser.add_argument("--manual-cutoff", type=int)
    parser.add_argument("--grouping-cutoff", type=int, default=1000)
    parser.add_argument("--window", type=int, default=100)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--native-only", action="store_true")
    parser.add_argument("--reuse-native-output", action="store_true")
    parser.add_argument("--reuse-prepared-input", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    outdir = Path(args.outdir).expanduser().resolve()
    input_dir = outdir / "input"
    native_dir = outdir / "native"
    outdir.mkdir(parents=True, exist_ok=True)
    stmut_dir = Path(args.stmut_dir).expanduser().resolve()
    stmut_python = Path(args.stmut_python).expanduser().resolve()
    if not stmut_python.exists():
        raise FileNotFoundError(f"STmut-hires Python executable not found: {stmut_python}")

    prepared = (
        load_prepared_stmut_inputs(input_dir)
        if args.reuse_prepared_input
        else prepare_stmut_inputs(
            Path(args.h5ad).expanduser().resolve(),
            input_dir,
            counts_layer=args.counts_layer,
            cluster_obs_column=args.cluster_obs_column,
            status_obs_column=args.status_obs_column,
            manual_cutoff=args.manual_cutoff,
            gene_annotation_h5ad=(
                Path(args.gene_annotation_h5ad)
                if args.gene_annotation_h5ad
                else None
            ),
        )
    )
    if args.prepare_only:
        print(f"[stmut] prepared native inputs: {input_dir}")
        return 0

    expected_output = native_dir / "tables" / "CNVs_OrganizedByGEcluster_UMIcount.cdt"
    if not args.reuse_native_output or not expected_output.exists():
        cmd = [
            str(stmut_python),
            "-m", "stmut_hires.main",
            "run",
            "--input_mode", "visiumhd",
            "--exp_h5", str(prepared["h5"]),
            "--cluster_file", str(prepared["cluster_file"]),
            "--spatial_file", str(prepared["spatial_file"]),
            "--annotate_file", str(prepared["annotation_file"]),
            "--output_dir", str(native_dir),
            "--cores", str(int(args.cores)),
            "--cutoff", str(int(args.grouping_cutoff)),
            "--window", str(int(args.window)),
        ]
        if args.manual_cutoff is not None:
            cmd.extend(["--manual_cutoff", str(int(args.manual_cutoff))])
        if args.num_processes is not None:
            cmd.extend(["--num_processes", str(int(args.num_processes))])
        env = os.environ.copy()
        source_path = str(stmut_dir / "src")
        environment_prefix = stmut_python.parent.parent
        env["PYTHONPATH"] = source_path + os.pathsep + env.get("PYTHONPATH", "")
        env["PATH"] = str(stmut_python.parent) + os.pathsep + env.get("PATH", "")
        # STmut-hires documents this activation hook for older Linux systems so
        # compiled dependencies use the environment C++ ABI instead of the host
        # libstdc++.  The benchmark calls the environment Python directly, so it
        # must reproduce that hook explicitly.
        env["LD_LIBRARY_PATH"] = (
            str(environment_prefix / "lib")
            + os.pathsep
            + env.get("LD_LIBRARY_PATH", "")
        )
        cache_dir = outdir / ".cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        env.setdefault("MPLCONFIGDIR", str(cache_dir / "matplotlib"))
        env.setdefault("XDG_CACHE_HOME", str(cache_dir))
        env.setdefault("MPLBACKEND", "Agg")
        policy = "native automatic filtering" if args.manual_cutoff is None else (
            f"panel-adapted manual detected-gene cutoff={args.manual_cutoff}"
        )
        print(f"[stmut] running method-authored workflow ({policy})")
        subprocess.run(cmd, check=True, env=env, cwd=stmut_dir)
    else:
        print("[stmut] reusing existing native output")

    if not expected_output.exists():
        raise FileNotFoundError(
            "STmut-hires exited without its expected native CNA table: "
            f"{expected_output}"
        )
    if args.native_only:
        native_metadata = {
            "method": "stmut-hires",
            "sample_id": args.sample,
            "source_revision": _git_revision(stmut_dir),
            "manual_cutoff": args.manual_cutoff,
            "grouping_cutoff": args.grouping_cutoff,
            "window": args.window,
            "n_input_cells": prepared["n_cells"],
            "n_input_genes": prepared["n_genes"],
            "native_output": str(expected_output),
        }
        (outdir / "native_metadata.json").write_text(
            json.dumps(native_metadata, indent=2) + "\n"
        )
        print(f"[stmut] native inference done: {expected_output}")
        return 0

    summary = standardize_stmut_outputs(
        native_dir,
        input_dir,
        stmut_dir,
        outdir,
        profile_values=_csv_values(args.profile_obs_values),
    )
    metadata = {
        "method": "stmut-hires",
        "sample_id": args.sample,
        "source_revision": _git_revision(stmut_dir),
        "parameter_policy": (
            "stmut-hires_0.1.0_native_defaults"
            if args.manual_cutoff is None
            else "stmut-hires_0.1.0_documented_manual_cutoff_panel_sensitivity"
        ),
        "supervision": "required_cluster_level_tumor_normal_annotation",
        "bulk_cnv_supplied": False,
        "input_adapter": "Xenium_AnnData_to_required_VisiumHD_canonical_files",
        "cluster_obs_column": args.cluster_obs_column,
        "status_obs_column": args.status_obs_column,
        "profile_selection": f"{args.status_obs_column} in [{args.profile_obs_values}]",
        "n_input_cells": prepared["n_cells"],
        "n_input_genes": prepared["n_genes"],
        "manual_cutoff": args.manual_cutoff,
        "grouping_cutoff": args.grouping_cutoff,
        "window": args.window,
        "n_cells_meeting_manual_cutoff": prepared["preparation"]["n_cells_meeting_manual_cutoff"],
        **summary,
    }
    (outdir / "method_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"[stmut] done: {outdir / 'gene_profile.tsv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
