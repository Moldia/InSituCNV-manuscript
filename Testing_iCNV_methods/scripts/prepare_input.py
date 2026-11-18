#!/usr/bin/env python3
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _anndata_compat  # noqa: F401,E402  registers a null-uns reader for anndata<0.12

import anndata as ad
import numpy as np
import pandas as pd


def _ensembl_map_from_annotation(annotation_h5ad: Path) -> dict[str, str]:
    """symbol -> Ensembl gene id (version suffix stripped) from a reference h5ad."""
    ann = ad.read_h5ad(Path(annotation_h5ad).expanduser().resolve(), backed="r")
    var = ann.var
    sym_col = "gene_name" if "gene_name" in var else var.index.name or var.columns[0]
    ens_col = next((c for c in ("ensg", "gene_ids", "gene_id", "ensembl") if c in var), None)
    if ens_col is None:
        raise ValueError(
            f"Gene annotation {annotation_h5ad} has no Ensembl column (looked for ensg/gene_ids)."
        )
    symbols = var.index if sym_col not in var else var[sym_col]
    ens = var[ens_col].astype(str).str.replace(r"\..*$", "", regex=True)
    mapping: dict[str, str] = {}
    for s, e in zip(map(str, symbols), ens):
        if s and e and e != "nan" and s not in mapping:
            mapping[s] = e
    return mapping


def _read_input(path: Path):
    suffix = path.suffix.lower()
    if suffix == ".h5ad":
        return ad.read_h5ad(path)
    if suffix == ".zarr":
        try:
            import spatialdata as sd
        except ImportError as e:
            raise ImportError(
                "Reading .zarr requires spatialdata. Install it or provide an .h5ad input."
            ) from e
        sdata = sd.read_zarr(path)
        if not hasattr(sdata, "table"):
            raise ValueError("SpatialData input has no `.table` AnnData.")
        return sdata.table.copy()
    raise ValueError(f"Unsupported input format: {path}")


def _is_scalar_like(x):
    return isinstance(x, (str, int, float, bool, np.integer, np.floating, np.bool_))


def _select_lightweight_columns(df: pd.DataFrame):
    keep = []
    for col in df.columns:
        s = df[col]
        if (
            pd.api.types.is_numeric_dtype(s)
            or pd.api.types.is_bool_dtype(s)
            or isinstance(s.dtype, pd.CategoricalDtype)
        ):
            keep.append(col)
            continue
        if pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s):
            vals = [v for v in s.dropna().head(100).tolist()]
            if all(_is_scalar_like(v) for v in vals):
                keep.append(col)
    return df[keep].copy()


def _csv_values(value):
    if value is None or not str(value).strip():
        return []
    return [part.strip() for part in str(value).split(",") if part.strip()]


def _sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--sample-id", required=True)
    parser.add_argument("--out-h5ad", required=True)
    parser.add_argument("--out-counts", required=True)
    parser.add_argument("--out-obs", required=True)
    parser.add_argument("--out-var", required=True)
    parser.add_argument("--out-metadata", required=False)
    parser.add_argument(
        "--counts-layer",
        default=None,
        help="AnnData layer to export as the common raw-count matrix (default: adata.X).",
    )
    parser.add_argument("--annotation-source-column")
    parser.add_argument("--tumor-values", default="")
    parser.add_argument("--status-column", default="benchmark_status")
    parser.add_argument(
        "--gene-annotation-h5ad",
        default=None,
        help="Reference h5ad for symbol->Ensembl mapping when var lacks 'gene_ids'.",
    )
    args = parser.parse_args()

    in_path = Path(args.input).expanduser().resolve()
    out_h5ad = Path(args.out_h5ad).expanduser().resolve()
    out_counts = Path(args.out_counts).expanduser().resolve()
    out_obs = Path(args.out_obs).expanduser().resolve()
    out_var = Path(args.out_var).expanduser().resolve()

    out_h5ad.parent.mkdir(parents=True, exist_ok=True)
    out_counts.parent.mkdir(parents=True, exist_ok=True)
    out_obs.parent.mkdir(parents=True, exist_ok=True)
    out_var.parent.mkdir(parents=True, exist_ok=True)

    adata = _read_input(in_path)
    adata.obs_names_make_unique()
    adata.var_names_make_unique()

    ensembl_mapping_stats = None
    if "gene_ids" not in adata.var and args.gene_annotation_h5ad:
        mapping = _ensembl_map_from_annotation(Path(args.gene_annotation_h5ad))
        mapped = adata.var_names.to_series().map(mapping)
        adata.var["gene_ids"] = mapped.fillna("").astype(str).to_numpy()
        n_mapped = int((adata.var["gene_ids"] != "").sum())
        ensembl_mapping_stats = {
            "source": str(Path(args.gene_annotation_h5ad)),
            "n_genes": int(adata.n_vars),
            "n_mapped": n_mapped,
            "n_unmapped": int(adata.n_vars - n_mapped),
        }

    tumor_values = set(_csv_values(args.tumor_values))
    annotation_counts = None
    if args.annotation_source_column:
        if args.annotation_source_column not in adata.obs:
            raise KeyError(
                f"annotation source column {args.annotation_source_column!r} is absent from obs"
            )
        if not tumor_values:
            raise ValueError("--tumor-values is required with --annotation-source-column")
        source_values = adata.obs[args.annotation_source_column].astype("string")
        if source_values.isna().any():
            raise ValueError("Benchmark annotation source contains missing values.")
        adata.obs[args.status_column] = pd.Categorical(
            np.where(source_values.astype(str).isin(tumor_values), "tumor", "normal"),
            categories=["normal", "tumor"],
        )
        annotation_counts = {
            str(key): int(value)
            for key, value in adata.obs[args.status_column].value_counts().items()
        }

    if in_path != out_h5ad:
        adata.write_h5ad(out_h5ad, compression="gzip")

    if args.counts_layer:
        if args.counts_layer not in adata.layers:
            raise KeyError(
                f"counts layer {args.counts_layer!r} not found; available: {list(adata.layers.keys())}"
            )
        source = adata.layers[args.counts_layer]
    else:
        source = adata.X
    X = source.toarray() if hasattr(source, "toarray") else np.asarray(source)
    counts = pd.DataFrame(X.T, index=adata.var_names, columns=adata.obs_names)
    counts.to_csv(out_counts, sep="\t", compression="gzip")

    obs = _select_lightweight_columns(adata.obs.copy())
    obs.index.name = "cell_id"
    obs.to_csv(out_obs, sep="\t", compression="gzip")

    var = _select_lightweight_columns(adata.var.copy())
    if "gene_ids" in adata.var and "gene_ids" not in var:
        var.insert(0, "gene_ids", adata.var["gene_ids"].astype(str).to_numpy())
    var.index.name = "gene_id"
    var.to_csv(out_var, sep="\t", compression="gzip")

    if args.out_metadata:
        metadata = {
            "input": str(in_path),
            "input_sha256": _sha256(in_path),
            "counts_layer": args.counts_layer,
            "n_obs": int(adata.n_obs),
            "n_vars": int(adata.n_vars),
            "benchmark_annotation": {
                "source_column": args.annotation_source_column,
                "tumor_values": sorted(tumor_values),
                "status_column": args.status_column if args.annotation_source_column else None,
                "counts": annotation_counts,
                "normal_definition": "all source values not listed as tumor",
                "wes_used": False,
            },
            "ensembl_mapping": ensembl_mapping_stats,
        }
        Path(args.out_metadata).expanduser().resolve().write_text(
            json.dumps(metadata, indent=2) + "\n"
        )

    print(f"[ok] Prepared input for sample={args.sample_id}")


if __name__ == "__main__":
    main()
