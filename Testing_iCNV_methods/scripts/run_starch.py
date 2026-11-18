#!/usr/bin/env python3
"""Run STARCH on an AnnData object and standardize its outputs.

STARCH expects a genes x spots table whose column names are two-dimensional
coordinates (for example ``12.1x4.7``).  This adapter preserves the original
AnnData cell identifiers in ``cell_coordinate_map.tsv`` and rescales arbitrary
single-cell coordinates to STARCH's distance scale.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import subprocess
import sys
from pathlib import Path
from typing import Iterable

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _anndata_compat  # noqa: F401,E402  registers a null-uns reader for anndata<0.12

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree


def _csv_values(value: str | None) -> list[str]:
    if value is None or not str(value).strip():
        return []
    return [part.strip() for part in str(value).split(",") if part.strip()]


def _matrix_nonzero_per_gene(matrix) -> np.ndarray:
    if sparse.issparse(matrix):
        return np.asarray(matrix.getnnz(axis=0)).ravel()
    return np.count_nonzero(np.asarray(matrix), axis=0)


def _matrix_values_sample(matrix, size: int = 100_000) -> np.ndarray:
    if sparse.issparse(matrix):
        values = np.asarray(matrix.data)
    else:
        values = np.asarray(matrix).ravel()
    if values.size <= size:
        return values
    indices = np.linspace(0, values.size - 1, size, dtype=int)
    return values[indices]


def _validate_counts(matrix, allow_non_integer: bool) -> None:
    values = _matrix_values_sample(matrix)
    if values.size == 0:
        raise ValueError("The selected expression matrix contains no values.")
    if not np.all(np.isfinite(values)):
        raise ValueError("The selected expression matrix contains non-finite values.")
    if np.min(values) < 0:
        raise ValueError("STARCH requires a non-negative expression matrix.")
    if not allow_non_integer and not np.allclose(values, np.rint(values), atol=1e-6):
        raise ValueError(
            "STARCH requires raw counts, but the selected matrix is not integer-valued. "
            "Set counts_layer to the raw-count layer (usually 'raw_counts')."
        )


def _stratified_subsample(
    indices: np.ndarray,
    groups: Iterable,
    max_cells: int,
    seed: int,
) -> np.ndarray:
    """Sample proportionally within groups while retaining at least one per group."""
    groups = pd.Series(list(groups), index=indices).fillna("<NA>").astype(str)
    counts = groups.value_counts(sort=False)
    if len(counts) > max_cells:
        raise ValueError("max_cells is smaller than the number of sampling strata.")

    exact = counts / counts.sum() * max_cells
    quotas = np.floor(exact).astype(int).clip(lower=1)
    while quotas.sum() > max_cells:
        candidates = quotas[quotas > 1]
        if candidates.empty:
            break
        label = (candidates - exact[candidates.index]).idxmax()
        quotas[label] -= 1
    while quotas.sum() < max_cells:
        capacity = counts - quotas
        candidates = capacity[capacity > 0]
        if candidates.empty:
            break
        label = (exact[candidates.index] - quotas[candidates.index]).idxmax()
        quotas[label] += 1

    rng = np.random.default_rng(seed)
    selected = []
    for label, quota in quotas.items():
        candidates = groups.index[groups == label].to_numpy(dtype=int)
        selected.extend(rng.choice(candidates, size=int(quota), replace=False).tolist())
    return np.asarray(sorted(selected), dtype=int)


def _resolve_coordinates(
    adata: ad.AnnData,
    coordinate_key: str,
    x_obs_column: str | None,
    y_obs_column: str | None,
) -> np.ndarray:
    if coordinate_key in adata.obsm:
        coordinates = np.asarray(adata.obsm[coordinate_key])
        if coordinates.ndim != 2 or coordinates.shape[1] < 2:
            raise ValueError(f"adata.obsm[{coordinate_key!r}] must have at least two columns.")
        return coordinates[:, :2].astype(float)
    if x_obs_column and y_obs_column:
        missing = [c for c in (x_obs_column, y_obs_column) if c not in adata.obs]
        if missing:
            raise KeyError(f"Missing coordinate columns in adata.obs: {missing}")
        return adata.obs[[x_obs_column, y_obs_column]].to_numpy(dtype=float)
    raise KeyError(
        f"No adata.obsm[{coordinate_key!r}] found. Set x_obs_column and y_obs_column."
    )


def _scale_coordinates(coordinates: np.ndarray, scale: str) -> tuple[np.ndarray, float]:
    coordinates = coordinates.astype(float, copy=True)
    coordinates -= np.nanmin(coordinates, axis=0)
    if scale == "none":
        factor = 1.0
    elif scale == "median_nn":
        if len(coordinates) < 2:
            raise ValueError("At least two cells are required to estimate coordinate scale.")
        distances, _ = cKDTree(coordinates).query(coordinates, k=2)
        positive = distances[:, 1][np.isfinite(distances[:, 1]) & (distances[:, 1] > 0)]
        if positive.size == 0:
            raise ValueError("Cannot scale coordinates: all selected coordinates are identical.")
        factor = float(np.median(positive))
    else:
        try:
            factor = float(scale)
        except ValueError as exc:
            raise ValueError("coordinate_scale must be 'median_nn', 'none', or a positive number.") from exc
        if not np.isfinite(factor) or factor <= 0:
            raise ValueError("A numeric coordinate_scale must be positive and finite.")
    return coordinates / factor, factor


def _unique_coordinate_names(coordinates: np.ndarray) -> list[str]:
    names: list[str] = []
    seen: set[str] = set()
    for x_value, y_value in coordinates:
        attempt = 0
        while True:
            # Tiny deterministic offsets only resolve coordinates that become identical
            # after text formatting; they are negligible on the normalized distance scale.
            name = f"{x_value + attempt * 1e-8:.10f}x{y_value:.10f}"
            if name not in seen:
                break
            attempt += 1
        names.append(name)
        seen.add(name)
    return names


def _aggregate_duplicate_genes(matrix, gene_symbols: np.ndarray):
    valid = pd.notna(gene_symbols) & (pd.Series(gene_symbols).astype(str).str.strip().to_numpy() != "")
    symbols = np.char.upper(np.asarray(gene_symbols[valid], dtype=str))
    matrix = matrix[:, valid]
    unique_symbols, inverse = np.unique(symbols, return_inverse=True)
    if len(unique_symbols) == len(symbols):
        return matrix, unique_symbols

    aggregator = sparse.csr_matrix(
        (np.ones(len(inverse), dtype=np.int8), (np.arange(len(inverse)), inverse)),
        shape=(len(inverse), len(unique_symbols)),
    )
    return matrix @ aggregator, unique_symbols


def prepare_starch_input(
    h5ad_path: Path,
    outdir: Path,
    *,
    counts_layer: str | None = "raw_counts",
    gene_symbol_column: str | None = None,
    coordinate_key: str = "spatial",
    x_obs_column: str | None = None,
    y_obs_column: str | None = None,
    coordinate_scale: str = "median_nn",
    max_cells: int = 5000,
    overflow: str = "error",
    subsample_obs_column: str | None = None,
    normal_obs_column: str | None = None,
    normal_obs_values: Iterable[str] = (),
    profile_obs_column: str | None = None,
    profile_obs_values: Iterable[str] = (),
    seed: int = 0,
    allow_non_integer: bool = False,
) -> dict:
    """Create the expression table, coordinate map, and normal-index file."""
    outdir = Path(outdir)
    input_dir = outdir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    adata = ad.read_h5ad(h5ad_path)
    adata.obs_names_make_unique()

    coordinates = _resolve_coordinates(adata, coordinate_key, x_obs_column, y_obs_column)
    finite = np.all(np.isfinite(coordinates), axis=1)
    candidate_indices = np.flatnonzero(finite)
    n_coordinate_valid = int(len(candidate_indices))
    if len(candidate_indices) == 0:
        raise ValueError("No cells have finite two-dimensional coordinates.")

    was_subsampled = len(candidate_indices) > max_cells
    if was_subsampled:
        if overflow == "error":
            estimated_gib = (len(candidate_indices) ** 2 * 8) / (1024**3)
            raise ValueError(
                f"Selected {len(candidate_indices):,} cells, above max_cells={max_cells:,}. "
                f"STARCH allocates a dense cell-by-cell network (~{estimated_gib:.1f} GiB here). "
                "Set overflow='stratified_subsample' explicitly or reduce the AnnData first."
            )
        if overflow != "stratified_subsample":
            raise ValueError("overflow must be 'error' or 'stratified_subsample'.")
        if subsample_obs_column:
            if subsample_obs_column not in adata.obs:
                raise KeyError(f"Missing subsample_obs_column={subsample_obs_column!r} in adata.obs.")
            groups = adata.obs.iloc[candidate_indices][subsample_obs_column]
        else:
            groups = np.repeat("all", len(candidate_indices))
        candidate_indices = _stratified_subsample(candidate_indices, groups, max_cells, seed)

    if counts_layer and counts_layer not in adata.layers:
        raise KeyError(
            f"counts_layer={counts_layer!r} is absent. Available layers: {list(adata.layers.keys())}"
        )
    matrix = adata.layers[counts_layer] if counts_layer else adata.X
    matrix = matrix[candidate_indices, :]
    _validate_counts(matrix, allow_non_integer=allow_non_integer)

    # Match STARCH.filter_spots before normal-cell positional indices are written.
    min_cells = int(matrix.shape[0] / 20)
    supported_genes = _matrix_nonzero_per_gene(matrix) >= min_cells
    totals = np.asarray(matrix[:, supported_genes].sum(axis=1)).ravel()
    passes_starch_filter = totals > 10
    if not np.all(passes_starch_filter):
        candidate_indices = candidate_indices[passes_starch_filter]
        matrix = matrix[passes_starch_filter, :]
    if matrix.shape[0] < 2:
        raise ValueError("Fewer than two cells remain after applying STARCH's spot filter.")

    if gene_symbol_column:
        if gene_symbol_column not in adata.var:
            raise KeyError(f"Missing gene_symbol_column={gene_symbol_column!r} in adata.var.")
        gene_symbols = adata.var[gene_symbol_column].to_numpy()
    else:
        gene_symbols = adata.var_names.to_numpy()
    matrix, gene_symbols = _aggregate_duplicate_genes(matrix, gene_symbols)

    original_coordinates = coordinates[candidate_indices]
    starch_coordinates, scale_factor = _scale_coordinates(original_coordinates, coordinate_scale)
    coordinate_names = _unique_coordinate_names(starch_coordinates)

    map_df = pd.DataFrame(
        {
            "starch_index": np.arange(matrix.shape[0], dtype=int),
            "cell_id": adata.obs_names[candidate_indices].astype(str),
            "starch_coordinate": coordinate_names,
            "x_original": original_coordinates[:, 0],
            "y_original": original_coordinates[:, 1],
            "x_starch": starch_coordinates[:, 0],
            "y_starch": starch_coordinates[:, 1],
        }
    )
    annotation_columns = {
        col
        for col in (normal_obs_column, profile_obs_column, subsample_obs_column)
        if col is not None
    }
    for column in sorted(annotation_columns):
        if column not in adata.obs:
            raise KeyError(f"Missing annotation column {column!r} in adata.obs.")
        map_df[column] = adata.obs.iloc[candidate_indices][column].astype("string").to_numpy()

    normal_values = {str(v) for v in normal_obs_values}
    if normal_obs_column and normal_values:
        normal_mask = map_df[normal_obs_column].astype(str).isin(normal_values).to_numpy()
    else:
        normal_mask = np.zeros(len(map_df), dtype=bool)
    if normal_obs_column and normal_values and not np.any(normal_mask):
        raise ValueError("No configured normal cells remain in the STARCH input.")

    expression_path = input_dir / "starch_expression.tsv.gz"
    coordinate_map_path = input_dir / "cell_coordinate_map.tsv"
    normal_indices_path = input_dir / "normal_spot_indices.csv"
    metadata_path = input_dir / "preparation.json"

    dense = matrix.T.toarray() if sparse.issparse(matrix) else np.asarray(matrix).T
    if not allow_non_integer:
        dense = np.rint(dense).astype(np.int32, copy=False)
    pd.DataFrame(dense, index=gene_symbols, columns=coordinate_names).to_csv(
        expression_path, sep="\t", compression="gzip"
    )
    map_df.to_csv(coordinate_map_path, sep="\t", index=False)
    pd.Series(np.flatnonzero(normal_mask), dtype=int).to_csv(
        normal_indices_path, index=False, header=False
    )

    profile_values = {str(v) for v in profile_obs_values}
    stratum_counts = {}
    if subsample_obs_column:
        stratum_counts = {
            str(key): int(value)
            for key, value in map_df[subsample_obs_column].value_counts().sort_index().items()
        }
    metadata = {
        "h5ad": str(Path(h5ad_path).resolve()),
        "counts_layer": counts_layer,
        "gene_symbol_column": gene_symbol_column,
        "coordinate_key": coordinate_key,
        "coordinate_scale": coordinate_scale,
        "coordinate_scale_factor": scale_factor,
        "n_cells_input": int(adata.n_obs),
        "n_cells_finite_coordinates": n_coordinate_valid,
        "n_cells_selected_before_native_spot_filter": int(len(passes_starch_filter)),
        "n_cells_starch": int(matrix.shape[0]),
        "n_genes_starch_input": int(matrix.shape[1]),
        "native_gene_support_min_cells": int(min_cells),
        "n_genes_passing_native_support_filter": int(supported_genes.sum()),
        "native_cell_total_filter": ">10 counts across supported genes",
        "subsampled": bool(was_subsampled),
        "subsample_stratum_counts": stratum_counts,
        "n_normal_cells": int(normal_mask.sum()),
        "normal_obs_column": normal_obs_column,
        "normal_obs_values": sorted(normal_values),
        "profile_obs_column": profile_obs_column,
        "profile_obs_values": sorted(profile_values),
        "subsample_obs_column": subsample_obs_column,
        "overflow": overflow,
        "max_cells": int(max_cells),
        "seed": int(seed),
        "input_adapter": "Xenium_iST_coordinates_to_STARCH_ST_coordinate_column_names",
        "official_xenium_support": False,
        "dense_expression_export": True,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    return {
        "expression_path": expression_path,
        "coordinate_map_path": coordinate_map_path,
        "normal_indices_path": normal_indices_path,
        "metadata_path": metadata_path,
        "map_df": map_df,
        "normal_indices": np.flatnonzero(normal_mask).astype(int).tolist(),
        "metadata": metadata,
    }


def load_prepared_starch_input(outdir: Path) -> dict:
    input_dir = Path(outdir) / "input"
    expression_path = input_dir / "starch_expression.tsv.gz"
    coordinate_map_path = input_dir / "cell_coordinate_map.tsv"
    normal_indices_path = input_dir / "normal_spot_indices.csv"
    metadata_path = input_dir / "preparation.json"
    required = [expression_path, coordinate_map_path, normal_indices_path, metadata_path]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Prepared STARCH inputs are missing: {missing}")
    map_df = pd.read_csv(coordinate_map_path, sep="\t", dtype={"cell_id": str})
    normal_table = pd.read_csv(normal_indices_path, header=None)
    normal_indices = normal_table.iloc[:, 0].astype(int).tolist() if len(normal_table) else []
    return {
        "expression_path": expression_path,
        "coordinate_map_path": coordinate_map_path,
        "normal_indices_path": normal_indices_path,
        "metadata_path": metadata_path,
        "map_df": map_df,
        "normal_indices": normal_indices,
        "metadata": json.loads(metadata_path.read_text()),
    }


def _load_starch_class(starch_dir: Path):
    source = Path(starch_dir) / "STARCH.py"
    if not source.exists():
        raise FileNotFoundError(
            f"Could not find {source}. Clone https://github.com/raphael-group/STARCH first."
        )
    spec = importlib.util.spec_from_file_location("STARCH", source)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not import STARCH from {source}")
    module = importlib.util.module_from_spec(spec)
    # Upstream STARCH sends module-level helpers to multiprocessing workers.
    # Register its real module name and source directory so those functions are
    # importable/pickleable under both fork and spawn start methods.
    sys.modules[spec.name] = module
    if str(source.parent) not in sys.path:
        sys.path.insert(0, str(source.parent))
    spec.loader.exec_module(module)
    return module.STARCH


def _starch_revision(starch_dir: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(starch_dir), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def _configure_starch_gene_window(starch_class, gene_window_size: int | None) -> dict:
    """Record STARCH's selected window and optionally replace its auto-selection.

    Upstream STARCH does not expose the value returned by ``get_bin_size`` as a
    constructor or CLI argument.  Wrapping that method keeps the upstream
    checkout untouched while providing a reproducible genes-per-window option.
    """
    if gene_window_size is not None and int(gene_window_size) < 2:
        raise ValueError("gene_window_size must be at least 2 genes.")

    selected: dict[str, int | str | None] = {
        "value": None,
        "source": "configured" if gene_window_size is not None else "automatic",
    }
    original_get_bin_size = starch_class.get_bin_size

    def get_bin_size(operator, data, chroms):
        if gene_window_size is None:
            value = int(original_get_bin_size(operator, data, chroms))
        else:
            value = int(gene_window_size)
            print(f"[starch] using configured gene window: {value}")
        selected["value"] = value
        return value

    starch_class.get_bin_size = get_bin_size
    return selected


def _relabel_states(operator, return_normal: bool) -> pd.DataFrame:
    raw_states = np.asarray(operator.states).astype(int)
    mean_order = np.argsort(np.asarray(operator.means).flatten())
    state_map = {int(old): int(new) for new, old in enumerate(mean_order)}
    states = np.asarray([[state_map[int(value)] for value in row] for row in raw_states])
    if return_normal:
        states[:, -1] = 1
    index = getattr(operator.states, "index", operator.rows)
    columns = getattr(operator.states, "columns", np.arange(states.shape[1]))
    return pd.DataFrame(states, index=pd.Index(index, name="gene"), columns=columns)


def _load_gene_mapping(path: Path) -> pd.DataFrame:
    mapping = pd.read_csv(path, sep="\t")
    required = {"name2", "chrom", "cdsStart", "cdsEnd"}
    missing = required.difference(mapping.columns)
    if missing:
        raise ValueError(f"Gene mapping file is missing columns: {sorted(missing)}")
    mapping = mapping[["name2", "chrom", "cdsStart", "cdsEnd"]].copy()
    # STARCH only puts plain, positive integer chromosomes into its lookup.
    # Exclude alt contigs before resolving duplicate transcripts so an alt row
    # that appears later cannot replace the canonical interval.
    chromosome_number = pd.to_numeric(
        mapping["chrom"].astype(str).str.extract(r"^chr(\d+)$", expand=False),
        errors="coerce",
    )
    mapping = mapping.loc[chromosome_number.gt(0)].copy()
    mapping["gene"] = mapping["name2"].astype(str).str.upper()
    # STARCH's own dictionary construction keeps the last transcript seen for a
    # repeated gene symbol, so mirror that choice for WES interval alignment.
    mapping = mapping.drop_duplicates("gene", keep="last")
    return mapping.rename(
        columns={"chrom": "chromosome", "cdsStart": "start", "cdsEnd": "end"}
    )[["gene", "chromosome", "start", "end"]]


def standardize_starch_outputs(
    states: pd.DataFrame,
    labels: pd.Series,
    coordinate_map: pd.DataFrame,
    gene_mapping_file: Path,
    outdir: Path,
    *,
    return_normal: bool,
    profile_obs_column: str | None,
    profile_obs_values: Iterable[str],
) -> dict:
    """Write the common cell-call and gene-profile benchmark outputs."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    states = states.copy()
    states.index = states.index.astype(str).str.upper()
    states.columns = [int(column) for column in states.columns]

    labels = pd.Series(np.asarray(labels).ravel(), index=pd.Index(labels.index.astype(str)))
    labels = pd.to_numeric(labels, errors="raise").astype(int)
    label_df = labels.rename("clone_id").rename_axis("starch_coordinate").reset_index()
    calls = coordinate_map.merge(label_df, on="starch_coordinate", how="left", validate="one_to_one")
    if calls["clone_id"].isna().any():
        missing = int(calls["clone_id"].isna().sum())
        raise ValueError(f"STARCH returned no clone label for {missing} prepared cells.")
    calls["clone_id"] = calls["clone_id"].astype(int)

    normal_clone = max(states.columns) if return_normal else None
    calls["cnv_call"] = calls["clone_id"].map(lambda value: f"clone_{value}")
    if normal_clone is not None:
        calls.loc[calls["clone_id"] == normal_clone, "cnv_call"] = "normal"
    calls[["cell_id", "cnv_call", "clone_id", "starch_coordinate"]].to_csv(
        outdir / "cell_calls.tsv", sep="\t", index=False
    )

    profile_values = {str(v) for v in profile_obs_values}
    if profile_obs_column and profile_values:
        if profile_obs_column not in calls:
            raise KeyError(f"Profile column {profile_obs_column!r} is missing from the coordinate map.")
        profile_mask = calls[profile_obs_column].astype(str).isin(profile_values)
    elif normal_clone is not None:
        profile_mask = calls["clone_id"] != normal_clone
    else:
        profile_mask = pd.Series(True, index=calls.index)
    profile_calls = calls.loc[profile_mask]
    if profile_calls.empty:
        raise ValueError("No cells match the configured gene-profile selection.")

    clone_counts = profile_calls["clone_id"].value_counts().sort_index()
    missing_clones = set(clone_counts.index).difference(states.columns)
    if missing_clones:
        raise ValueError(f"Labels refer to clone columns absent from states: {sorted(missing_clones)}")
    weights = clone_counts / clone_counts.sum()
    centered = states.loc[:, weights.index].astype(float) - 1.0
    profile_values_array = centered.to_numpy() @ weights.to_numpy(dtype=float)

    profile = pd.DataFrame({"gene": states.index, "CNV_value": profile_values_array})
    profile = profile.merge(_load_gene_mapping(gene_mapping_file), on="gene", how="left")
    profile = profile.dropna(subset=["chromosome", "start", "end"]).copy()
    profile["n_profile_cells"] = int(len(profile_calls))
    profile["n_profile_clones"] = int(len(clone_counts))
    profile = profile[[
        "gene", "chromosome", "start", "end", "CNV_value",
        "n_profile_cells", "n_profile_clones",
    ]]
    profile.to_csv(outdir / "gene_profile.tsv", sep="\t", index=False)

    states_out = states.copy()
    states_out.columns = [f"clone_{column}" for column in states_out.columns]
    states_out.to_csv(outdir / "gene_clone_states.tsv", sep="\t", index=True)
    clone_counts.rename_axis("clone_id").rename("n_profile_cells").to_csv(
        outdir / "profile_clone_weights.tsv", sep="\t", header=True
    )
    return {
        "n_labeled_cells": int(len(calls)),
        "n_profile_cells": int(len(profile_calls)),
        "n_profile_genes": int(len(profile)),
        "normal_clone": normal_clone,
    }


def run_starch(
    prepared: dict,
    starch_dir: Path,
    gene_mapping_file: Path,
    outdir: Path,
    *,
    n_clusters: int,
    beta_spot: float,
    threads: int,
    return_normal: bool,
    gene_window_size: int | None,
    seed: int,
    profile_obs_column: str | None,
    profile_obs_values: Iterable[str],
    standardize_outputs: bool = True,
) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    starch_class = _load_starch_class(starch_dir)
    selected_window = _configure_starch_gene_window(starch_class, gene_window_size)
    operator = starch_class(
        str(prepared["expression_path"]),
        n_clusters=int(n_clusters),
        num_states=3,
        normal_spots=list(prepared["normal_indices"]),
        beta_spots=float(beta_spot),
        nthreads=int(threads),
        gene_mapping_file_name=str(gene_mapping_file),
        platform="ST",
    )
    posterior_energy = operator.callCNA(
        beta_spots=float(beta_spot),
        nthreads=int(threads),
        returnnormal=bool(return_normal),
    )
    states = _relabel_states(operator, return_normal=return_normal)
    labels = operator.labels.iloc[:, 0] if isinstance(operator.labels, pd.DataFrame) else pd.Series(operator.labels)

    # Keep close equivalents of the two files emitted by the official CLI.
    states.to_csv(Path(outdir) / "states_starch.csv")
    labels.to_csv(Path(outdir) / "labels_starch.csv")
    summary = {}
    if standardize_outputs:
        summary = standardize_starch_outputs(
            states=states,
            labels=labels,
            coordinate_map=prepared["map_df"],
            gene_mapping_file=gene_mapping_file,
            outdir=outdir,
            return_normal=return_normal,
            profile_obs_column=profile_obs_column,
            profile_obs_values=profile_obs_values,
        )
    summary["posterior_energy"] = float(posterior_energy)
    summary["starch_revision"] = _starch_revision(starch_dir)
    summary["gene_window_size"] = selected_window["value"]
    summary["gene_window_size_source"] = selected_window["source"]
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h5ad", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--sample", required=True)
    parser.add_argument("--starch-dir")
    parser.add_argument("--gene-mapping-file")
    parser.add_argument("--counts-layer", default="raw_counts")
    parser.add_argument("--gene-symbol-column")
    parser.add_argument("--coordinate-key", default="spatial")
    parser.add_argument("--x-obs-column")
    parser.add_argument("--y-obs-column")
    parser.add_argument("--coordinate-scale", default="median_nn")
    parser.add_argument("--max-cells", type=int, default=5000)
    parser.add_argument("--overflow", choices=["error", "stratified_subsample"], default="error")
    parser.add_argument("--subsample-obs-column")
    parser.add_argument("--normal-obs-column")
    parser.add_argument("--normal-obs-values", default="")
    parser.add_argument("--profile-obs-column")
    parser.add_argument("--profile-obs-values", default="")
    parser.add_argument("--n-clusters", type=int, default=3)
    parser.add_argument("--beta-spot", type=float, default=2.0)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--return-normal", type=int, choices=[0, 1], default=1)
    parser.add_argument(
        "--gene-window-size",
        type=int,
        help=(
            "Genes per STARCH smoothing window. If omitted, retain STARCH's "
            "automatic 20-99 gene selection."
        ),
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--allow-non-integer", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--native-only", action="store_true")
    parser.add_argument("--reuse-native-output", action="store_true")
    parser.add_argument("--reuse-prepared-input", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    outdir = Path(args.outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    normal_values = _csv_values(args.normal_obs_values)
    profile_values = _csv_values(args.profile_obs_values)
    prepared = (
        load_prepared_starch_input(outdir)
        if args.reuse_prepared_input
        else prepare_starch_input(
            Path(args.h5ad).expanduser().resolve(),
            outdir,
            counts_layer=args.counts_layer or None,
            gene_symbol_column=args.gene_symbol_column,
            coordinate_key=args.coordinate_key,
            x_obs_column=args.x_obs_column,
            y_obs_column=args.y_obs_column,
            coordinate_scale=args.coordinate_scale,
            max_cells=args.max_cells,
            overflow=args.overflow,
            subsample_obs_column=args.subsample_obs_column,
            normal_obs_column=args.normal_obs_column,
            normal_obs_values=normal_values,
            profile_obs_column=args.profile_obs_column,
            profile_obs_values=profile_values,
            seed=args.seed,
            allow_non_integer=args.allow_non_integer,
        )
    )
    if args.prepare_only:
        print(f"[starch] prepared input: {prepared['expression_path']}")
        return 0
    if not args.starch_dir:
        raise ValueError("--starch-dir is required unless --prepare-only is used.")
    starch_dir = Path(args.starch_dir).expanduser().resolve()
    gene_mapping = (
        Path(args.gene_mapping_file).expanduser().resolve()
        if args.gene_mapping_file
        else starch_dir / "hgTables_hg19.txt"
    )
    if not gene_mapping.exists():
        raise FileNotFoundError(f"STARCH gene mapping file not found: {gene_mapping}")
    if args.reuse_native_output:
        states_path = outdir / "states_starch.csv"
        labels_path = outdir / "labels_starch.csv"
        if not states_path.exists() or not labels_path.exists():
            raise FileNotFoundError(
                "Cannot standardize STARCH: states_starch.csv or labels_starch.csv is missing."
            )
        states = pd.read_csv(states_path, index_col=0)
        labels_frame = pd.read_csv(labels_path, index_col=0)
        if labels_frame.shape[1] != 1:
            raise ValueError("STARCH native labels file must contain exactly one label column.")
        labels = labels_frame.iloc[:, 0]
        summary = standardize_starch_outputs(
            states=states,
            labels=labels,
            coordinate_map=prepared["map_df"],
            gene_mapping_file=gene_mapping,
            outdir=outdir,
            return_normal=bool(args.return_normal),
            profile_obs_column=args.profile_obs_column,
            profile_obs_values=profile_values,
        )
        native_metadata_path = outdir / "native_metadata.json"
        if native_metadata_path.exists():
            summary.update(json.loads(native_metadata_path.read_text()))
    else:
        summary = run_starch(
            prepared=prepared,
            starch_dir=starch_dir,
            gene_mapping_file=gene_mapping,
            outdir=outdir,
            n_clusters=args.n_clusters,
            beta_spot=args.beta_spot,
            threads=args.threads,
            return_normal=bool(args.return_normal),
            gene_window_size=args.gene_window_size,
            seed=args.seed,
            profile_obs_column=args.profile_obs_column,
            profile_obs_values=profile_values,
            standardize_outputs=not args.native_only,
        )
        if args.native_only:
            (outdir / "native_metadata.json").write_text(
                json.dumps(summary, indent=2) + "\n"
            )
            print(f"[starch] native inference done: {outdir / 'states_starch.csv'}")
            return 0
    run_metadata = {**prepared["metadata"], **summary, "sample_id": args.sample}
    (outdir / "run_metadata.json").write_text(json.dumps(run_metadata, indent=2) + "\n")
    print(f"[starch] done: {outdir / 'gene_profile.tsv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
