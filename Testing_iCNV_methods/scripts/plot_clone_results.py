#!/usr/bin/env python3
"""Plot comparable clone-average CNV heatmaps and spatial clone maps."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _anndata_compat  # noqa: F401,E402  registers a null-uns reader for anndata<0.12

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "insitucnv-matplotlib"))
import anndata as ad
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd
from scipy import sparse
import yaml


def _resolve_path(value: str, config_dir: Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (config_dir / path).resolve()


def _chromosome_key(value: object) -> tuple[int, str]:
    text = str(value)
    core = re.sub(r"^chr", "", text, flags=re.IGNORECASE)
    if core.isdigit():
        return int(core), ""
    return {"X": 23, "Y": 24, "M": 25, "MT": 25}.get(core.upper(), 10_000), core


def _clone_key(value: object) -> tuple[int, int | str]:
    text = str(value)
    if text.lower() == "normal":
        return 0, -1
    match = re.search(r"-?\d+", text)
    return (1, int(match.group())) if match else (2, text)


def _display_clone(value: object) -> str:
    text = str(value)
    if text.lower() == "normal":
        return "normal"
    if text.lower().startswith("clone"):
        return text.replace("_", " ")
    return f"clone {text}"


def _matrix_mean(matrix, mask: np.ndarray) -> np.ndarray:
    subset = matrix[mask, :]
    if sparse.issparse(subset):
        return np.asarray(subset.mean(axis=0)).ravel()
    return np.nanmean(np.asarray(subset), axis=0)


def _infercnv_bin_chromosomes(
    var: pd.DataFrame,
    n_bins: int,
    window_size: int,
    step: int,
) -> np.ndarray:
    required = {"chromosome", "start"}
    missing = required.difference(var.columns)
    if missing:
        raise ValueError(f"inSituCNV var table is missing {sorted(missing)}")
    valid = var.dropna(subset=["chromosome", "start"]).copy()
    valid = valid.loc[
        valid["chromosome"].astype(str).str.startswith("chr")
        & ~valid["chromosome"].astype(str).isin(["chrX", "chrY", "chrM"])
    ]
    chromosomes = sorted(valid["chromosome"].astype(str).unique(), key=_chromosome_key)
    bin_chromosomes: list[str] = []
    for chromosome in chromosomes:
        n_genes = int((valid["chromosome"].astype(str) == chromosome).sum())
        if n_genes <= window_size:
            count = 1
        else:
            count = ((n_genes - window_size) // step) + 1
        bin_chromosomes.extend([chromosome] * count)
    if len(bin_chromosomes) != n_bins:
        raise ValueError(
            "Could not reconstruct the inSituCNV chromosome bins: "
            f"expected {n_bins}, reconstructed {len(bin_chromosomes)} with "
            f"window_size={window_size}, step={step}. Check the plotting config."
        )
    return np.asarray(bin_chromosomes, dtype=str)


def _load_insitucnv(
    h5ad_path: Path,
    clone_column: str,
    cnv_key: str,
    window_size: int,
    step: int,
) -> dict:
    adata = ad.read_h5ad(h5ad_path, backed="r")
    try:
        if clone_column not in adata.obs:
            raise KeyError(f"{clone_column!r} is absent from {h5ad_path}")
        if cnv_key not in adata.obsm:
            raise KeyError(f"adata.obsm[{cnv_key!r}] is absent from {h5ad_path}")
        if "spatial" not in adata.obsm:
            raise KeyError(f"adata.obsm['spatial'] is absent from {h5ad_path}")

        labels = adata.obs[clone_column].astype("string").copy()
        matrix = adata.obsm[cnv_key][:]
        spatial_coordinates = np.asarray(adata.obsm["spatial"][:])[:, :2].astype(float)
        var = adata.var.copy()
    finally:
        adata.file.close()

    groups = sorted(labels.dropna().astype(str).unique(), key=_clone_key)
    profiles = []
    row_labels = []
    labels_array = labels.astype(str).to_numpy()
    for group in groups:
        mask = labels_array == group
        if np.any(mask):
            profiles.append(_matrix_mean(matrix, mask))
            row_labels.append(_display_clone(group))
    profile_matrix = np.vstack(profiles)
    chromosomes = _infercnv_bin_chromosomes(
        var,
        n_bins=profile_matrix.shape[1],
        window_size=window_size,
        step=step,
    )
    return {
        "profiles": profile_matrix,
        "row_labels": row_labels,
        "chromosomes": chromosomes,
        "spatial": spatial_coordinates,
        "spatial_labels": labels,
    }


def _load_starch(starch_dir: Path) -> dict:
    states_path = starch_dir / "gene_clone_states.tsv"
    profile_path = starch_dir / "gene_profile.tsv"
    calls_path = starch_dir / "cell_calls.tsv"
    mapping_path = starch_dir / "input" / "cell_coordinate_map.tsv"
    required = [states_path, profile_path, calls_path, mapping_path]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing STARCH plotting inputs: {missing}")

    states = pd.read_csv(states_path, sep="\t", index_col=0)
    states.index = states.index.astype(str).str.upper()
    coordinates = pd.read_csv(profile_path, sep="\t", usecols=["gene", "chromosome", "start"])
    coordinates["gene"] = coordinates["gene"].astype(str).str.upper()
    coordinates = coordinates.drop_duplicates("gene")
    joined = states.reset_index().rename(columns={states.index.name or "index": "gene"})
    if "gene" not in joined:
        joined = joined.rename(columns={joined.columns[0]: "gene"})
    joined["gene"] = joined["gene"].astype(str).str.upper()
    joined = joined.merge(coordinates, on="gene", how="inner", validate="one_to_one")
    joined["_chromosome_order"] = joined["chromosome"].map(_chromosome_key)
    joined = joined.sort_values(["_chromosome_order", "start", "gene"]).reset_index(drop=True)

    metadata_path = starch_dir / "run_metadata.json"
    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    normal_clone = metadata.get("normal_clone")
    normal_column = f"clone_{int(normal_clone)}" if normal_clone is not None else None
    clone_columns = [column for column in states.columns if column in joined.columns]
    clone_columns = sorted(
        clone_columns,
        key=lambda column: (0 if column == normal_column else 1, _clone_key(column)),
    )
    # STARCH encodes loss/neutral/gain as 0/1/2; center neutral at zero.
    profile_matrix = joined[clone_columns].to_numpy(dtype=float).T - 1.0
    row_labels = ["normal" if column == normal_column else _display_clone(column) for column in clone_columns]

    calls = pd.read_csv(calls_path, sep="\t")
    mapping = pd.read_csv(mapping_path, sep="\t")
    calls["cell_id"] = calls["cell_id"].astype(str)
    mapping["cell_id"] = mapping["cell_id"].astype(str)
    spatial_calls = mapping.merge(
        calls[["cell_id", "cnv_call", "clone_id"]],
        on="cell_id",
        how="inner",
        validate="one_to_one",
    )
    return {
        "profiles": profile_matrix,
        "row_labels": row_labels,
        "chromosomes": joined["chromosome"].astype(str).to_numpy(),
        "genes": joined["gene"].astype(str).to_numpy(),
        "starts": joined["start"].to_numpy(),
        "spatial_calls": spatial_calls,
        "metadata": metadata,
    }


def _chromosome_ticks(chromosomes: np.ndarray) -> tuple[list[float], list[str], list[int]]:
    changes = np.flatnonzero(chromosomes[1:] != chromosomes[:-1]) + 1
    boundaries = np.concatenate(([0], changes, [len(chromosomes)]))
    ticks = [(left + right - 1) / 2 for left, right in zip(boundaries[:-1], boundaries[1:])]
    labels = [str(chromosomes[left]).replace("chr", "") for left in boundaries[:-1]]
    return ticks, labels, changes.tolist()


def _heatmap_panel(ax, matrix, row_labels, chromosomes, title):
    finite = np.abs(matrix[np.isfinite(matrix)])
    limit = max(float(np.quantile(finite, 0.995)) if finite.size else 1.0, 0.05)
    image = ax.imshow(
        matrix,
        aspect="auto",
        interpolation="nearest",
        cmap="RdBu_r",
        norm=TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit),
        rasterized=True,
    )
    ticks, labels, boundaries = _chromosome_ticks(np.asarray(chromosomes))
    ax.set_xticks(ticks, labels, fontsize=8)
    ax.set_yticks(np.arange(len(row_labels)), row_labels)
    for boundary in boundaries:
        ax.axvline(boundary - 0.5, color="white", linewidth=0.5, alpha=0.8)
    ax.set_xlabel("chromosome")
    ax.set_title(title, loc="left")
    colorbar = ax.figure.colorbar(image, ax=ax, fraction=0.018, pad=0.012)
    colorbar.set_label("centered CNV")


def _save_figure(fig, output_stem: Path, formats: list[str], dpi: int) -> list[str]:
    outputs = []
    for extension in formats:
        path = output_stem.with_suffix(f".{extension}")
        kwargs = {"dpi": dpi} if extension.lower() == "png" else {}
        fig.savefig(path, bbox_inches="tight", **kwargs)
        outputs.append(str(path))
    plt.close(fig)
    return outputs


def _write_profile_tables(insitu: dict, starch: dict, output_dir: Path) -> list[str]:
    insitu_table = pd.DataFrame(
        insitu["profiles"].T,
        columns=insitu["row_labels"],
    )
    insitu_table.insert(0, "chromosome", insitu["chromosomes"])
    insitu_table.insert(0, "bin_index", np.arange(len(insitu_table)))
    insitu_path = output_dir / "insitucnv_clone_profiles.tsv"
    insitu_table.to_csv(insitu_path, sep="\t", index=False)

    starch_table = pd.DataFrame(
        starch["profiles"].T,
        columns=starch["row_labels"],
    )
    starch_table.insert(0, "start", starch["starts"])
    starch_table.insert(0, "chromosome", starch["chromosomes"])
    starch_table.insert(0, "gene", starch["genes"])
    starch_path = output_dir / "starch_clone_profiles.tsv"
    starch_table.to_csv(starch_path, sep="\t", index=False)
    return [str(insitu_path), str(starch_path)]


def _clone_colors(groups: list[str]) -> dict[str, object]:
    tumor_groups = [group for group in groups if group.lower() != "normal"]
    palette = plt.get_cmap("tab10")
    colors = {group: palette(i % 10) for i, group in enumerate(tumor_groups)}
    if "normal" in {group.lower() for group in groups}:
        normal_group = next(group for group in groups if group.lower() == "normal")
        colors[normal_group] = "#bdbdbd"
    return colors


def _scatter_groups(ax, coordinates, labels, *, point_size: float, title: str):
    labels = pd.Series(labels).astype("string")
    groups = sorted(labels.dropna().astype(str).unique(), key=_clone_key)
    colors = _clone_colors(groups)
    labels_array = labels.astype(str).to_numpy()
    for group in groups:
        mask = labels_array == group
        ax.scatter(
            coordinates[mask, 0],
            coordinates[mask, 1],
            s=point_size,
            c=[colors[group]],
            linewidths=0,
            alpha=0.9,
            rasterized=True,
            label=f"{_display_clone(group)} (n={int(mask.sum()):,})",
        )
    ax.set_title(title)


def _plot_spatial_maps(
    insitu: dict,
    starch: dict,
    point_size: float,
    output_stem: Path,
    formats: list[str],
    dpi: int,
) -> list[str]:
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 13), sharex=True, sharey=True)
    background = insitu["spatial"]
    _scatter_groups(
        axes[0],
        background,
        insitu["spatial_labels"],
        point_size=point_size,
        title="inSituCNV",
    )

    axes[1].scatter(
        background[:, 0],
        background[:, 1],
        s=point_size,
        c="#eeeeee",
        linewidths=0,
        rasterized=True,
        label="not sampled by STARCH",
    )
    calls = starch["spatial_calls"]
    starch_coordinates = calls[["x_original", "y_original"]].to_numpy(dtype=float)
    _scatter_groups(
        axes[1],
        starch_coordinates,
        calls["cnv_call"],
        point_size=max(point_size * 1.6, 1.0),
        title=f"STARCH ({len(calls):,} sampled cells)",
    )

    finite = np.all(np.isfinite(background), axis=1)
    mins = np.nanmin(background[finite], axis=0)
    maxs = np.nanmax(background[finite], axis=0)
    padding = np.maximum((maxs - mins) * 0.02, 1.0)
    for ax in axes:
        ax.set_xlim(mins[0] - padding[0], maxs[0] + padding[0])
        ax.set_ylim(maxs[1] + padding[1], mins[1] - padding[1])
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.015),
            frameon=False,
            markerscale=4,
            fontsize=8,
        )
    fig.suptitle("Spatial clone assignments", y=0.995, fontsize=14)
    fig.subplots_adjust(wspace=0.04, bottom=0.08, top=0.945)
    return _save_figure(fig, output_stem, formats, dpi)


def generate_plots(config_path: Path) -> dict:
    config_path = Path(config_path).expanduser().resolve()
    cfg = yaml.safe_load(config_path.read_text())
    config_file_dir = config_path.parent
    runtime = cfg.get("_runtime", {})
    config_dir = (
        _resolve_path(runtime["config_dir"], config_file_dir)
        if runtime.get("config_dir") else config_file_dir
    )
    plot_cfg = cfg.get("plots", {})
    if not bool(plot_cfg.get("enabled", False)):
        raise ValueError("Plot generation is disabled in the benchmark config.")

    shared_window = cfg.get("shared_gene_window_size")
    insitu_cfg = cfg.get("methods", {}).get("insitucnv", {})
    source_window = plot_cfg.get(
        "insitucnv_source_gene_window_size",
        insitu_cfg.get("source_gene_window_size", shared_window),
    )
    if source_window is None:
        raise ValueError("Set shared_gene_window_size or plots.insitucnv_source_gene_window_size.")
    if shared_window is not None and int(source_window) != int(shared_window):
        raise ValueError(
            "The saved inSituCNV object and STARCH must use the same gene window: "
            f"{source_window} != {shared_window}."
        )

    results_dir = _resolve_path(cfg.get("results_dir", "./results"), config_dir)
    sample_id = str(cfg["sample_id"])
    run_root = (
        _resolve_path(runtime["run_root"], config_file_dir)
        if runtime.get("run_root") else None
    )
    output_dir = (
        run_root / "summary" / "figures"
        if run_root else results_dir / sample_id / "summary" / "figures"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    starch_result_name = str(plot_cfg.get("starch_result_name", "starch"))
    starch_dir = (
        run_root / "methods" / starch_result_name
        if run_root else results_dir / sample_id / starch_result_name
    )
    if plot_cfg.get("insitucnv_h5ad"):
        insitu_h5ad = _resolve_path(plot_cfg["insitucnv_h5ad"], config_dir)
    elif run_root:
        insitu_result_name = str(plot_cfg.get("insitucnv_result_name", "insitucnv"))
        insitu_h5ad = run_root / "methods" / insitu_result_name / "insitucnv_result.h5ad"
    else:
        raise ValueError("Set plots.insitucnv_h5ad outside a run-scoped benchmark.")
    # The clone-comparison figure needs both InSituCNV and STARCH from THIS run.
    # In a phase where those methods do not run (e.g. --phase spatial) skip
    # cleanly rather than failing the run.
    if not insitu_h5ad.exists() or not (starch_dir / "gene_profile.tsv").exists():
        missing = [
            str(p) for p in (insitu_h5ad, starch_dir / "gene_profile.tsv") if not p.exists()
        ]
        return {"skipped": True, "reason": f"clone-plot inputs absent in this run: {missing}"}

    formats = [str(value).lower().lstrip(".") for value in plot_cfg.get("formats", ["png", "pdf"])]
    unsupported = set(formats).difference({"png", "pdf", "svg"})
    if unsupported:
        raise ValueError(f"Unsupported plot formats: {sorted(unsupported)}")
    dpi = int(plot_cfg.get("dpi", 300))

    insitu = _load_insitucnv(
        insitu_h5ad,
        clone_column=str(plot_cfg.get("insitucnv_clone_column", "cnv_clusters")),
        cnv_key=str(plot_cfg.get("insitucnv_cnv_key", "X_cnv")),
        window_size=int(source_window),
        step=int(plot_cfg.get("insitucnv_window_step", 10)),
    )
    starch = _load_starch(starch_dir)
    starch_window = starch["metadata"].get("gene_window_size")
    if shared_window is not None and starch_window is not None:
        if int(starch_window) != int(shared_window):
            raise ValueError(
                "Existing STARCH results use a different window. Rerun STARCH before plotting: "
                f"results={starch_window}, expected={shared_window}."
            )

    table_paths = _write_profile_tables(insitu, starch, output_dir)
    fig, axes = plt.subplots(2, 1, figsize=(17, 6.8), constrained_layout=True)
    _heatmap_panel(
        axes[0],
        insitu["profiles"],
        insitu["row_labels"],
        insitu["chromosomes"],
        f"inSituCNV clone averages ({int(source_window)}-gene window)",
    )
    starch_window_label = starch_window if starch_window is not None else "unknown"
    _heatmap_panel(
        axes[1],
        starch["profiles"],
        starch["row_labels"],
        starch["chromosomes"],
        f"STARCH clone states ({starch_window_label}-gene window)",
    )
    heatmap_paths = _save_figure(fig, output_dir / "clone_cnv_heatmaps", formats, dpi)
    spatial_paths = _plot_spatial_maps(
        insitu,
        starch,
        point_size=float(plot_cfg.get("point_size", 0.8)),
        output_stem=output_dir / "spatial_clone_maps",
        formats=formats,
        dpi=dpi,
    )

    metadata = {
        "sample_id": sample_id,
        "shared_gene_window_size": int(shared_window) if shared_window is not None else None,
        "insitucnv_source_gene_window_size": int(source_window),
        "insitucnv_window_step": int(plot_cfg.get("insitucnv_window_step", 10)),
        "insitucnv_h5ad": str(insitu_h5ad),
        "starch_gene_window_size": starch_window,
        "starch_result_name": starch_result_name,
        "heatmaps": heatmap_paths,
        "spatial_maps": spatial_paths,
        "profile_tables": table_paths,
    }
    metadata_path = output_dir / "plot_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    outputs = generate_plots(Path(args.config))
    if outputs.get("skipped"):
        print(f"[plots] skipped: {outputs['reason']}")
        return 0
    print(f"[plots] heatmap: {outputs['heatmaps'][0]}")
    print(f"[plots] spatial maps: {outputs['spatial_maps'][0]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
