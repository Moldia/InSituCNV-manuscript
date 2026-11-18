"""Assemble the per-cell coverage snapshot the quantitative report needs.

For each CNV method, recover which epithelial cells survived that method's own QC
and received a CNV signal ("profiled"), join to the tissue coordinates in the
source h5ad, and write one wide table:

    analysis/data/cell_coverage.tsv.gz         one row per source cell_id
    analysis/data/cell_coverage_provenance.json   {method_id: {run_id, rule, n_profiled}}

This is a manual snapshot step, analogous to re-copying the gene_profile / summary
TSVs into analysis/data/ when refreshing the report against a new run. It reads
the git-ignored results/ tree; its two small outputs are committed.

Usage:
    python scripts/export_cell_coverage.py --config config_1105BL.yaml

The per-method run ids default to the runs the committed gene_profile snapshots
came from; override with --run / --insitucnv-run / --infercnvpy-run /
--spatialinfercnv-run / --spatial-r-run.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
import _anndata_compat  # noqa: F401,E402  registers a null-uns reader for anndata<0.12
import anndata as ad  # noqa: E402
import yaml  # noqa: E402

# Runs backing the committed analysis/data/ gene_profile snapshots (see
# analysis/data/method_status.tsv). The 7-method phase-1 run has no infercnvpy;
# SpatialInferCNV and the defaults-infercnvpy re-run live in their own runs.
# InSituCNV comes from the fixed-smoothing rerun (decision D9); highSpaClone and
# SlideCNA from their own phase-1 run (decision D11).
DEFAULT_PHASE1_RUN = "20260828T122808Z-24b896d7"
DEFAULT_INSITUCNV_RUN = "20261020T153446Z-76f8e9d1"
DEFAULT_SPATIAL_R_RUN = "20261022T100215Z-2203f9da"
DEFAULT_INFERCNVPY_RUN = "20260902T121104Z-76f8e9d1"
DEFAULT_SPATIALINFERCNV_RUN = "20260831T082558Z-e4cbf560"

COPYKAT_ANNOTATION_COLUMNS = {
    "abspos", "chromosome_name", "start_position", "end_position",
    "ensembl_gene_id", "hgnc_symbol", "band", "chrom", "chrompos",
}


def _resolve(path_str: str, base: Path) -> Path:
    p = Path(path_str).expanduser()
    return p if p.is_absolute() else (base / p).resolve()


def _cell_calls(run_root: Path, method_id: str) -> pd.DataFrame:
    return pd.read_csv(run_root / "methods" / method_id / "cell_calls.tsv", sep="\t", dtype={"cell_id": str})


def _profiled_from_cnv_call(run_root: Path, method_id: str) -> set[str]:
    """insitucnv / infercnvpy: every non-'normal' cnv_call is a profiled cell."""
    calls = _cell_calls(run_root, method_id)
    return set(calls.loc[calls["cnv_call"].astype(str) != "normal", "cell_id"])


def _profiled_scevan(run_root: Path) -> set[str]:
    """SCEVAN: cells that passed its confident-normal / malignant classification
    (native_call != 'filtered'); intersected with epithelial by the caller."""
    calls = _cell_calls(run_root, "scevan")
    return set(calls.loc[calls["native_call"].astype(str) != "filtered", "cell_id"])


def _profiled_copykat(matrix_path: Path) -> set[str]:
    """CopyKAT (py or R): the gene-by-cell CNA matrix's non-annotation columns."""
    header = pd.read_csv(matrix_path, sep="\t", nrows=0).columns.tolist()
    return {c for c in header if c not in COPYKAT_ANNOTATION_COLUMNS}


def _profiled_stmut(run_root: Path, method_id: str) -> set[str]:
    """STmut-hires: expand the merged barcodes of every tumour-status analysis
    unit back to source cell ids (istcell_NNNNNNNN -> integer). Approximate: this
    is the set of cells that fed a tumour unit, matching the summary's
    unit-reconstructed n_profile_cells rather than a distinct CNV-matrix column
    set (STmut works on merged units, not cells)."""
    units = pd.read_csv(run_root / "methods" / method_id / "analysis_units.tsv", sep="\t")
    tumour = units.loc[units["status"].astype(str) == "tumor", "merged_barcodes"].dropna()
    ids: set[str] = set()
    for merged in tumour:
        for barcode in str(merged).split(","):
            barcode = barcode.strip()
            if barcode.startswith("istcell_"):
                ids.add(str(int(barcode.removeprefix("istcell_"))))
    return ids


def _profiled_spatialinfercnv(run_root: Path) -> set[str]:
    """SpatialInferCNV: cells passing the >=500-count QC (retained_cells.tsv)."""
    retained = pd.read_csv(
        run_root / "methods" / "spatialinfercnv" / "input" / "retained_cells.tsv",
        sep="\t", dtype={"cell_id": str},
    )
    return set(retained["cell_id"])


def _profiled_highspaclone(run_root: Path) -> set[str]:
    """highSpaClone: cells kept by its min_gene_counts QC (cnv_call != 'filtered')."""
    calls = _cell_calls(run_root, "highspaclone")
    return set(calls.loc[calls["cnv_call"].astype(str) != "filtered", "cell_id"])


def _profiled_slidecna(run_root: Path) -> set[str]:
    """SlideCNA: cells assigned to a Malignant bin (md_bin.txt, bc = cell id)."""
    md = pd.read_csv(run_root / "methods" / "slidecna" / "native" / "md_bin.txt",
                     sep=" ", dtype={"bc": str})
    return set(md.loc[md["cluster_type"].astype(str) == "Malignant", "bc"])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--run", default=DEFAULT_PHASE1_RUN,
                    help="run id (or 'latest') for the 7-method phase-1 methods")
    ap.add_argument("--insitucnv-run", default=DEFAULT_INSITUCNV_RUN)
    ap.add_argument("--infercnvpy-run", default=DEFAULT_INFERCNVPY_RUN)
    ap.add_argument("--spatial-r-run", default=DEFAULT_SPATIAL_R_RUN,
                    help="run id holding highSpaClone and SlideCNA")
    ap.add_argument("--spatialinfercnv-run", default=DEFAULT_SPATIALINFERCNV_RUN)
    ap.add_argument("--out", default=None, help="output dir (default: analysis/data)")
    args = ap.parse_args()

    config_path = Path(args.config).expanduser().resolve()
    config_dir = config_path.parent
    cfg = yaml.safe_load(config_path.read_text())
    sample_id = str(cfg["sample_id"])
    results_dir = _resolve(cfg.get("results_dir", "./results"), config_dir)
    runs_dir = results_dir / sample_id / "runs"
    out_dir = Path(args.out).expanduser().resolve() if args.out else (config_dir / "analysis" / "data")
    out_dir.mkdir(parents=True, exist_ok=True)

    phase1_run = args.run
    if phase1_run == "latest":
        phase1_run = (results_dir / sample_id / "latest_run.txt").read_text().strip()
    phase1_root = runs_dir / phase1_run
    insitucnv_root = runs_dir / args.insitucnv_run
    infercnvpy_root = runs_dir / args.infercnvpy_run
    spatial_r_root = runs_dir / args.spatial_r_run
    spatialinfercnv_root = runs_dir / args.spatialinfercnv_run

    # --- tissue coordinates + epithelial label from the immutable source h5ad ---
    src = _resolve(cfg["input_path"], config_dir)
    adata = ad.read_h5ad(src)
    tumor_values = set(cfg["benchmark_annotation"]["tumor_values"])
    source_col = cfg["benchmark_annotation"]["source_column"]
    coords = np.asarray(adata.obsm["spatial"])[:, :2].astype(float)
    base = pd.DataFrame(
        {
            "cell_id": adata.obs_names.astype(str),
            "x": coords[:, 0],
            "y": coords[:, 1],
            source_col: adata.obs[source_col].astype(str).to_numpy(),
        }
    )
    base["benchmark_status"] = np.where(
        base[source_col].isin(tumor_values), "tumor", "normal"
    )
    epithelial = set(base.loc[base["benchmark_status"] == "tumor", "cell_id"])
    print(f"source {src.name}: {len(base):,} cells, {len(epithelial):,} epithelial")

    # --- per-method profiled-cell recovery ---
    specs = [
        ("insitucnv", insitucnv_root, "cnv_call != 'normal'",
         lambda: _profiled_from_cnv_call(insitucnv_root, "insitucnv")),
        ("infercnvpy", infercnvpy_root, "cnv_call != 'normal'",
         lambda: _profiled_from_cnv_call(infercnvpy_root, "infercnvpy")),
        ("copykat_py", phase1_root, "gene-by-cell CNA matrix columns",
         lambda: _profiled_copykat(phase1_root / "methods" / "copykat_py" / "native"
                                   / f"{sample_id}_copykat_CNA_raw_results_gene_by_cell.txt")),
        ("copykat_r", phase1_root, "gene-by-cell CNA matrix columns",
         lambda: _profiled_copykat(phase1_root / "methods" / "copykat_r"
                                   / f"{sample_id}_copykat_raw_results_gene_by_cell.txt")),
        ("scevan", phase1_root, "native_call != 'filtered'",
         lambda: _profiled_scevan(phase1_root)),
        ("highspaclone", spatial_r_root, "kept by its QC (cnv_call != 'filtered')",
         lambda: _profiled_highspaclone(spatial_r_root)),
        ("slidecna", spatial_r_root, "cells in a Malignant bin (md_bin.txt)",
         lambda: _profiled_slidecna(spatial_r_root)),
        ("stmut_native", phase1_root, "cells in a tumour-status analysis unit",
         lambda: _profiled_stmut(phase1_root, "stmut_native")),
        ("stmut_panel200", phase1_root, "cells in a tumour-status analysis unit",
         lambda: _profiled_stmut(phase1_root, "stmut_panel200")),
        ("spatialinfercnv", spatialinfercnv_root, "passed >=500-count QC (retained_cells.tsv)",
         lambda: _profiled_spatialinfercnv(spatialinfercnv_root)),
    ]

    provenance: dict[str, dict] = {}
    for method_id, run_root, rule, recover in specs:
        try:
            profiled = {c for c in recover() if c in epithelial}
        except FileNotFoundError as exc:
            print(f"  {method_id:16s} SKIP ({exc})")
            continue
        base[f"{method_id}__profiled"] = base["cell_id"].isin(profiled).astype(int)
        provenance[method_id] = {
            "run_id": run_root.name,
            "rule": rule,
            "n_profiled": int(len(profiled)),
        }
        print(f"  {method_id:16s} {len(profiled):6,d} epithelial cells profiled  [{run_root.name}]")

    # --- cross-check against the committed retention snapshot ---
    # For every method except STmut this should match n_profile_cells exactly.
    # STmut works on spatially merged units: its n_profile_cells counts *all*
    # cells in a tumour-status unit (stromal neighbours included), whereas the
    # coverage snapshot counts only the epithelial ones - the honest "epithelial
    # cells STmut produced a CNV signal for" - so a large gap there is expected.
    adapt_path = out_dir / "method_adaptations_and_retention.tsv"
    if adapt_path.exists():
        adapt = pd.read_csv(adapt_path, sep="\t").set_index("method_id")
        for method_id, prov in provenance.items():
            if method_id not in adapt.index:
                continue
            expected = adapt.loc[method_id, "n_profile_cells"]
            if pd.isna(expected):
                continue
            expected = float(expected)
            got = prov["n_profiled"]
            off = abs(got - expected) / max(expected, 1)
            if method_id.startswith("stmut"):
                flag = "~  "  # definitional difference, see note above
            else:
                flag = "OK " if off <= 0.02 else "!! "
            print(f"  {flag}{method_id:16s} epithelial-profiled {got} vs snapshot n_profile_cells {expected:.0f}")

    coverage_path = out_dir / "cell_coverage.tsv.gz"
    with gzip.open(coverage_path, "wt", newline="") as fh:
        base.to_csv(fh, sep="\t", index=False)
    (out_dir / "cell_coverage_provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n"
    )
    print(f"\nwrote {coverage_path}  ({len(base):,} rows x {base.shape[1]} cols)")
    print(f"wrote {out_dir / 'cell_coverage_provenance.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
