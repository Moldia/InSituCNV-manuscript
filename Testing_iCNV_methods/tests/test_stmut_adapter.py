import sys
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
from scipy import sparse


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from run_stmut import prepare_stmut_inputs, standardize_stmut_outputs  # noqa: E402


def _synthetic_adata(path: Path, *, mixed_cluster: bool = False) -> None:
    counts = sparse.csr_matrix(
        np.asarray(
            [
                [2, 0, 1],
                [1, 2, 0],
                [0, 3, 1],
                [2, 1, 2],
            ],
            dtype=np.int32,
        )
    )
    statuses = ["normal", "normal", "tumor", "tumor"]
    clusters = ["immune", "immune", "epithelial", "epithelial"]
    if mixed_cluster:
        clusters[2] = "immune"
    obs = pd.DataFrame(
        {"cell_type": clusters, "status": statuses},
        index=[f"cell_{index}" for index in range(4)],
    )
    var = pd.DataFrame(
        {"gene_ids": ["ENSG000001.1", "ENSG000002.2", "ENSG000003.3"]},
        index=["G1", "G2", "G3"],
    )
    adata = ad.AnnData(X=counts.copy(), obs=obs, var=var)
    adata.layers["raw_counts"] = counts
    adata.obsm["spatial"] = np.asarray([[0, 0], [1, 0], [5, 2], [6, 2]], dtype=float)
    adata.write_h5ad(path)


def test_prepare_stmut_inputs_writes_native_visiumhd_contract(tmp_path):
    h5ad = tmp_path / "input.h5ad"
    _synthetic_adata(h5ad)
    prepared = prepare_stmut_inputs(
        h5ad,
        tmp_path / "input",
        counts_layer="raw_counts",
        cluster_obs_column="cell_type",
        status_obs_column="status",
    )

    with h5py.File(prepared["h5"], "r") as handle:
        assert handle["matrix/shape"][:].tolist() == [3, 4]
        assert handle["matrix/data"][:].dtype == np.int32
        assert [value.decode() for value in handle["matrix/features/id"][:]] == [
            "ENSG000001",
            "ENSG000002",
            "ENSG000003",
        ]
        barcodes = [value.decode() for value in handle["matrix/barcodes"][:]]
        assert barcodes == [f"istcell_{index:08d}" for index in range(4)]
    annotations = pd.read_csv(prepared["annotation_file"])
    assert set(annotations["annotate"]) == {"normal", "tumor"}
    coordinates = pd.read_parquet(prepared["spatial_file"])
    assert coordinates.columns.tolist() == ["barcode", "array_row", "array_col"]
    assert prepared["n_cells"] == 4
    key = pd.read_csv(tmp_path / "input" / "cell_cluster_key.tsv", sep="\t", dtype=str)
    assert key["cell_id"].tolist() == [f"cell_{index}" for index in range(4)]
    assert key["stmut_barcode"].tolist() == barcodes


def test_prepare_stmut_records_panel_cutoff_retention(tmp_path):
    h5ad = tmp_path / "input.h5ad"
    _synthetic_adata(h5ad)
    prepared = prepare_stmut_inputs(
        h5ad,
        tmp_path / "input",
        counts_layer="raw_counts",
        cluster_obs_column="cell_type",
        status_obs_column="status",
        manual_cutoff=2,
    )
    assert prepared["preparation"]["manual_cutoff"] == 2
    assert prepared["preparation"]["n_cells_meeting_manual_cutoff"] == 4


def test_prepare_stmut_inputs_rejects_mixed_status_expression_cluster(tmp_path):
    h5ad = tmp_path / "input.h5ad"
    _synthetic_adata(h5ad, mixed_cluster=True)
    with pytest.raises(ValueError, match="single tumor/normal annotation"):
        prepare_stmut_inputs(
            h5ad,
            tmp_path / "input",
            counts_layer="raw_counts",
            cluster_obs_column="cell_type",
            status_obs_column="status",
        )


def test_standardize_stmut_outputs_weights_native_units_by_source_cells(tmp_path):
    native_dir = tmp_path / "native"
    input_dir = tmp_path / "input"
    stmut_dir = tmp_path / "stmut"
    (native_dir / "tables").mkdir(parents=True)
    input_dir.mkdir()
    (stmut_dir / "src" / "stmut_hires" / "data").mkdir(parents=True)

    pd.DataFrame(
        {
            "chromosome": ["chr1", "chr1"],
            "Gene stable ID": ["ENSG000001", "ENSG000002"],
            "normal_unit": [0.0, 0.0],
            "tumor_small": [1.0, 0.5],
            "tumor_large": [-1.0, -0.5],
        }
    ).to_csv(
        native_dir / "tables" / "CNVs_OrganizedByGEcluster_UMIcount.cdt",
        sep="\t",
        index=False,
    )
    pd.DataFrame(
        {
            "main_barcode": ["normal_unit", "tumor_small", "tumor_large"],
            "merged_barcodes": ["normal_unit", "tumor_small", "a,b,tumor_large"],
        }
    ).to_csv(native_dir / "tables" / "cluster_barcodes_summary.csv", index=False)
    pd.DataFrame(
        {
            "cell_id": ["normal_unit", "tumor_small", "tumor_large"],
            "status": ["normal", "tumor", "tumor"],
            "source_cluster": ["immune", "epithelial", "epithelial"],
            "stmut_cluster": ["cluster1", "cluster2", "cluster2"],
            "x": [0.0, 2.0, 3.0],
            "y": [0.0, 1.0, 1.0],
        }
    ).to_csv(input_dir / "cell_cluster_key.tsv", sep="\t", index=False)
    pd.DataFrame(
        {
            "Gene stable ID": ["ENSG000001", "ENSG000002"],
            "Gene % GC content": [50, 50],
            "Chromosome/scaffold name": [1, 1],
            "Gene start (bp)": [10, 20],
            "Gene end (bp)": [15, 25],
            "Gene name": ["G1", "G2"],
        }
    ).to_csv(
        stmut_dir / "src" / "stmut_hires" / "data" / "ensembl-gene-info.hg38.tsv",
        sep="\t",
        index=False,
    )

    summary = standardize_stmut_outputs(
        native_dir, input_dir, stmut_dir, tmp_path, profile_values=["tumor"]
    )
    profile = pd.read_csv(tmp_path / "gene_profile.tsv", sep="\t")
    # Native tumor-unit weights are 1/4 and 3/4.
    np.testing.assert_allclose(profile["CNV_value"], [-0.5, -0.25])
    assert summary["n_profile_units"] == 2
    assert summary["n_profile_cells"] == 4
