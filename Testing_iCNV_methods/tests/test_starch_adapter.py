import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from run_starch import (  # noqa: E402
    _configure_starch_gene_window,
    prepare_starch_input,
    standardize_starch_outputs,
)


def _synthetic_adata(path: Path) -> ad.AnnData:
    n_cells = 12
    counts = sparse.csr_matrix(np.full((n_cells, 4), 4, dtype=np.int32))
    obs = pd.DataFrame(
        {"status": ["normal"] * 8 + ["tumor"] * 4},
        index=[f"cell_{i}" for i in range(n_cells)],
    )
    var = pd.DataFrame(index=["G1", "G2", "G3", "G4"])
    adata = ad.AnnData(X=counts.copy(), obs=obs, var=var)
    adata.layers["raw_counts"] = counts
    adata.obsm["spatial"] = np.column_stack(
        [np.arange(n_cells, dtype=float), np.arange(n_cells, dtype=float) % 3]
    )
    adata.write_h5ad(path)
    return adata


def test_prepare_starch_input_scales_and_maps_cells(tmp_path):
    h5ad = tmp_path / "input.h5ad"
    _synthetic_adata(h5ad)
    prepared = prepare_starch_input(
        h5ad,
        tmp_path / "starch",
        max_cells=6,
        overflow="stratified_subsample",
        subsample_obs_column="status",
        normal_obs_column="status",
        normal_obs_values=["normal"],
        profile_obs_column="status",
        profile_obs_values=["tumor"],
        seed=7,
    )

    mapping = prepared["map_df"]
    assert len(mapping) == 6
    assert mapping["cell_id"].is_unique
    assert mapping["starch_coordinate"].is_unique
    assert mapping["starch_coordinate"].str.match(r"^-?\d+\.\d+x-?\d+\.\d+$").all()
    assert mapping["status"].value_counts().to_dict() == {"normal": 4, "tumor": 2}
    assert prepared["normal_indices"] == mapping.index[mapping["status"] == "normal"].tolist()
    assert prepared["metadata"]["coordinate_scale_factor"] > 0

    expression = pd.read_csv(prepared["expression_path"], sep="\t", index_col=0)
    assert expression.shape == (4, 6)
    assert expression.columns.tolist() == mapping["starch_coordinate"].tolist()
    assert np.issubdtype(expression.to_numpy().dtype, np.integer)


def test_prepare_starch_input_requires_explicit_overflow_choice(tmp_path):
    h5ad = tmp_path / "input.h5ad"
    _synthetic_adata(h5ad)
    with pytest.raises(ValueError, match="dense cell-by-cell network"):
        prepare_starch_input(h5ad, tmp_path / "starch", max_cells=5, overflow="error")


def test_standardize_outputs_builds_tumor_weighted_gene_profile(tmp_path):
    h5ad = tmp_path / "input.h5ad"
    _synthetic_adata(h5ad)
    prepared = prepare_starch_input(
        h5ad,
        tmp_path / "starch",
        max_cells=6,
        overflow="stratified_subsample",
        subsample_obs_column="status",
        normal_obs_column="status",
        normal_obs_values=["normal"],
        profile_obs_column="status",
        profile_obs_values=["tumor"],
        seed=7,
    )
    mapping = prepared["map_df"]
    states = pd.DataFrame(
        {
            0: [0, 1, 2, 1],
            1: [2, 2, 0, 1],
            2: [1, 1, 1, 1],
        },
        index=["G1", "G2", "G3", "G4"],
    )
    clone_ids = np.where(mapping["status"].eq("normal"), 2, [0, 1, 0, 1, 0, 1])
    labels = pd.Series(clone_ids, index=mapping["starch_coordinate"])
    gene_mapping = tmp_path / "genes.tsv"
    pd.DataFrame(
        {
            "name2": ["G1", "G2", "G3", "G4", "G1"],
            "chrom": ["chr1", "chr1", "chr1", "chr1", "chr1_alt"],
            "cdsStart": [10, 20, 30, 40, 999],
            "cdsEnd": [15, 25, 35, 45, 1000],
        }
    ).to_csv(gene_mapping, sep="\t", index=False)

    summary = standardize_starch_outputs(
        states,
        labels,
        mapping,
        gene_mapping,
        tmp_path / "starch",
        return_normal=True,
        profile_obs_column="status",
        profile_obs_values=["tumor"],
    )
    profile = pd.read_csv(tmp_path / "starch" / "gene_profile.tsv", sep="\t")
    calls = pd.read_csv(tmp_path / "starch" / "cell_calls.tsv", sep="\t")

    tumor_clone_counts = calls.loc[calls["cell_id"].isin(
        mapping.loc[mapping["status"] == "tumor", "cell_id"]
    ), "clone_id"].value_counts().sort_index()
    weights = tumor_clone_counts / tumor_clone_counts.sum()
    expected = (states.loc[:, weights.index] - 1).to_numpy() @ weights.to_numpy()
    np.testing.assert_allclose(profile["CNV_value"], expected)
    assert profile.loc[profile["gene"] == "G1", "start"].item() == 10
    assert summary["n_profile_cells"] == 2
    assert set(calls.loc[mapping["status"].eq("normal"), "cnv_call"]) == {"normal"}


def test_starch_gene_window_can_be_fixed_or_left_automatic():
    class DummyStarch:
        def get_bin_size(self, data, chroms):
            return 99

    selected = _configure_starch_gene_window(DummyStarch, 60)
    assert DummyStarch().get_bin_size(None, None) == 60
    assert selected == {"value": 60, "source": "configured"}

    class AutomaticDummyStarch:
        def get_bin_size(self, data, chroms):
            return 77

    selected = _configure_starch_gene_window(AutomaticDummyStarch, None)
    assert AutomaticDummyStarch().get_bin_size(None, None) == 77
    assert selected == {"value": 77, "source": "automatic"}
