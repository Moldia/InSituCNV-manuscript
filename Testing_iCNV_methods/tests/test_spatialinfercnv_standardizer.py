import sys
from pathlib import Path

import pandas as pd


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from standardize_spatialinfercnv import standardize_spatialinfercnv  # noqa: E402


def test_chunked_standardizer_aggregates_without_loading_complete_hmm(tmp_path):
    native = tmp_path / "native"
    inputs = tmp_path / "input"
    native.mkdir()
    inputs.mkdir()
    hmm = native / "sample.HMMi6.pred_cnv_genes.dat"
    pd.DataFrame(
        {
            "cell_group_name": ["tumor_1", "tumor_2", "tumor_1", "normal_1"],
            "state": [4, 2, 5, 1],
            "gene": ["ENSG1.1", "ENSG1.1", "ENSG2.1", "ENSG1.1"],
        }
    ).to_csv(hmm, sep="\t", index=False)
    pd.DataFrame({"cell_id": ["tumor_1", "tumor_2", "normal_1"]}).to_csv(
        inputs / "retained_cells.tsv", sep="\t", index=False
    )
    obs = tmp_path / "obs.tsv"
    pd.DataFrame(
        {"cell_id": ["tumor_1", "tumor_2", "normal_1"],
         "benchmark_status": ["tumor", "tumor", "normal"]}
    ).to_csv(obs, sep="\t", index=False)
    var = tmp_path / "var.tsv"
    pd.DataFrame(
        {"gene": ["G1", "G2", "G3"], "gene_ids": ["ENSG1", "ENSG2", "ENSG3"]}
    ).to_csv(var, sep="\t", index=False)
    order = tmp_path / "gene_order.tsv"
    pd.DataFrame([
        ["ENSG1", "chr1", 10, 20], ["ENSG2", "chr1", 30, 40],
        ["ENSG3", "chr2", 10, 20],
    ]).to_csv(order, sep="\t", index=False, header=False)

    metadata = standardize_spatialinfercnv(
        native_dir=native, input_dir=inputs, obs_path=obs, var_path=var,
        gene_order_path=order, outdir=tmp_path / "out",
        profile_obs_column="benchmark_status", profile_obs_values=["tumor"], chunksize=2,
    )
    profile = pd.read_csv(tmp_path / "out" / "gene_profile.tsv", sep="\t")
    assert dict(zip(profile["gene"], profile["CNV_value"])) == {"G1": 0.0, "G2": 1.0, "G3": 0.0}
    assert metadata["native_hmm_rows"] == 4
    assert metadata["chunks"] == 2
    assert metadata["n_profile_cells"] == 2
