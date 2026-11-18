import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from standardize_spatial_r_methods import (  # noqa: E402
    highspaclone_gene_bins,
    highspaclone_profile,
    slidecna_profile,
)


def _gene_order(n_chr1, n_chr2):
    return pd.DataFrame({
        "gene": [f"a{i}" for i in range(n_chr1)] + [f"b{i}" for i in range(n_chr2)] + ["x0"],
        "chromosome": ["chr1"] * n_chr1 + ["chr2"] * n_chr2 + ["chrX"],
        "start": list(range(n_chr1)) + list(range(n_chr2)) + [0],
        "end": list(range(1, n_chr1 + 1)) + list(range(1, n_chr2 + 1)) + [1],
    })


def test_highspaclone_bins_follow_running_mean_layout():
    # chr1: 9 genes, window 5, step 2 -> filter positions 0..4, kept 0,2,4 -> 3 bins
    # centred on genes 2, 4, 6. chr2: 3 genes <= window -> one bin. chrX excluded.
    bins = highspaclone_gene_bins(_gene_order(9, 3), window_size=5, step=2)
    chr1 = bins[bins["chromosome"] == "chr1"]["bin"].tolist()
    assert chr1 == ["chr1_1"] * 4 + ["chr1_2"] * 2 + ["chr1_3"] * 3
    assert bins[bins["chromosome"] == "chr2"]["bin"].unique().tolist() == ["chr2_1"]
    assert "chrX" not in set(bins["chromosome"])


def test_highspaclone_profile_is_log2_of_mean_ratio_over_profile_cells():
    cna = pd.DataFrame(
        {"chr1_1": [2.0, 2.0, 1.0], "chr1_2": [0.5, 0.5, 1.0], "chr1_3": [1.0, 1.0, 9.0],
         "chr2_1": [1.0, 4.0, 1.0]},
        index=["t1", "t2", "n1"],
    )
    profile = highspaclone_profile(cna, _gene_order(9, 3), ["t1", "t2", "absent"], 5, 2)
    values = dict(zip(profile["gene"], profile["CNV_value"]))
    assert values["a0"] == pytest.approx(1.0)
    assert values["a4"] == pytest.approx(-1.0)
    assert values["a8"] == pytest.approx(0.0)
    assert values["b0"] == pytest.approx(np.log2(2.5))
    assert profile["n_profile_cells"].unique().tolist() == [2]


def test_highspaclone_profile_rejects_mismatched_bins():
    cna = pd.DataFrame({"chr1_1": [1.0]}, index=["t1"])
    with pytest.raises(ValueError, match="Bin layout"):
        highspaclone_profile(cna, _gene_order(9, 3), ["t1"], 5, 2)


def test_slidecna_profile_weights_bins_by_cells():
    bins = pd.DataFrame({
        "bin": [1, 1, 2, 2],
        "GENE": ["G1", "G2", "G1", "G2"],
        "chr": ["chr1"] * 4,
        "start": [10, 20, 10, 20],
        "end": [11, 21, 11, 21],
        "N_bin": [3, 3, 1, 1],
        "value": [2.0, 1.0, 6.0, 1.0],
    })
    profile = slidecna_profile(bins).set_index("gene")
    # G1: (3 * 2 + 1 * 6) / 4 = 3 -> log2(3); G2: neutral.
    assert profile.loc["G1", "CNV_value"] == pytest.approx(np.log2(3.0))
    assert profile.loc["G2", "CNV_value"] == pytest.approx(0.0)
    assert profile["n_profile_cells"].unique().tolist() == [4]
    assert list(profile.columns) == ["chromosome", "start", "end", "CNV_value", "n_profile_cells"]
