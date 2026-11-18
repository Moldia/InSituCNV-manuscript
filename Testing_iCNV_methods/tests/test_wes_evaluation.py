import sys
from pathlib import Path

import pandas as pd
import yaml


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from evaluate_wes import evaluate  # noqa: E402


def test_evaluate_discovers_standard_gene_profile(tmp_path):
    results = tmp_path / "results"
    profile_dir = results / "sampleA" / "starch"
    profile_dir.mkdir(parents=True)
    starts = list(range(1, 121, 10))
    truth_values = [-0.5] * 4 + [0.0] * 4 + [0.5] * 4
    pd.DataFrame(
        {
            "gene": [f"G{i}" for i in range(12)],
            "chromosome": ["chr1"] * 12,
            "start": starts,
            "end": [value + 4 for value in starts],
            "CNV_value": truth_values,
        }
    ).to_csv(profile_dir / "gene_profile.tsv", sep="\t", index=False)

    wes_path = tmp_path / "wes.csv"
    pd.DataFrame(
        {
            "sampleID": ["WES_A"] * 12,
            "chrom": ["chr1"] * 12,
            "loc.start": starts,
            "loc.end": [value + 4 for value in starts],
            "seg.mean": truth_values,
            "C": [1] * 4 + [2] * 4 + [3] * 4,
        }
    ).to_csv(wes_path, index=False)

    config = {
        "sample_id": "sampleA",
        "results_dir": str(results),
        "methods": {"starch": {"enabled": True}},
        "wes": {
            "enabled": True,
            "path": str(wes_path),
            "sample_id": "WES_A",
            "bin_size_bp": None,
            "min_genes_per_bin": 1,
            "fixed_wes_threshold": 0.2,
            "method_min_threshold": 0.0001,
            "method_max_threshold": 1.0,
            "sensitivity": {
                "enabled": True,
                "bin_sizes_bp": [50],
                "wes_thresholds": [0.2],
                "min_truth_events_per_class": 1,
            },
        },
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    output = evaluate(config_path)

    metrics = pd.read_csv(output, sep="\t")
    assert metrics.loc[0, "method"] == "starch"
    assert metrics.loc[0, "auc_mean"] == 1.0
    assert metrics.loc[0, "f1_mean"] == 1.0
    common = pd.read_csv(output.parent / "wes_method_metrics_common_bins.tsv", sep="\t")
    assert common.loc[0, "n_rows"] == 12


def test_common_bin_metrics_use_identical_rows_across_methods(tmp_path):
    results = tmp_path / "results"
    starts = list(range(1, 121, 10))
    truth_values = [-0.5] * 4 + [0.0] * 4 + [0.5] * 4
    for method, n_genes in (("method_a", 12), ("method_b", 10)):
        profile_dir = results / "sampleA" / method
        profile_dir.mkdir(parents=True)
        pd.DataFrame(
            {
                "gene": [f"G{i}" for i in range(n_genes)],
                "chromosome": ["chr1"] * n_genes,
                "start": starts[:n_genes],
                "end": [value + 4 for value in starts[:n_genes]],
                "CNV_value": truth_values[:n_genes],
            }
        ).to_csv(profile_dir / "gene_profile.tsv", sep="\t", index=False)

    wes_path = tmp_path / "wes.csv"
    pd.DataFrame(
        {
            "sampleID": ["WES_A"] * 12,
            "chrom": ["chr1"] * 12,
            "loc.start": starts,
            "loc.end": [value + 4 for value in starts],
            "seg.mean": truth_values,
            "C": [1] * 4 + [2] * 4 + [3] * 4,
        }
    ).to_csv(wes_path, index=False)
    config = {
        "sample_id": "sampleA",
        "results_dir": str(results),
        "methods": {
            "method_a": {"enabled": True},
            "method_b": {"enabled": True},
        },
        "wes": {
            "enabled": True,
            "path": str(wes_path),
            "sample_id": "WES_A",
            "bin_size_bp": None,
            "min_genes_per_bin": 1,
            "fixed_wes_threshold": 0.2,
            "method_min_threshold": 0.0001,
            "method_max_threshold": 1.0,
            "sensitivity": {
                "enabled": True,
                "bin_sizes_bp": [50],
                "wes_thresholds": [0.2],
                "min_truth_events_per_class": 1,
            },
        },
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    output = evaluate(config_path)

    available = pd.read_csv(output, sep="\t").set_index("method")
    common = pd.read_csv(output.parent / "wes_method_metrics_common_bins.tsv", sep="\t")
    rows = pd.read_csv(output.parent / "common_bin_method_values.tsv", sep="\t")
    assert available.loc["method_a", "n_rows"] == 12
    assert available.loc["method_b", "n_rows"] == 10
    assert common.groupby("method")["n_rows"].first().to_dict() == {
        "method_a": 10,
        "method_b": 10,
    }
    assert rows.groupby("method").size().nunique() == 1
    sensitivity = pd.read_csv(output.parent / "wes_sensitivity_metrics.tsv", sep="\t")
    support = pd.read_csv(output.parent / "wes_truth_event_support.tsv", sep="\t")
    assert set(sensitivity["method"]) == {"method_a", "method_b"}
    assert support.loc[0, "bin_size_bp"] == 50
