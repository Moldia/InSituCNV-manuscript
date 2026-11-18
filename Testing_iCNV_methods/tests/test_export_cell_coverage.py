import json
import subprocess
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
EXPORT = SCRIPTS / "export_cell_coverage.py"


def _synthetic_tree(root: Path) -> Path:
    """A minimal config + source h5ad + one run dir with two methods."""
    n = 40
    rng = np.random.default_rng(0)
    adata = ad.AnnData(
        X=rng.poisson(5.0, size=(n, 6)).astype(np.float32),
        obs=pd.DataFrame(
            {"cell_type_oct25": ["Epithelial" if i % 2 else "T_cells" for i in range(n)]},
            index=[str(i) for i in range(n)],
        ),
    )
    adata.obsm["spatial"] = rng.uniform(0, 100, size=(n, 2))
    src = root / "1105_BL.h5ad"
    adata.write_h5ad(src)

    run = root / "results" / "S" / "runs" / "RUN1"
    (run / "methods" / "insitucnv").mkdir(parents=True)
    (run / "methods" / "scevan").mkdir(parents=True)
    # insitucnv rule: cnv_call != "normal"  -> epithelial cells profiled
    pd.DataFrame({
        "cell_id": [str(i) for i in range(n)],
        "clone_id": [1] * n,
        "cnv_call": ["clone_1" if i % 2 else "normal" for i in range(n)],
    }).to_csv(run / "methods" / "insitucnv" / "cell_calls.tsv", sep="\t", index=False)
    # scevan rule: native_call != "filtered"
    pd.DataFrame({
        "cell_id": [str(i) for i in range(n)],
        "cnv_call": ["unassigned"] * n,
        "status_call": ["unassigned"] * n,
        "native_call": ["tumor" if i % 4 == 1 else "filtered" for i in range(n)],
        "clone_id": ["NA"] * n,
    }).to_csv(run / "methods" / "scevan" / "cell_calls.tsv", sep="\t", index=False)

    cfg = root / "config.yaml"
    cfg.write_text(
        "sample_id: S\n"
        f'input_path: "{src}"\n'
        'results_dir: "./results"\n'
        "benchmark_annotation:\n"
        '  source_column: "cell_type_oct25"\n'
        '  tumor_values: ["Epithelial"]\n'
    )
    return cfg


def test_export_cell_coverage(tmp_path):
    cfg = _synthetic_tree(tmp_path)
    out = tmp_path / "out"
    res = subprocess.run(
        [sys.executable, str(EXPORT), "--config", str(cfg), "--run", "RUN1", "--insitucnv-run", "RUN1", "--out", str(out)],
        check=True, capture_output=True, text=True,
    )
    assert "SKIP" in res.stdout or "epithelial cells profiled" in res.stdout

    cov = pd.read_csv(out / "cell_coverage.tsv.gz", sep="\t")
    assert len(cov) == 40
    assert (cov["benchmark_status"] == "tumor").sum() == 20
    for col in ("insitucnv__profiled", "scevan__profiled"):
        assert col in cov.columns
        assert set(cov[col].unique()) <= {0, 1}
    # insitucnv profiles every epithelial cell; scevan a strict subset of them
    assert cov["insitucnv__profiled"].sum() == 20
    assert 0 < cov["scevan__profiled"].sum() < 20
    assert (cov.loc[cov["benchmark_status"] == "normal", "insitucnv__profiled"] == 0).all()

    prov = json.loads((out / "cell_coverage_provenance.json").read_text())
    assert prov["insitucnv"]["run_id"] == "RUN1"
    assert prov["insitucnv"]["n_profiled"] == 20
