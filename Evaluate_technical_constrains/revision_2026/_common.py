"""Shared paths and config for the revision_2026 simulation scripts.

rev2 (D14b): all inputs and outputs in data/runs_rev2/ and results/revision_2026/rev2/;
the first pilot (data/runs_rev/, results/revision_2026/metrics_rev.csv) is kept as is.
"""

from pathlib import Path

import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CONFIG = yaml.safe_load((HERE / "config_revision.yaml").read_text())
TEMPLATE_INDEX = ROOT / "manifests/template_adata_index.csv"
RUNS_MANIFEST = ROOT / "manifests/runs_rev2.csv"
RUNS_DIR = ROOT / "data/runs_rev2"
RESULTS_DIR = ROOT / "results/revision_2026/rev2"
STATUS_LOG = RESULTS_DIR / "run_status.csv"


def panel_genes(panel):
    path = CONFIG["panels"][panel]["genes"]
    if path is None:
        return None
    return (HERE / path).read_text().split()


def input_path(run_id):
    return RUNS_DIR / f"{run_id}.h5ad"


def output_path(run_id, arm):
    return RUNS_DIR / f"{run_id}_{arm}_CNVinf.h5ad"


def log_status(run_id, stage, status, duration_sec=0.0, message=""):
    STATUS_LOG.parent.mkdir(parents=True, exist_ok=True)
    row = pd.DataFrame([{
        "run_id": run_id, "stage": stage, "status": status, "time": pd.Timestamp.now(),
        "duration_sec": round(duration_sec, 2), "message": message,
    }])
    row.to_csv(STATUS_LOG, mode="a", header=not STATUS_LOG.exists(), index=False)
