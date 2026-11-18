import json
import os
import subprocess
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import yaml
from scipy import sparse


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark_runtime import RunLogger, run_monitored  # noqa: E402
from run_benchmark import _build_method_stages, _stage_artifacts_valid  # noqa: E402


def test_monitor_preserves_logs_warnings_and_process_resources(tmp_path):
    helper = tmp_path / "child.py"
    helper.write_text(
        "import subprocess,sys,time\n"
        "print('parent output', flush=True)\n"
        "print('WARNING: measured warning', file=sys.stderr, flush=True)\n"
        "p=subprocess.Popen([sys.executable,'-c','import time; x=bytearray(8000000); time.sleep(0.8)'])\n"
        "p.wait()\n"
    )
    logger = RunLogger(tmp_path / "logs" / "runner.log")
    result, warnings = run_monitored(
        [sys.executable, str(helper)], cwd=tmp_path, env=os.environ.copy(),
        method_id="demo", phase="infer", log_dir=tmp_path / "logs", logger=logger,
        sample_interval=0.1,
    )
    logger.close()
    assert result.status == "ok"
    assert result.peak_process_count >= 2
    assert result.peak_rss_bytes > 8_000_000
    assert sum(warnings.values()) == 1
    assert "parent output" in Path(result.stdout_log).read_text()
    assert "measured warning" in Path(result.stderr_log).read_text()
    assert "parent output" in (tmp_path / "logs" / "runner.log").read_text()


def _write_tiny_h5ad(path: Path):
    counts = sparse.csr_matrix(np.asarray([[2, 0], [0, 3]], dtype=np.int32))
    obs = pd.DataFrame(
        {"cell_type_oct25": ["Epithelial", "T_cells"]}, index=["0", "1"]
    )
    var = pd.DataFrame(index=["G1", "G2"])
    data = ad.AnnData(X=counts.copy(), obs=obs, var=var)
    data.layers["raw_counts"] = counts
    data.obsm["spatial"] = np.asarray([[0, 0], [1, 1]], dtype=float)
    data.write_h5ad(path)


def test_runner_continues_after_failure_and_resume_skips_success(tmp_path):
    input_path = tmp_path / "input.h5ad"
    _write_tiny_h5ad(input_path)
    helper = tmp_path / "method.py"
    helper.write_text(
        "import pathlib,sys\n"
        "mode,out=sys.argv[1],pathlib.Path(sys.argv[2]); out.mkdir(parents=True,exist_ok=True)\n"
        "print('method '+mode, flush=True)\n"
        "sys.exit(7) if mode=='fail' else (out/'gene_profile.tsv').write_text('gene\\tchromosome\\tstart\\tend\\tCNV_value\\nG1\\tchr1\\t1\\t2\\t0\\n')\n"
    )
    results = tmp_path / "results"
    cfg = {
        "sample_id": "tiny", "input_path": str(input_path), "results_dir": str(results),
        "python_executable": sys.executable, "rscript_executable": "/usr/bin/false",
        "counts_layer": "raw_counts", "continue_on_error": True,
        "benchmark_annotation": {"source_column": "cell_type_oct25", "tumor_values": ["Epithelial"], "status_column": "benchmark_status"},
        "resources": {"cpu_affinity": None, "thread_limit": 1, "sample_interval_seconds": 0.1},
        "methods": {
            "fails": {"enabled": True, "phases": ["phase1"], "command": f"{sys.executable} {helper} fail {{outdir}}"},
            "succeeds": {"enabled": True, "phases": ["phase1"], "command": f"{sys.executable} {helper} ok {{outdir}}"},
            "later": {"enabled": True, "phases": ["spatial"], "deferred": True, "deferred_reason": "test"},
        },
        "wes": {"enabled": False}, "plots": {"enabled": False},
    }
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(cfg, sort_keys=False))
    command = [sys.executable, str(ROOT / "run_benchmark.py"), "--config", str(config), "--phase", "phase1"]
    first = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
    assert first.returncode == 0, first.stderr
    run_id = (results / "tiny" / "latest_run.txt").read_text().strip()
    run_root = results / "tiny" / "runs" / run_id
    report = json.loads((run_root / "summary" / "run_report.json").read_text())
    resolved = yaml.safe_load((run_root / "config.resolved.yaml").read_text())
    assert Path(resolved["_runtime"]["config_dir"]) == tmp_path
    assert Path(resolved["_runtime"]["source_config"]) == config
    assert report["methods"]["fails"]["status"] == "failed"
    assert report["methods"]["succeeds"]["status"] == "ok"
    assert report["methods"]["later"]["status"] == "deferred"
    success_log = run_root / "logs" / "succeeds" / "infer_and_standardize.stdout.log"
    before = success_log.stat().st_mtime_ns
    time.sleep(0.01)
    resumed = subprocess.run(
        [sys.executable, str(ROOT / "run_benchmark.py"), "--config", str(config), "--resume-run", run_id],
        cwd=ROOT, text=True, capture_output=True,
    )
    assert resumed.returncode == 0, resumed.stderr
    assert success_log.stat().st_mtime_ns == before
    prepared = ad.read_h5ad(run_root / "work" / "prepared" / "tiny.input.h5ad")
    assert prepared.obs["benchmark_status"].astype(str).tolist() == ["tumor", "normal"]

    cfg["resources"]["thread_limit"] = 2
    config.write_text(yaml.safe_dump(cfg, sort_keys=False))
    refused = subprocess.run(
        [sys.executable, str(ROOT / "run_benchmark.py"), "--config", str(config), "--resume-run", run_id],
        cwd=ROOT, text=True, capture_output=True,
    )
    assert refused.returncode != 0
    assert "configuration or canonical input checksum changed" in refused.stderr


def test_stmut_runner_uses_separate_supported_stage_arguments(tmp_path):
    source = tmp_path / "stmut"
    source.mkdir()
    cfg = {
        "sample_id": "tiny",
        "python_executable": sys.executable,
        "counts_layer": "raw_counts",
        "evaluation_profile": {"obs_column": "benchmark_status", "obs_values": ["tumor"]},
    }
    method_cfg = {
        "adapter": "stmut",
        "result_name": "stmut_native",
        "params": {
            "source_dir": str(source),
            "python_executable": sys.executable,
            "status_obs_column": "benchmark_status",
        },
    }
    stages, _ = _build_method_stages(
        "stmut_native", method_cfg, cfg, tmp_path, tmp_path / "run"
    )
    assert [name for name, _ in stages] == ["prepare", "native_inference", "standardize"]
    for _, command in stages:
        assert "--profile-obs-column" not in command
        assert command[command.index("--profile-obs-values") + 1] == "tumor"


def test_starch_preparation_artifacts_validate_for_resume(tmp_path):
    input_dir = tmp_path / "starch" / "input"
    input_dir.mkdir(parents=True)
    for filename in (
        "preparation.json",
        "starch_expression.tsv.gz",
        "cell_coordinate_map.tsv",
    ):
        (input_dir / filename).write_text("validated\n")
    assert _stage_artifacts_valid("starch", "prepare", tmp_path / "starch")
