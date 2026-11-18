#!/usr/bin/env python3
"""Failure-tolerant, run-scoped CNV benchmarking orchestrator."""

from __future__ import annotations

import argparse
import json
import os
import platform
import socket
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import psutil
import yaml

from benchmark_runtime import RunLogger, run_monitored, sha256_file, sha256_text, utc_now, write_json


BENCHMARK_DIR = Path(__file__).resolve().parent
PHASES = {"setup", "phase1", "spatial", "all"}
ADAPTER_SUFFIXES = {".py", ".R"}


def _resolve(value, base: Path = BENCHMARK_DIR) -> Path | None:
    if value is None:
        return None
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def _source_revision(path: Path | None) -> str:
    if path is None or not path.exists():
        return "missing"
    try:
        result = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"], check=True,
            capture_output=True, text=True, timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return result.stdout.strip() or "unknown"


def _git_value(path: Path, *arguments: str) -> str:
    try:
        result = subprocess.run(
            ["git", "-C", str(path), *arguments], check=True,
            capture_output=True, text=True, timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return result.stdout.strip() or "unknown"


def _adapter_checksums() -> dict[str, str]:
    """Hash benchmark-owned executable code, excluding tests and cached files."""
    paths = [BENCHMARK_DIR / "run_benchmark.py", BENCHMARK_DIR / "benchmark_runtime.py"]
    paths.extend(
        path for path in (BENCHMARK_DIR / "scripts").rglob("*")
        if path.is_file() and path.suffix in ADAPTER_SUFFIXES
    )
    return {
        str(path.relative_to(BENCHMARK_DIR)): sha256_file(path)
        for path in sorted(set(paths))
    }


def _local_code_checksum(path: Path) -> str:
    entries = []
    for source in sorted(path.rglob("*.py")):
        if "__pycache__" not in source.parts and ".ipynb_checkpoints" not in source.parts:
            entries.append(f"{source.relative_to(path)}\t{sha256_file(source)}")
    return sha256_text("\n".join(entries))


def _external_source_fingerprints(cfg: dict) -> dict[str, dict]:
    defaults = {
        "copykat_py": ("source_dir", "./external/Copykat_python"),
        "copykat_r": ("source_dir", "./external/copykat"),
        "scevan": ("source_dir", "./external/SCEVAN"),
        "starch": ("starch_dir", "./external/STARCH"),
        "stmut": ("source_dir", "./external/stmut-hires"),
        "spatialinfercnv": ("source_dir", "./external/SpatialInferCNV"),
        "highspaclone": ("source_dir", "./external/highSpaClone"),
        "slidecna": ("source_dir", "./external/SlideCNA"),
    }
    fingerprints = {}
    for method_id, method_cfg in cfg.get("methods", {}).items():
        if not bool(method_cfg.get("enabled", False)):
            continue
        implementation = str(method_cfg.get("adapter", method_id))
        params = method_cfg.get("params", {})
        if implementation == "insitucnv":
            source = BENCHMARK_DIR.parent / "insitucnv"
            fingerprints[method_id] = {
                "path": str(source),
                "content_sha256": _local_code_checksum(source),
            }
            continue
        if implementation not in defaults:
            continue
        key, default = defaults[implementation]
        source = _resolve(params.get(key, default))
        if source is None:
            fingerprints[method_id] = {"path": "", "revision": "missing"}
            continue
        diff = _git_value(source, "diff", "--no-ext-diff", "--binary", "HEAD")
        fingerprints[method_id] = {
            "path": str(source),
            "revision": _source_revision(source),
            "tree": _git_value(source, "rev-parse", "HEAD^{tree}"),
            "tracked_diff_sha256": sha256_text("" if diff == "unknown" else diff),
            "expected_revision": str(params.get("expected_revision", "")),
        }
    return fingerprints


def _auxiliary_input_checksums(cfg: dict, config_dir: Path) -> dict[str, str]:
    candidates: set[Path] = set()
    wes_path = cfg.get("wes", {}).get("path")
    if wes_path:
        resolved = _resolve(wes_path, config_dir)
        if resolved is not None:
            candidates.add(resolved)
    for method_cfg in cfg.get("methods", {}).values():
        params = method_cfg.get("params", {})
        for key in ("gene_annotation_h5ad", "gene_order_file", "gene_mapping_file"):
            if params.get(key):
                resolved = _resolve(params[key], config_dir)
                if resolved is not None:
                    candidates.add(resolved)
    return {
        str(path): sha256_file(path) if path.exists() and path.is_file() else "missing"
        for path in sorted(candidates)
    }


def _validated_source(method_id: str, params: dict, key: str, default: str) -> tuple[Path, str]:
    source = _resolve(params.get(key, default))
    revision = _source_revision(source)
    expected_value = params.get("expected_revision")
    expected = str(expected_value) if expected_value else ""
    if source is None or not source.exists():
        raise FileNotFoundError(f"{method_id} official source checkout is missing: {source}")
    if expected and revision != expected:
        raise RuntimeError(f"{method_id} source revision is {revision}, expected {expected}.")
    return source, revision


def _config_digest(cfg: dict) -> str:
    stable = {key: value for key, value in cfg.items() if key != "_runtime"}
    return sha256_text(yaml.safe_dump(stable, sort_keys=True))


def _method_phases(method_cfg: dict) -> set[str]:
    return {str(value) for value in method_cfg.get("phases", ["phase1"])}


def _new_run_id(config_digest: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}-{config_digest[:8]}"


def _run_root(results_dir: Path, sample_id: str, run_id: str) -> Path:
    return results_dir / sample_id / "runs" / run_id


def _output_stats(path: Path) -> dict:
    files = [value for value in path.rglob("*") if value.is_file()] if path.exists() else []
    return {
        "n_output_files": len(files),
        "output_bytes": sum(value.stat().st_size for value in files),
        "gene_profile_exists": (path / "gene_profile.tsv").exists(),
    }


def _stage_artifacts_valid(implementation: str, stage: str, method_dir: Path) -> bool:
    if stage == "prepare":
        if implementation == "starch":
            required = [
                method_dir / "input" / "preparation.json",
                method_dir / "input" / "starch_expression.tsv.gz",
                method_dir / "input" / "cell_coordinate_map.tsv",
            ]
        elif implementation == "stmut":
            required = [
                method_dir / "input" / "preparation.json",
                method_dir / "input" / "cell_cluster_key.tsv",
                method_dir / "input" / "filtered_feature_bc_matrix.h5",
            ]
        elif implementation in ("highspaclone", "slidecna"):
            required = [
                method_dir / "input" / "preparation.json",
                method_dir / "input" / "counts.mtx",
                method_dir / "input" / "gene_pos.csv",
            ]
        else:
            return True
        return all(path.exists() and path.stat().st_size > 0 for path in required)
    if stage == "native_inference":
        if implementation in ("insitucnv", "infercnvpy"):
            required = [method_dir / f"{implementation}_result.h5ad"]
        elif implementation == "copykat_py":
            required = [method_dir / "copykat_py_result.pkl"]
        elif implementation == "copykat_r":
            return bool(list(method_dir.glob("*copykat_prediction.txt"))) and bool(
                list(method_dir.glob("*CNA_raw_results_gene_by_cell.txt"))
            )
        elif implementation == "scevan":
            required = [
                method_dir / "scevan_result.rds",
                *method_dir.glob("*_CNAmtx.RData"),
                *method_dir.glob("*_count_mtx_annot.RData"),
            ]
            if len(required) < 3:
                return False
        elif implementation == "starch":
            required = [
                method_dir / "states_starch.csv",
                method_dir / "labels_starch.csv",
                method_dir / "native_metadata.json",
            ]
        elif implementation == "stmut":
            required = [
                method_dir / "native" / "tables" / "CNVs_OrganizedByGEcluster_UMIcount.cdt"
            ]
        elif implementation == "spatialinfercnv":
            return bool(list((method_dir / "native").rglob("*pred_cnv_genes.dat")))
        elif implementation == "highspaclone":
            required = [
                method_dir / "native" / "cna_data.tsv.gz",
                method_dir / "native" / "gene_order.tsv",
                method_dir / "native" / "cluster.tsv",
            ]
        elif implementation == "slidecna":
            required = [method_dir / "native" / "malignant_bins.tsv.gz"]
        else:
            return True
        return all(path.exists() and path.stat().st_size > 0 for path in required)
    if stage in {"standardize", "infer_and_standardize"}:
        profile = method_dir / "gene_profile.tsv"
        return profile.exists() and profile.stat().st_size > 0
    return True


def _environment(run_root: Path, method_id: str, thread_limit: int) -> dict[str, str]:
    env = os.environ.copy()
    cache = run_root / "cache" / method_id
    cache.mkdir(parents=True, exist_ok=True)
    env["NUMBA_CACHE_DIR"] = str(cache / "numba")
    env["MPLCONFIGDIR"] = str(cache / "matplotlib")
    env["XDG_CACHE_HOME"] = str(cache / "xdg")
    env["MPLBACKEND"] = "Agg"
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[key] = str(thread_limit)
    return env


def _shared_paths(run_root: Path, sample_id: str) -> dict[str, Path]:
    prepared = run_root / "work" / "prepared"
    return {
        "prepared_dir": prepared,
        "input_h5ad": prepared / f"{sample_id}.input.h5ad",
        "counts_tsv": prepared / f"{sample_id}.counts.tsv.gz",
        "obs_tsv": prepared / f"{sample_id}.obs.tsv.gz",
        "var_tsv": prepared / f"{sample_id}.var.tsv.gz",
        "metadata": prepared / f"{sample_id}.preparation.json",
    }


def _prepare_command(cfg: dict, config_dir: Path, run_root: Path) -> list[str]:
    sample_id = str(cfg["sample_id"])
    paths = _shared_paths(run_root, sample_id)
    annotation = cfg.get("benchmark_annotation", {})
    return [
        str(_resolve(cfg.get("python_executable", sys.executable), config_dir)),
        str(BENCHMARK_DIR / "scripts" / "prepare_input.py"),
        "--input", str(_resolve(cfg["input_path"], config_dir)), "--sample-id", sample_id,
        "--out-h5ad", str(paths["input_h5ad"]), "--out-counts", str(paths["counts_tsv"]),
        "--out-obs", str(paths["obs_tsv"]), "--out-var", str(paths["var_tsv"]),
        "--out-metadata", str(paths["metadata"]),
        "--counts-layer", str(cfg.get("counts_layer", "raw_counts")),
        "--annotation-source-column", str(annotation.get("source_column", "cell_type_oct25")),
        "--tumor-values", ",".join(str(v) for v in annotation.get("tumor_values", ["Epithelial"])),
        "--status-column", str(annotation.get("status_column", "benchmark_status")),
    ] + (
        ["--gene-annotation-h5ad", str(_resolve(annotation["gene_annotation_h5ad"], config_dir))]
        if annotation.get("gene_annotation_h5ad")
        else []
    )


def _profile_args(cfg: dict) -> list[str]:
    evaluation = cfg.get("evaluation_profile", {})
    return [
        "--profile-obs-column", str(evaluation.get("obs_column", "benchmark_status")),
        "--profile-obs-values", ",".join(str(v) for v in evaluation.get("obs_values", ["tumor"])),
    ]


def _build_method_stages(method_id: str, method_cfg: dict, cfg: dict, config_dir: Path, run_root: Path):
    implementation = str(method_cfg.get("adapter", method_id))
    params = method_cfg.get("params", {})
    sample_id = str(cfg["sample_id"])
    paths = _shared_paths(run_root, sample_id)
    outdir = run_root / "methods" / str(method_cfg.get("result_name", method_id))
    outdir.mkdir(parents=True, exist_ok=True)
    common_python = str(_resolve(cfg.get("python_executable", sys.executable), config_dir))
    common_rscript = str(_resolve(cfg.get("rscript_executable", "/usr/bin/Rscript"), config_dir))
    profile_args = _profile_args(cfg)
    provenance = {
        "method_id": method_id, "implementation": implementation,
        "support_class": method_cfg.get("support_class", "unspecified"),
        "comparison_tier": method_cfg.get("comparison_tier", "compatibility"),
        "method_dir": str(outdir), "parameter_changes": method_cfg.get("parameter_changes", []),
    }

    if method_cfg.get("command"):
        command = str(method_cfg["command"]).format(
            input_h5ad=paths["input_h5ad"], outdir=outdir, sample_id=sample_id
        )
        return [("infer_and_standardize", ["bash", "-lc", command])], provenance

    if implementation in ("insitucnv", "infercnvpy"):
        base = [
            common_python, str(BENCHMARK_DIR / "scripts" / "run_insitucnv.py"),
            "--h5ad", str(paths["input_h5ad"]), "--outdir", str(outdir), "--sample", sample_id,
            "--method", implementation,
            "--gene-annotation-h5ad", str(_resolve(params["gene_annotation_h5ad"], config_dir)),
            "--counts-layer", str(params.get("counts_layer", "raw_counts")),
            "--reference-key", str(params.get("reference_key", "cell_type_oct25")),
            "--reference-values", ",".join(str(v) for v in params.get("reference_values", [])),
            "--target-sum", str(float(params.get("target_sum", 10000))),
            "--smooth-neighbors", str(int(params.get("smooth_neighbors", 100))),
            "--window-size", str(int(params.get("window_size", 60))),
            "--step", str(int(params.get("step", 10))),
            "--lfc-clip", str(float(params.get("lfc_clip", 4))), *profile_args,
        ]
        if implementation == "infercnvpy":
            base.append("--no-smoothing")
        return [
            ("native_inference", [*base, "--native-only"]),
            ("standardize", [*base, "--reuse-native-output"]),
        ], provenance

    if implementation == "copykat_py":
        source, revision = _validated_source(method_id, params, "source_dir", "./external/Copykat_python")
        provenance.update(source_dir=str(source), source_revision=revision)
        base = [
            str(_resolve(params.get("python_executable"), config_dir)),
            str(BENCHMARK_DIR / "scripts" / "run_copykat_py.py"),
            "--h5ad", str(paths["input_h5ad"]), "--outdir", str(outdir), "--sample", sample_id,
            "--counts-layer", str(params.get("counts_layer", "raw_counts")),
            "--n-cores", str(int(params.get("n_cores", 4))), *profile_args,
        ]
        return [
            ("native_inference", [*base, "--native-only"]),
            ("standardize", [*base, "--reuse-native-output"]),
        ], provenance

    if implementation == "copykat_r":
        source, revision = _validated_source(method_id, params, "source_dir", "./external/copykat")
        provenance.update(source_dir=str(source), source_revision=revision)
        base = [
            str(_resolve(params.get("rscript_executable"), config_dir) or common_rscript),
            str(BENCHMARK_DIR / "scripts" / "run_copykat.R"),
            "--counts", str(paths["counts_tsv"]), "--obs", str(paths["obs_tsv"]),
            "--outdir", str(outdir), "--sample", sample_id,
            "--n-cores", str(int(params.get("n_cores", 4))),
            "--source-revision", revision, *profile_args,
        ]
        return [
            ("native_inference", [*base, "--reuse-native-output", "FALSE", "--native-only", "TRUE"]),
            ("standardize", [*base, "--reuse-native-output", "TRUE"]),
        ], provenance

    if implementation == "scevan":
        source, revision = _validated_source(method_id, params, "source_dir", "./external/SCEVAN")
        provenance.update(source_dir=str(source), source_revision=revision)
        base = [
            str(_resolve(params.get("rscript_executable"), config_dir) or common_rscript),
            str(BENCHMARK_DIR / "scripts" / "run_scevan.R"),
            "--counts", str(paths["counts_tsv"]), "--obs", str(paths["obs_tsv"]),
            "--outdir", str(outdir), "--sample", sample_id,
            "--n-cores", str(int(params.get("n_cores", 4))),
            "--source-revision", revision, *profile_args,
        ]
        return [
            ("native_inference", [*base, "--reuse-native-output", "FALSE", "--native-only", "TRUE"]),
            ("standardize", [*base, "--reuse-native-output", "TRUE"]),
        ], provenance

    if implementation == "starch":
        source, revision = _validated_source(method_id, params, "starch_dir", "./external/STARCH")
        provenance.update(source_dir=str(source), source_revision=revision)
        base = [
            common_python, str(BENCHMARK_DIR / "scripts" / "run_starch.py"),
            "--h5ad", str(paths["input_h5ad"]), "--outdir", str(outdir), "--sample", sample_id,
            "--starch-dir", str(source), "--counts-layer", str(params.get("counts_layer", "raw_counts")),
            "--coordinate-key", str(params.get("coordinate_key", "spatial")),
            "--coordinate-scale", str(params.get("coordinate_scale", "median_nn")),
            "--max-cells", str(int(params.get("max_cells", 5000))),
            "--overflow", str(params.get("overflow", "stratified_subsample")),
            "--subsample-obs-column", str(params.get("subsample_obs_column", "cell_type_oct25")),
            "--normal-obs-column", str(params.get("normal_obs_column", "benchmark_status")),
            "--normal-obs-values", ",".join(str(v) for v in params.get("normal_obs_values", ["normal"])),
            "--n-clusters", str(int(params.get("n_clusters", 1))),
            "--beta-spot", str(float(params.get("beta_spot", 2))),
            "--threads", str(int(params.get("threads", 4))), "--return-normal", "1",
            "--seed", str(int(params.get("seed", 0))), *profile_args,
        ]
        return [
            ("prepare", [*base, "--prepare-only"]),
            ("native_inference", [*base, "--reuse-prepared-input", "--native-only"]),
            ("standardize", [*base, "--reuse-prepared-input", "--reuse-native-output"]),
        ], provenance

    if implementation == "stmut":
        source, revision = _validated_source(method_id, params, "source_dir", "./external/stmut-hires")
        provenance.update(source_dir=str(source), source_revision=revision)
        profile_values = ",".join(
            str(value)
            for value in cfg.get("evaluation_profile", {}).get("obs_values", ["tumor"])
        )
        base = [
            common_python, str(BENCHMARK_DIR / "scripts" / "run_stmut.py"),
            "--h5ad", str(paths["input_h5ad"]), "--outdir", str(outdir), "--sample", sample_id,
            "--stmut-dir", str(source), "--stmut-python", str(_resolve(params.get("python_executable"), config_dir)),
            "--counts-layer", str(params.get("counts_layer", "raw_counts")),
            "--cluster-obs-column", str(params.get("cluster_obs_column", "cell_type_oct25")),
            "--status-obs-column", str(params.get("status_obs_column", "benchmark_status")),
            "--cores", str(int(params.get("cores", 4))),
            "--num-processes", str(int(params.get("num_processes", 4))),
            "--grouping-cutoff", str(int(params.get("grouping_cutoff", 1000))),
            "--window", str(int(params.get("window", 100))),
            "--profile-obs-values", profile_values,
        ]
        if params.get("gene_annotation_h5ad"):
            base.extend([
                "--gene-annotation-h5ad",
                str(_resolve(params["gene_annotation_h5ad"], config_dir)),
            ])
        if params.get("manual_cutoff") is not None:
            base.extend(["--manual-cutoff", str(int(params["manual_cutoff"]))])
        return [
            ("prepare", [*base, "--prepare-only"]),
            ("native_inference", [*base, "--reuse-prepared-input", "--native-only"]),
            ("standardize", [*base, "--reuse-prepared-input", "--reuse-native-output"]),
        ], provenance

    if implementation == "spatialinfercnv":
        source, revision = _validated_source(method_id, params, "source_dir", "./external/SpatialInferCNV")
        provenance.update(source_dir=str(source), source_revision=revision)
        rscript = str(_resolve(params.get("rscript_executable"), config_dir) or common_rscript)
        gene_order = _resolve(params["gene_order_file"], config_dir)
        native = [
            rscript, str(BENCHMARK_DIR / "scripts" / "run_spatialinfercnv.R"),
            "--counts", str(paths["counts_tsv"]), "--obs", str(paths["obs_tsv"]),
            "--var", str(paths["var_tsv"]), "--outdir", str(outdir), "--sample", sample_id,
            "--gene-order-file", str(gene_order), "--n-threads", str(int(params.get("n_threads", 4))),
            "--source-revision", revision, "--reuse-native-output", "FALSE", "--native-only", "TRUE",
            *profile_args,
        ]
        standardize = [
            common_python, str(BENCHMARK_DIR / "scripts" / "standardize_spatialinfercnv.py"),
            "--native-dir", str(outdir / "native"), "--input-dir", str(outdir / "input"),
            "--obs", str(paths["obs_tsv"]), "--var", str(paths["var_tsv"]),
            "--gene-order-file", str(gene_order), "--outdir", str(outdir), *profile_args,
        ]
        return [("native_inference", native), ("standardize", standardize)], provenance

    if implementation in ("highspaclone", "slidecna"):
        default_source = {"highspaclone": "./external/highSpaClone", "slidecna": "./external/SlideCNA"}
        source, revision = _validated_source(method_id, params, "source_dir", default_source[implementation])
        provenance.update(source_dir=str(source), source_revision=revision)
        evaluation = cfg.get("evaluation_profile", {})
        prepare = [
            common_python, str(BENCHMARK_DIR / "scripts" / "prepare_spatial_r_input.py"),
            "--h5ad", str(paths["input_h5ad"]), "--outdir", str(outdir),
            "--counts-layer", str(params.get("counts_layer", "raw_counts")),
            "--cell-type-column", str(params.get("cell_type_column", "cell_type_oct25")),
            "--status-column", str(evaluation.get("obs_column", "benchmark_status")),
            "--tumor-values", ",".join(str(v) for v in evaluation.get("obs_values", ["tumor"])),
            "--gene-annotation-h5ad", str(_resolve(params["gene_annotation_h5ad"], config_dir)),
        ]
        rscript = str(_resolve(params.get("rscript_executable"), config_dir) or common_rscript)
        standardize = [
            common_python, str(BENCHMARK_DIR / "scripts" / "standardize_spatial_r_methods.py"),
            "--method", implementation, "--outdir", str(outdir), "--obs", str(paths["obs_tsv"]),
            "--source-revision", revision, *profile_args,
        ]
        if implementation == "highspaclone":
            window_size, step = int(params.get("window_size", 101)), int(params.get("step", 50))
            native = [
                rscript, str(BENCHMARK_DIR / "scripts" / "run_highspaclone.R"),
                "--outdir", str(outdir), "--sample", sample_id,
                "--reference-values", ",".join(str(v) for v in params.get("reference_values", [])),
                "--window-size", str(window_size), "--step", str(step),
                "--k", str(int(params.get("k", 2))), "--lambda", str(float(params.get("lambda", 0.001))),
                "--min-avg-expression", str(float(params.get("min_avg_expression", 0.01))),
                "--min-gene-counts", str(float(params.get("min_gene_counts", 100))),
                "--chunk-size", str(int(params.get("chunk_size", 5000))),
            ]
            standardize += ["--window-size", str(window_size), "--step", str(step)]
        else:
            native = [
                rscript, str(BENCHMARK_DIR / "scripts" / "run_slidecna.R"), "--outdir", str(outdir),
                "--roll-mean-window", str(int(params.get("roll_mean_window", 101))),
                "--avg-bead-per-bin", str(int(params.get("avg_bead_per_bin", 12))),
                "--pos-k", str(float(params.get("pos_k", 55))), "--ex-k", str(float(params.get("ex_k", 1))),
            ]
        return [
            ("prepare", prepare), ("native_inference", native), ("standardize", standardize),
        ], provenance
    raise ValueError(f"Unknown adapter implementation for {method_id}: {implementation}")


def _write_state(run_root: Path, report: dict) -> None:
    summary = run_root / "summary"
    summary.mkdir(parents=True, exist_ok=True)
    write_json(summary / "run_report.json", report)
    method_rows = []
    for method_id, method in report.get("methods", {}).items():
        failed_stage = next((name for name, stage in method.get("stages", {}).items()
                             if stage.get("status") == "failed"), None)
        failed_resource = method.get("stages", {}).get(failed_stage, {}) if failed_stage else {}
        method_rows.append({
            "method_id": method_id, "implementation": method.get("implementation"),
            "comparison_tier": method.get("comparison_tier"),
            "support_class": method.get("support_class"), "status": method.get("status"),
            "failed_stage": failed_stage, "error": method.get("error"),
            "failed_exit_code": failed_resource.get("exit_code"),
            "failed_signal": failed_resource.get("signal"),
            "failed_wall_seconds": failed_resource.get("wall_seconds"),
            "failed_peak_pss_bytes": failed_resource.get("peak_pss_bytes"),
            "failed_peak_rss_bytes": failed_resource.get("peak_rss_bytes"),
            "method_dir": method.get("method_dir"), **method.get("output_stats", {}),
        })
    pd.DataFrame(method_rows).to_csv(summary / "method_status.tsv", sep="\t", index=False)
    pd.DataFrame(report.get("resources", [])).to_csv(summary / "resource_usage.tsv", sep="\t", index=False)
    pd.DataFrame(report.get("warnings", [])).to_csv(summary / "warning_summary.tsv", sep="\t", index=False)


def _merge_calls(run_root: Path, methods_cfg: dict) -> bool:
    matrices = []
    for method_id, method_cfg in methods_cfg.items():
        path = run_root / "methods" / str(method_cfg.get("result_name", method_id)) / "cell_calls.tsv"
        if not path.exists():
            continue
        frame = pd.read_csv(path, sep="\t")
        if {"cell_id", "cnv_call"}.issubset(frame):
            matrices.append(frame[["cell_id", "cnv_call"]].rename(columns={"cnv_call": method_id}))
    if not matrices:
        return False
    merged = matrices[0]
    for frame in matrices[1:]:
        merged = merged.merge(frame, on="cell_id", how="outer")
    summary = run_root / "summary"
    merged.to_csv(summary / "cell_call_matrix.tsv", sep="\t", index=False)
    counts = (merged.melt(id_vars="cell_id", var_name="method", value_name="cnv_call")
              .dropna(subset=["cnv_call"]).groupby(["method", "cnv_call"])
              .size().reset_index(name="n_cells"))
    counts.to_csv(summary / "call_counts.tsv", sep="\t", index=False)
    return True


def _nested_value(value: dict, dotted_key: str):
    current = value
    for key in dotted_key.split("."):
        if not isinstance(current, dict) or key not in current:
            return None
        current = current[key]
    return current


def _validate_setup(cfg: dict, run_root: Path, report: dict) -> dict:
    sample_id = str(cfg["sample_id"])
    sources = {
        "shared": run_root / "work" / "prepared" / f"{sample_id}.preparation.json",
        "starch": run_root / "methods" / "starch" / "input" / "preparation.json",
        "stmut_native": run_root / "methods" / "stmut_native" / "input" / "preparation.json",
        "stmut_panel200": run_root / "methods" / "stmut_panel200" / "input" / "preparation.json",
        "highspaclone": run_root / "methods" / "highspaclone" / "input" / "preparation.json",
        "slidecna": run_root / "methods" / "slidecna" / "input" / "preparation.json",
    }
    rows = []
    for source_name, expectations in cfg.get("setup_validation", {}).items():
        path = sources.get(source_name)
        data = json.loads(path.read_text()) if path is not None and path.exists() else {}
        for field, expected in expectations.items():
            observed = _nested_value(data, str(field))
            rows.append({
                "check": f"{source_name}.{field}",
                "expected": expected,
                "observed": observed,
                "passed": observed == expected,
                "source": str(path) if path is not None else "",
            })
    spatial_status = report.get("methods", {}).get("spatialinfercnv", {}).get("status")
    rows.append({
        "check": "phase1_excludes_spatialinfercnv",
        "expected": "deferred",
        "observed": spatial_status,
        "passed": spatial_status == "deferred",
        "source": "run_report.json",
    })
    table = pd.DataFrame(rows)
    output = run_root / "summary" / "setup_validation.tsv"
    table.to_csv(output, sep="\t", index=False)
    failed = int((~table["passed"]).sum()) if len(table) else 0
    return {
        "status": "ok" if failed == 0 else "failed",
        "n_checks": int(len(table)),
        "n_failed": failed,
        "path": str(output),
    }


def _append_run_index(results_dir: Path, sample_id: str, report: dict) -> None:
    path = results_dir / sample_id / "run_index.tsv"
    row = pd.DataFrame([{
        "run_id": report["run_id"], "phase": report["phase"],
        "started_at": report["started_at"], "finished_at": report.get("finished_at"),
        "status": report.get("status"), "config_sha256": report["config_sha256"],
        "input_sha256": report["input_sha256"], "run_root": report["run_root"],
    }])
    path.parent.mkdir(parents=True, exist_ok=True)
    row.to_csv(path, sep="\t", index=False, mode="a", header=not path.exists())


def _aggregate_resource(method_id: str, stages: list[dict]) -> dict | None:
    if not stages:
        return None
    return {
        "method_id": method_id, "phase": "method_total", "command": "(aggregate)",
        "started_at": stages[0]["started_at"], "finished_at": stages[-1]["finished_at"],
        "wall_seconds": sum(float(row["wall_seconds"]) for row in stages),
        "cpu_user_seconds": sum(float(row["cpu_user_seconds"]) for row in stages),
        "cpu_system_seconds": sum(float(row["cpu_system_seconds"]) for row in stages),
        "peak_pss_bytes": max(int(row["peak_pss_bytes"]) for row in stages),
        "peak_rss_bytes": max(int(row["peak_rss_bytes"]) for row in stages),
        "peak_process_count": max(int(row["peak_process_count"]) for row in stages),
        "pss_available": all(bool(row["pss_available"]) for row in stages),
        "sample_interval_seconds": stages[0]["sample_interval_seconds"],
        "exit_code": next((row["exit_code"] for row in stages if row["exit_code"] != 0), 0),
        "signal": next((row["signal"] for row in stages if row.get("signal") is not None), None),
        "status": "ok" if all(row["status"] == "ok" for row in stages) else "failed",
        "stdout_log": "", "stderr_log": "",
    }


def _record_warnings(report: dict, method_id: str, phase: str, warnings: Counter) -> None:
    for message, count in warnings.items():
        report["warnings"].append({
            "method_id": method_id, "phase": phase, "warning": message, "count": count,
        })


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--phase", choices=sorted(PHASES), default="phase1")
    parser.add_argument("--resume-run")
    parser.add_argument("--methods")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--skip-wes", action="store_true")
    parser.add_argument("--skip-plots", action="store_true")
    args = parser.parse_args()

    config_path = Path(args.config).expanduser().resolve()
    config_dir = config_path.parent
    cfg = yaml.safe_load(config_path.read_text())
    config_sha = _config_digest(cfg)
    sample_id = str(cfg["sample_id"])
    input_path = _resolve(cfg["input_path"], config_dir)
    if input_path is None or not input_path.exists():
        raise FileNotFoundError(f"Canonical benchmark input is missing: {input_path}")
    input_sha = sha256_file(input_path)
    adapter_checksums = _adapter_checksums()
    external_source_fingerprints = _external_source_fingerprints(cfg)
    auxiliary_input_checksums = _auxiliary_input_checksums(cfg, config_dir)
    results_dir = _resolve(cfg.get("results_dir", "./results"), config_dir)
    run_id = args.resume_run or _new_run_id(config_sha)
    run_root = _run_root(results_dir, sample_id, run_id)

    if args.resume_run:
        manifest_path = run_root / "run_manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Cannot resume; manifest is missing: {manifest_path}")
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("config_sha256") != config_sha or manifest.get("input_sha256") != input_sha:
            raise RuntimeError("Resume refused: configuration or canonical input checksum changed.")
        if manifest.get("adapter_checksums") != adapter_checksums:
            raise RuntimeError("Resume refused: benchmark adapter checksums changed.")
        if manifest.get("external_source_fingerprints") != external_source_fingerprints:
            raise RuntimeError("Resume refused: an external/local method source fingerprint changed.")
        if manifest.get("auxiliary_input_checksums") != auxiliary_input_checksums:
            raise RuntimeError("Resume refused: an auxiliary annotation/truth input checksum changed.")
        phase = str(manifest["phase"])
    else:
        phase = args.phase
        if run_root.exists():
            raise FileExistsError(f"Run directory already exists: {run_root}")
        run_root.mkdir(parents=True)

    logs_dir = run_root / "logs"
    logger = RunLogger(logs_dir / "runner.log")
    report_path = run_root / "summary" / "run_report.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {
        "run_id": run_id, "phase": phase, "run_root": str(run_root),
        "started_at": utc_now(), "status": "running", "config_sha256": config_sha,
        "input_path": str(input_path), "input_sha256": input_sha,
        "continue_on_error": bool(cfg.get("continue_on_error", True)),
        "host": {"hostname": socket.gethostname(), "platform": platform.platform(),
                 "python": sys.version, "logical_cpus": psutil.cpu_count(),
                 "physical_cpus": psutil.cpu_count(logical=False),
                 "memory_bytes": psutil.virtual_memory().total},
        "methods": {}, "resources": [], "warnings": [], "postprocessing": {},
    }
    resource_cfg = cfg.get("resources", {})
    affinity = resource_cfg.get("cpu_affinity", "0-23")
    thread_limit = int(resource_cfg.get("thread_limit", 4))
    interval = float(resource_cfg.get("sample_interval_seconds", 0.5))
    resolved_cfg = dict(cfg)
    resolved_cfg["_runtime"] = {
        "run_id": run_id,
        "run_root": str(run_root),
        "source_config": str(config_path),
        "config_dir": str(config_dir),
    }
    resolved_config_path = run_root / "config.resolved.yaml"
    if not args.resume_run:
        resolved_config_path.write_text(yaml.safe_dump(resolved_cfg, sort_keys=False))
        write_json(run_root / "run_manifest.json", {
            "run_id": run_id, "phase": phase, "config_sha256": config_sha,
            "input_sha256": input_sha, "input_path": str(input_path),
            "adapter_checksums": adapter_checksums,
            "external_source_fingerprints": external_source_fingerprints,
            "auxiliary_input_checksums": auxiliary_input_checksums,
            "resolved_config": str(resolved_config_path), "created_at": report["started_at"],
        })
    latest = results_dir / sample_id / "latest_run.txt"
    latest.parent.mkdir(parents=True, exist_ok=True)
    latest.write_text(run_id + "\n")
    _write_state(run_root, report)
    logger.emit(f"[run] id={run_id} phase={phase} root={run_root}")

    try:
        if report.get("preflight", {}).get("status") == "ok":
            logger.emit("[resume] preflight already completed; skipping")
        else:
            preflight, warnings = run_monitored(
                [str(_resolve(cfg.get("python_executable", sys.executable), config_dir)),
                 str(BENCHMARK_DIR / "scripts" / "check_method_dependencies.py"),
                 "--config", str(resolved_config_path)],
                cwd=BENCHMARK_DIR, env=_environment(run_root, "preflight", thread_limit),
                method_id="preflight", phase="dependencies", log_dir=logs_dir,
                logger=logger, cpu_affinity=affinity, sample_interval=interval,
            )
            report["resources"].append(preflight.to_dict())
            report["preflight"] = preflight.to_dict()
            _record_warnings(report, "preflight", "dependencies", warnings)
        _write_state(run_root, report)
        if args.preflight_only:
            report.update(status="preflight_complete", finished_at=utc_now())
            _write_state(run_root, report)
            _append_run_index(results_dir, sample_id, report)
            return 0

        shared = _shared_paths(run_root, sample_id)
        keys = ("input_h5ad", "counts_tsv", "obs_tsv", "var_tsv", "metadata")
        prepared_ok = all(shared[key].exists() for key in keys)
        if prepared_ok:
            _meta = json.loads(shared["metadata"].read_text())
            prepared_ok = _meta.get("input_sha256") == input_sha
        if not prepared_ok:
            preparation, warnings = run_monitored(
                _prepare_command(cfg, config_dir, run_root), cwd=BENCHMARK_DIR,
                env=_environment(run_root, "shared_preparation", thread_limit),
                method_id="shared_preparation", phase="prepare", log_dir=logs_dir,
                logger=logger, cpu_affinity=affinity, sample_interval=interval,
            )
            report["resources"].append(preparation.to_dict())
            report["shared_preparation"] = preparation.to_dict()
            _record_warnings(report, "shared_preparation", "prepare", warnings)
            _write_state(run_root, report)
            if preparation.exit_code != 0:
                raise RuntimeError("Shared input preparation failed; see persistent logs.")
        else:
            logger.emit("[resume] verified shared preparation; skipping")

        selected = ({v.strip() for v in args.methods.split(",") if v.strip()}
                    if args.methods else None)
        methods_cfg = cfg.get("methods", {})
        unknown = selected.difference(methods_cfg) if selected else set()
        if unknown:
            raise ValueError(f"Unknown methods requested: {sorted(unknown)}")
        for method_id, method_cfg in methods_cfg.items():
            if not bool(method_cfg.get("enabled", False)) or (selected and method_id not in selected):
                continue
            method_record = report["methods"].setdefault(method_id, {
                "implementation": method_cfg.get("adapter", method_id),
                "comparison_tier": method_cfg.get("comparison_tier"),
                "support_class": method_cfg.get("support_class"),
                "status": "pending", "error": None, "stages": {},
            })
            if phase not in _method_phases(method_cfg) and phase != "all":
                method_record["status"] = "deferred" if method_cfg.get("deferred") else "not_in_phase"
                method_record["error"] = method_cfg.get("deferred_reason")
                _write_state(run_root, report)
                continue
            completed_profile = Path(
                method_record.get(
                    "method_dir",
                    run_root / "methods" / str(method_cfg.get("result_name", method_id)),
                )
            ) / "gene_profile.tsv"
            if method_record.get("status") == "ok" and completed_profile.exists():
                logger.emit(f"[resume] {method_id} already completed with validated profile; skipping")
                continue
            if method_record.get("status") == "ok":
                logger.emit(f"[resume] {method_id} profile is missing; rerunning dependent stage")
                method_record["status"] = "pending"
            try:
                stages, provenance = _build_method_stages(method_id, method_cfg, cfg, config_dir, run_root)
                method_record.update(provenance)
            except Exception as exc:
                method_record.update(status="failed", error=f"configuration: {exc}")
                logger.emit(f"[error][{method_id}] {exc}", stream=sys.stderr)
                _write_state(run_root, report)
                if not report["continue_on_error"]:
                    raise
                continue

            resources = []
            failed = False
            for stage_name, command in stages:
                if phase == "setup" and stage_name != "prepare":
                    method_record["stages"].setdefault(stage_name, {"status": "not_run_setup_only"})
                    continue
                previous_stage = method_record["stages"].get(stage_name, {})
                if previous_stage.get("status") == "ok":
                    if _stage_artifacts_valid(
                        str(method_cfg.get("adapter", method_id)),
                        stage_name,
                        Path(method_record["method_dir"]),
                    ):
                        logger.emit(
                            f"[resume] {method_id}:{stage_name} already completed; skipping"
                        )
                        continue
                    logger.emit(
                        f"[resume] {method_id}:{stage_name} artifact validation failed; rerunning"
                    )
                try:
                    result, warnings = run_monitored(
                        command, cwd=BENCHMARK_DIR,
                        env=_environment(run_root, method_id, thread_limit),
                        method_id=method_id, phase=stage_name, log_dir=logs_dir,
                        logger=logger, cpu_affinity=affinity, sample_interval=interval,
                    )
                    result_dict = result.to_dict()
                except Exception as exc:
                    result_dict = {
                        "method_id": method_id, "phase": stage_name, "status": "failed",
                        "exit_code": 127, "signal": None, "error": str(exc),
                        "started_at": utc_now(), "finished_at": utc_now(), "wall_seconds": 0.0,
                        "cpu_user_seconds": 0.0, "cpu_system_seconds": 0.0,
                        "peak_pss_bytes": 0, "peak_rss_bytes": 0, "peak_process_count": 0,
                        "pss_available": False, "sample_interval_seconds": interval,
                        "command": " ".join(command), "stdout_log": "", "stderr_log": "",
                    }
                    warnings = Counter()
                    logger.emit(f"[error][{method_id}:{stage_name}] {exc}", stream=sys.stderr)
                method_record["stages"][stage_name] = result_dict
                report["resources"].append(result_dict)
                resources.append(result_dict)
                _record_warnings(report, method_id, stage_name, warnings)
                _write_state(run_root, report)
                if result_dict["status"] != "ok":
                    method_record.update(
                        status="failed",
                        error=f"stage={stage_name} exit={result_dict.get('exit_code')}; stderr={result_dict.get('stderr_log', '')}",
                    )
                    failed = True
                    break
            method_dir = Path(method_record.get("method_dir", run_root / "methods" / method_id))
            method_record["output_stats"] = _output_stats(method_dir)
            if phase == "setup" and not failed:
                method_record["status"] = "prepared" if "prepare" in method_record["stages"] else "not_run_setup_only"
            elif not failed:
                method_record["status"] = "ok" if (method_dir / "gene_profile.tsv").exists() else "failed"
                if method_record["status"] == "failed":
                    method_record["error"] = "Adapter exited successfully but gene_profile.tsv is missing."
            latest_stage_resources = [
                value for value in method_record["stages"].values()
                if "wall_seconds" in value
            ]
            aggregate = _aggregate_resource(method_id, latest_stage_resources)
            if aggregate:
                report["resources"] = [row for row in report["resources"]
                                       if not (row.get("method_id") == method_id and row.get("phase") == "method_total")]
                report["resources"].append(aggregate)
            _write_state(run_root, report)
            if failed and not report["continue_on_error"]:
                raise RuntimeError(method_record["error"])

        if phase == "setup":
            report["setup_validation"] = _validate_setup(cfg, run_root, report)
            _write_state(run_root, report)
        report["postprocessing"]["merged_calls_created"] = _merge_calls(run_root, methods_cfg)
        if phase != "setup":
            post_steps = []
            if bool(cfg.get("wes", {}).get("enabled", False)) and not args.skip_wes:
                post_steps.append(("wes", [str(_resolve(cfg.get("python_executable", sys.executable), config_dir)),
                    str(BENCHMARK_DIR / "scripts" / "evaluate_wes.py"), "--config", str(resolved_config_path)]))
            if bool(cfg.get("plots", {}).get("enabled", False)) and not args.skip_plots:
                post_steps.append(("plots", [str(_resolve(cfg.get("python_executable", sys.executable), config_dir)),
                    str(BENCHMARK_DIR / "scripts" / "plot_clone_results.py"), "--config", str(resolved_config_path)]))
            post_steps.append(("summary", [
                str(_resolve(cfg.get("python_executable", sys.executable), config_dir)),
                str(BENCHMARK_DIR / "scripts" / "summarize_run.py"),
                "--config", str(resolved_config_path),
            ]))
            for name, command in post_steps:
                result, warnings = run_monitored(
                    command, cwd=BENCHMARK_DIR, env=_environment(run_root, name, thread_limit),
                    method_id=name, phase="postprocess", log_dir=logs_dir,
                    logger=logger, cpu_affinity=affinity, sample_interval=interval,
                )
                report["resources"].append(result.to_dict())
                report["postprocessing"][name] = result.to_dict()
                _record_warnings(report, name, "postprocess", warnings)
                _write_state(run_root, report)

        failed_methods = [key for key, value in report["methods"].items() if value.get("status") == "failed"]
        validation_failed = report.get("setup_validation", {}).get("status") == "failed"
        report["status"] = "completed_with_failures" if (failed_methods or validation_failed) else (
            "setup_complete" if phase == "setup" else "complete"
        )
        report["failed_methods"] = failed_methods
        report["finished_at"] = utc_now()
        _write_state(run_root, report)
        _append_run_index(results_dir, sample_id, report)
        logger.emit(f"[run] finished status={report['status']} report={report_path}")
        return 0
    except Exception as exc:
        report.update(status="fatal", fatal_error=str(exc), finished_at=utc_now())
        _write_state(run_root, report)
        _append_run_index(results_dir, sample_id, report)
        logger.emit(f"[fatal] {exc}", stream=sys.stderr)
        return 1
    finally:
        logger.close()


if __name__ == "__main__":
    raise SystemExit(main())
