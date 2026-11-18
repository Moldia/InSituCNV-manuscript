#!/usr/bin/env python3
"""Report whether each configured CNV method can run without changing its model."""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

import pandas as pd
import yaml


BENCHMARK_DIR = Path(__file__).resolve().parents[1]


def _resolve(value, base: Path) -> Path | None:
    if value is None:
        return None
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def _revision(path: Path | None) -> str:
    if path is None or not path.exists():
        return "missing"
    try:
        result = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return result.stdout.strip() or "unknown"


def _run_check(command: list[str], *, env=None) -> tuple[bool, str]:
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=60,
            env=env,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return False, str(exc)
    detail = (result.stderr or result.stdout).strip().replace("\n", " | ")
    return result.returncode == 0, detail[:500]


def _r_package(executable: Path, package: str) -> tuple[bool, str]:
    return _run_check(
        [
            str(executable),
            "-e",
            (
                f"if (!requireNamespace('{package}', quietly=TRUE)) quit(status=2); "
                f"cat(as.character(packageVersion('{package}')))"
            ),
        ]
    )


def _python_imports(executable: Path, statement: str, *, env=None) -> tuple[bool, str]:
    return _run_check([str(executable), "-c", statement], env=env)


def _native_outputs(method: str, method_dir: Path) -> bool:
    if method in {"copykat", "copykat_r", "copykat_py"}:
        return bool(list(method_dir.glob("*copykat_prediction.txt"))) and bool(
            list(method_dir.glob("*CNA_raw_results_gene_by_cell.txt"))
        )
    if method == "spatialinfercnv":
        return bool(list((method_dir / "native").rglob("*pred_cnv_genes.dat")))
    if method == "stmut":
        return (method_dir / "native" / "tables" / "CNVs_OrganizedByGEcluster_UMIcount.cdt").exists()
    return False


def inspect(config_path: Path) -> Path:
    config_path = config_path.expanduser().resolve()
    cfg = yaml.safe_load(config_path.read_text())
    config_file_dir = config_path.parent
    runtime = cfg.get("_runtime", {})
    config_dir = (
        _resolve(runtime.get("config_dir"), config_file_dir)
        if runtime.get("config_dir")
        else config_file_dir
    )
    sample_id = str(cfg["sample_id"])
    results_dir = _resolve(cfg.get("results_dir", "./results"), config_dir)
    run_root = _resolve(runtime.get("run_root"), config_file_dir) if runtime.get("run_root") else None
    output_dir = run_root / "summary" if run_root else results_dir / sample_id / "summary"
    output_dir.mkdir(parents=True, exist_ok=True)
    python_check_env = os.environ.copy()
    cache_dir = output_dir / ".cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    python_check_env.setdefault("MPLCONFIGDIR", str(cache_dir / "matplotlib"))
    python_check_env.setdefault("XDG_CACHE_HOME", str(cache_dir))
    python_check_env.setdefault("NUMBA_CACHE_DIR", str(cache_dir / "numba"))
    python_check_env.setdefault("MPLBACKEND", "Agg")
    common_python = _resolve(cfg.get("python_executable", os.sys.executable), config_dir)
    common_rscript = _resolve(cfg.get("rscript_executable", "/usr/bin/Rscript"), config_dir)
    shared_window = cfg.get("shared_gene_window_size")

    rows = []
    for method, method_cfg in cfg.get("methods", {}).items():
        implementation = str(method_cfg.get("adapter", method))
        params = method_cfg.get("params", {})
        result_name = str(method_cfg.get("result_name", method))
        method_dir = (
            run_root / "methods" / result_name
            if run_root else results_dir / sample_id / result_name
        )
        source_dir = None
        executable = None
        dependency_ok = True
        dependency_detail = "not required"
        native_reusable = _native_outputs(implementation, method_dir)

        if method_cfg.get("command"):
            dependency_detail = "custom command configured; dependencies not introspected"
        elif not bool(method_cfg.get("run", True)):
            profile_setting = method_cfg.get("gene_profile")
            profile_path = _resolve(profile_setting, config_dir) if profile_setting else None
            dependency_ok = profile_path is not None and profile_path.exists()
            dependency_detail = "configured profile exists" if dependency_ok else "configured profile is missing"
        elif implementation in ("insitucnv", "infercnvpy"):
            executable = common_python
            env = python_check_env.copy()
            repository_root = BENCHMARK_DIR.parent
            env["PYTHONPATH"] = (
                str(repository_root)
                + os.pathsep
                + env.get("PYTHONPATH", "")
            )
            imports = (
                "import scanpy,infercnvpy,insitucnv"
                if implementation == "insitucnv"
                else "import scanpy,infercnvpy"
            )
            dependency_ok, dependency_detail = _python_imports(executable, imports, env=env)
            if dependency_ok and not dependency_detail:
                dependency_detail = f"{implementation} Python dependencies are available"
        elif implementation == "starch":
            source_dir = _resolve(params.get("starch_dir", "./external/STARCH"), config_dir)
            executable = common_python
            dependency_ok, dependency_detail = _python_imports(
                executable, "import anndata,hmmlearn,numpy,pandas,scipy,sklearn",
                env=python_check_env,
            )
            if dependency_ok and not dependency_detail:
                dependency_detail = "Python dependencies are available"
            dependency_ok = dependency_ok and source_dir is not None and (source_dir / "STARCH.py").exists()
            if source_dir is None or not (source_dir / "STARCH.py").exists():
                dependency_detail = "STARCH source checkout or STARCH.py is missing"
        elif implementation == "copykat_py":
            source_dir = _resolve(params.get("source_dir", "./external/Copykat_python"), config_dir)
            executable = _resolve(params.get("python_executable"), config_dir)
            if executable is None or not executable.exists():
                dependency_ok, dependency_detail = False, "configured CopyKAT-Python executable is missing"
            else:
                dependency_ok, dependency_detail = _python_imports(
                    executable,
                    "import copykat_py; print(getattr(copykat_py, '__version__', 'installed'))",
                    env=python_check_env,
                )
                if dependency_ok:
                    dependency_detail = f"CopyKAT-Python is available: {dependency_detail or 'installed'}"
            if source_dir is None or not source_dir.exists():
                dependency_ok = False
                dependency_detail = "official CopyKAT-Python source checkout is missing"
        elif implementation in {"copykat_r", "scevan", "spatialinfercnv", "highspaclone", "slidecna"}:
            default_source = {
                "copykat_r": "./external/copykat",
                "scevan": "./external/SCEVAN",
                "spatialinfercnv": "./external/SpatialInferCNV",
                "highspaclone": "./external/highSpaClone",
                "slidecna": "./external/SlideCNA",
            }[implementation]
            package = {"copykat_r": "copykat", "scevan": "SCEVAN", "spatialinfercnv": "infercnv",
                       "highspaclone": "highSpaClone", "slidecna": "SlideCNA"}[implementation]
            source_dir = _resolve(params.get("source_dir", default_source), config_dir)
            executable = _resolve(params.get("rscript_executable"), config_dir) or common_rscript
            if executable is None or not executable.exists():
                dependency_ok, dependency_detail = False, "configured Rscript executable is missing"
            else:
                dependency_ok, dependency_detail = _r_package(executable, package)
                if dependency_ok:
                    dependency_detail = f"R package {package} {dependency_detail} is available"
                elif not dependency_detail:
                    dependency_detail = f"R package {package} is not installed in {executable}"
            if source_dir is None or not source_dir.exists():
                dependency_ok = False
                dependency_detail = f"official {method} source checkout is missing"
            if implementation == "copykat_r" and bool(params.get("reuse_native_outputs", False)) and native_reusable:
                dependency_ok = True
                dependency_detail = "native CopyKAT output is reusable; package is not needed for standardization"
            if implementation == "spatialinfercnv":
                gene_order = _resolve(
                    params.get(
                        "gene_order_file",
                        "./external/SpatialInferCNV/UserGuide/UserGuideFiles/siCNV_GeneOrderFile.tsv",
                    ),
                    config_dir,
                )
                if gene_order is None or not gene_order.exists():
                    dependency_ok = False
                    dependency_detail = "official SpatialInferCNV gene-order file is missing"
        elif implementation == "stmut":
            source_dir = _resolve(params.get("source_dir", "./external/stmut-hires"), config_dir)
            executable = _resolve(params.get("python_executable"), config_dir)
            if executable is None or not executable.exists():
                dependency_ok, dependency_detail = False, "configured STmut-hires Python is missing"
            else:
                env = python_check_env.copy()
                environment_prefix = executable.parent.parent
                env["LD_LIBRARY_PATH"] = (
                    str(environment_prefix / "lib")
                    + os.pathsep
                    + env.get("LD_LIBRARY_PATH", "")
                )
                if source_dir is not None:
                    env["PYTHONPATH"] = str(source_dir / "src") + os.pathsep + env.get("PYTHONPATH", "")
                dependency_ok, dependency_detail = _python_imports(
                    executable,
                    "import cnvlib,pyarrow,wquantiles; import stmut_hires.main",
                    env=env,
                )
                if dependency_ok and not dependency_detail:
                    dependency_detail = "STmut-hires Python dependencies are available"
            if source_dir is None or not source_dir.exists():
                dependency_ok = False
                dependency_detail = "official stmut-hires source checkout is missing"
            gene_annotation_setting = params.get("gene_annotation_h5ad")
            if gene_annotation_setting:
                gene_annotation = _resolve(gene_annotation_setting, config_dir)
                if gene_annotation is None or not gene_annotation.exists():
                    dependency_ok = False
                    dependency_detail = "configured STmut Ensembl annotation h5ad is missing"
            if bool(params.get("reuse_native_outputs", False)) and native_reusable:
                dependency_ok = True
                dependency_detail = "native STmut-hires output is reusable"
        else:
            dependency_ok = False
            dependency_detail = "unknown built-in method and no custom command"

        parameter_policy = {
            "insitucnv": "configured InSituCNV pipeline baseline",
            "infercnvpy": "InSituCNV pipeline without expression smoothing (plain infercnvpy)",
            "starch": (
                "native automatic gene window"
                if shared_window is None
                else "configured matched-window sensitivity analysis"
            ),
            "copykat": "CopyKAT native biological defaults",
            "scevan": "SCEVAN pipelineCNA native biological defaults",
            "spatialinfercnv": "SpatialInferCNV original-ST per-cell HMM user-guide settings",
            "stmut": "STmut-hires native biological defaults; bulk CNV omitted",
            "copykat_py": "CopyKAT-Python v1.0.0 native biological defaults",
            "copykat_r": "CopyKAT-R native biological defaults",
            "highspaclone": "highSpaClone package defaults (built-in hg38 gene order, no imputation)",
            "slidecna": "SlideCNA README defaults (spatial + expression binning)",
        }.get(implementation, "custom")
        supervision = {
            "insitucnv": "known normal reference",
            "infercnvpy": "known normal reference",
            "starch": "known normal reference",
            "copykat": "unsupervised",
            "scevan": "unsupervised; no known normals supplied",
            "spatialinfercnv": "unsupervised; no reference group",
            "stmut": "method-required expression cluster and tumor/normal labels",
            "copykat_py": "unsupervised",
            "copykat_r": "unsupervised",
            "highspaclone": "known normal reference",
            "slidecna": "method-required tumor/normal labels (normal = reference)",
        }.get(implementation, "custom")
        actual_revision = _revision(source_dir)
        expected_value = params.get("expected_revision")
        expected_revision = str(expected_value) if expected_value else ""
        revision_matches = not expected_revision or actual_revision == expected_revision
        if not revision_matches:
            dependency_ok = False
            dependency_detail = (
                f"source revision {actual_revision} does not match pinned {expected_revision}"
            )
        rows.append(
            {
                "method": method,
                "implementation": implementation,
                "result_name": result_name,
                "enabled": bool(method_cfg.get("enabled", False)),
                "phases": ",".join(str(value) for value in method_cfg.get("phases", ["phase1"])),
                "deferred": bool(method_cfg.get("deferred", False)),
                "comparison_tier": method_cfg.get("comparison_tier", ""),
                "support_class": method_cfg.get("support_class", ""),
                "run": bool(method_cfg.get("run", True)),
                "runnable": bool(dependency_ok),
                "native_output_reusable": native_reusable,
                "parameter_policy": parameter_policy,
                "supervision": supervision,
                "wes_used_for_inference": False,
                "source_dir": str(source_dir) if source_dir is not None else "",
                "source_revision": actual_revision,
                "expected_revision": expected_revision,
                "revision_matches": revision_matches,
                "executable": str(executable) if executable is not None else "",
                "detail": dependency_detail,
            }
        )

    output_path = output_dir / "method_availability.tsv"
    pd.DataFrame(rows).to_csv(output_path, sep="\t", index=False)
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    output = inspect(Path(args.config))
    print(f"[preflight] {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
