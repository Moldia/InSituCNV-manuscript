#!/usr/bin/env python3
"""Create computational, adaptation, and failure summaries for one benchmark run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml


def _markdown_table(frame: pd.DataFrame) -> str:
    frame = frame.fillna("").astype(str)
    headers = list(frame.columns)
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for row in frame.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(value.replace("|", "\\|") for value in row) + " |")
    return "\n".join(lines)


def _metadata(method_dir: Path) -> dict:
    for name in ("method_metadata.json", "run_metadata.json"):
        path = method_dir / name
        if path.exists():
            return json.loads(path.read_text())
    path = method_dir / "method_metadata.tsv"
    if path.exists():
        frame = pd.read_csv(path, sep="\t", dtype=str)
        if {"key", "value"}.issubset(frame):
            return dict(zip(frame["key"], frame["value"]))
    return {}


def summarize(config_path: Path) -> Path:
    config_path = config_path.resolve()
    cfg = yaml.safe_load(config_path.read_text())
    runtime = cfg.get("_runtime", {})
    if not runtime.get("run_root"):
        raise ValueError("Run summary requires a run-scoped resolved config.")
    run_root = Path(runtime["run_root"]).resolve()
    summary = run_root / "summary"
    report = json.loads((summary / "run_report.json").read_text())
    methods_cfg = cfg.get("methods", {})

    adaptation_rows = []
    failure_rows = []
    for method_id, method_cfg in methods_cfg.items():
        record = report.get("methods", {}).get(method_id, {})
        method_dir = run_root / "methods" / str(method_cfg.get("result_name", method_id))
        metadata = _metadata(method_dir)
        preparation_path = method_dir / "input" / "preparation.json"
        preparation = json.loads(preparation_path.read_text()) if preparation_path.exists() else {}
        adaptation_rows.append({
            "method_id": method_id,
            "implementation": method_cfg.get("adapter", method_id),
            "comparison_tier": method_cfg.get("comparison_tier"),
            "support_class": method_cfg.get("support_class"),
            "status": record.get("status", "not_selected"),
            "format_or_parameter_changes": " | ".join(method_cfg.get("parameter_changes", [])),
            "n_input_cells": metadata.get("n_input_cells", preparation.get("n_cells_input")),
            "n_retained_cells": metadata.get(
                "n_retained_cells",
                preparation.get("n_cells_starch", preparation.get("n_cells_meeting_manual_cutoff")),
            ),
            "n_input_genes": metadata.get("n_input_genes", preparation.get("n_genes_input")),
            "n_profile_cells": metadata.get("n_profile_cells"),
            "n_profile_genes": metadata.get("n_profile_genes"),
            "manual_cutoff": preparation.get("manual_cutoff", metadata.get("manual_cutoff")),
            "native_gene_support_min_cells": preparation.get("native_gene_support_min_cells"),
            "n_genes_passing_native_support_filter": preparation.get("n_genes_passing_native_support_filter"),
        })
        if record.get("status") == "failed":
            failed_stage = next(
                ((name, value) for name, value in record.get("stages", {}).items()
                 if value.get("status") == "failed"),
                (None, {}),
            )
            name, stage = failed_stage
            failure_rows.append({
                "method_id": method_id, "failed_stage": name,
                "exit_code": stage.get("exit_code"), "signal": stage.get("signal"),
                "wall_seconds_before_failure": stage.get("wall_seconds"),
                "peak_pss_bytes": stage.get("peak_pss_bytes"),
                "peak_rss_bytes": stage.get("peak_rss_bytes"),
                "error": record.get("error"), "stdout_log": stage.get("stdout_log"),
                "stderr_log": stage.get("stderr_log"),
                **record.get("output_stats", {}),
            })
    adaptations = pd.DataFrame(adaptation_rows)
    adaptations.to_csv(summary / "method_adaptations_and_retention.tsv", sep="\t", index=False)
    pd.DataFrame(failure_rows).to_csv(summary / "failure_summary.tsv", sep="\t", index=False)

    resources = pd.DataFrame(report.get("resources", []))
    totals = resources[resources.get("phase", pd.Series(dtype=str)).eq("method_total")].copy()
    if len(totals):
        totals["wall_minutes"] = pd.to_numeric(totals["wall_seconds"]) / 60
        totals["peak_pss_gib"] = pd.to_numeric(totals["peak_pss_bytes"]) / 1024**3
        totals.to_csv(summary / "computational_resources.tsv", sep="\t", index=False)
        figure, axes = plt.subplots(1, 2, figsize=(max(8, len(totals) * 1.2), 4.5))
        axes[0].bar(totals["method_id"], totals["wall_minutes"], color="#4c78a8")
        axes[0].set_ylabel("Wall time (minutes)")
        axes[1].bar(totals["method_id"], totals["peak_pss_gib"], color="#f58518")
        axes[1].set_ylabel("Peak aggregate PSS (GiB)")
        for axis in axes:
            axis.tick_params(axis="x", rotation=45)
            axis.grid(axis="y", alpha=0.2)
        figure.tight_layout()
        for suffix in ("png", "pdf"):
            figure.savefig(summary / f"computational_resources.{suffix}", dpi=300, bbox_inches="tight")
        plt.close(figure)

    display_status = (
        "completed_with_failures"
        if any(row["status"] == "failed" for row in adaptation_rows)
        else "complete"
    )
    lines = [
        f"# Benchmark run {report['run_id']}", "",
        f"- Phase: `{report['phase']}`", f"- Status: `{display_status}`",
        f"- Canonical input SHA256: `{report['input_sha256']}`", "",
        "## Method status", "",
        _markdown_table(adaptations[["method_id", "comparison_tier", "support_class", "status"]]),
        "", "## Interpretation", "",
        "Platform-emulated methods are compatibility analyses, not claims of official Xenium support. "
        "STmut supplied tumor/normal labels are supervision and are not counted as predicted calls. "
        "WES was used only after inference.",
    ]
    if failure_rows:
        lines.extend(["", "## Failures", "", _markdown_table(pd.DataFrame(failure_rows))])
    output = summary / "RUN_SUMMARY.md"
    output.write_text("\n".join(lines) + "\n")
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    output = summarize(Path(args.config))
    print(f"[summary] {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
