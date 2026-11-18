#!/usr/bin/env python3
"""Evaluate standardized method gene profiles against WES PureCN segments."""

from __future__ import annotations

import argparse
import importlib.util
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "insitucnv-matplotlib"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VALIDATION_SOURCE = PROJECT_ROOT / "insitucnv" / "tl" / "quantitative_validation.py"
_spec = importlib.util.spec_from_file_location("insitucnv_quantitative_validation", VALIDATION_SOURCE)
if _spec is None or _spec.loader is None:
    raise ImportError(f"Could not load quantitative validation helpers from {VALIDATION_SOURCE}")
_validation = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_validation)
build_confusion_tables = _validation.build_confusion_tables
build_wes_insitu_comparison_table = _validation.build_wes_insitu_comparison_table
classify_symmetric = _validation.classify_symmetric
compute_validation_metrics = _validation.compute_validation_metrics
load_gene_cnv_values = _validation.load_gene_cnv_values
load_wes_segments = _validation.load_wes_segments
resolve_wes_sample_id = _validation.resolve_wes_sample_id
safe_auc = _validation.safe_auc
select_validation_thresholds = _validation.select_validation_thresholds


def _resolve_path(value: str, config_dir: Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (config_dir / path).resolve()


def _prediction_grid(
    metric_df: pd.DataFrame,
    truth_threshold: float,
    pred_min_threshold: float,
    pred_max_threshold: float,
) -> pd.DataFrame:
    truth = classify_symmetric(metric_df["wes_segmean"], truth_threshold)
    values = metric_df["method_value"].to_numpy(dtype=float)
    candidates = np.sort(np.unique(np.abs(values).round(6)))
    candidates = candidates[
        (candidates >= pred_min_threshold) & (candidates <= pred_max_threshold)
    ]
    if len(candidates) == 0:
        # A completely neutral method still has a well-defined (poor) result.
        candidates = np.asarray([pred_min_threshold], dtype=float)

    rows = []
    for threshold in candidates:
        pred = classify_symmetric(values, float(threshold))
        class_metrics = []
        row = {"method_threshold": float(threshold)}
        for class_value, suffix in ((1, "gain"), (-1, "loss")):
            tp = int(np.sum((truth == class_value) & (pred == class_value)))
            fp = int(np.sum((truth != class_value) & (pred == class_value)))
            fn = int(np.sum((truth == class_value) & (pred != class_value)))
            f1 = 0.0 if (2 * tp + fp + fn) == 0 else (2 * tp) / (2 * tp + fp + fn)
            row[f"f1_{suffix}"] = float(f1)
            class_metrics.append(f1)
        row["f1_mean"] = float(np.mean(class_metrics))
        row["accuracy_3class"] = float(np.mean(pred == truth))
        rows.append(row)
    return pd.DataFrame(rows).sort_values(
        ["f1_mean", "f1_gain", "f1_loss", "accuracy_3class"], ascending=False
    ).reset_index(drop=True)


def _select_thresholds(metric_df: pd.DataFrame, wes_cfg: dict):
    fixed_truth = wes_cfg.get("fixed_wes_threshold")
    if fixed_truth is None:
        return select_validation_thresholds(
            metric_df=metric_df,
            truth_col="wes_segmean",
            pred_col="method_value",
            truth_threshold_name="wes_threshold",
            pred_threshold_name="method_threshold",
            truth_min_threshold=float(wes_cfg.get("wes_min_threshold", 0.005)),
            pred_min_threshold=float(wes_cfg.get("method_min_threshold", 0.0001)),
            max_threshold=float(wes_cfg.get("max_threshold", 0.20)),
            min_events=int(wes_cfg.get("min_events", 5)),
        )

    truth_threshold = float(fixed_truth)
    truth = classify_symmetric(metric_df["wes_segmean"], truth_threshold)
    values = metric_df["method_value"].to_numpy(dtype=float)
    truth_grid = pd.DataFrame(
        [{
            "wes_threshold": truth_threshold,
            "auc_gain": safe_auc((truth == 1).astype(int), values),
            "auc_loss": safe_auc((truth == -1).astype(int), -values),
            "auc_mean": float(np.nanmean([
                safe_auc((truth == 1).astype(int), values),
                safe_auc((truth == -1).astype(int), -values),
            ])),
            "n_truth_gain": int(np.sum(truth == 1)),
            "n_truth_loss": int(np.sum(truth == -1)),
        }]
    )
    pred_grid = _prediction_grid(
        metric_df,
        truth_threshold=truth_threshold,
        pred_min_threshold=float(wes_cfg.get("method_min_threshold", 0.0001)),
        pred_max_threshold=float(wes_cfg.get("method_max_threshold", 1.0)),
    )
    return truth_threshold, float(pred_grid.iloc[0]["method_threshold"]), truth_grid, pred_grid


def _plot_metric_summary(metrics: pd.DataFrame, output_path: Path) -> None:
    columns = ["auc_mean", "precision_mean", "recall_mean", "f1_mean"]
    plot_df = metrics.set_index("method")[columns]
    ax = plot_df.plot.bar(figsize=(9, 4.8), ylim=(0, 1), rot=0)
    ax.set_ylabel("score")
    ax.set_title("CNV method agreement with WES")
    ax.grid(axis="y", alpha=0.2)
    ax.legend(loc="lower right", ncol=2)
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()


def _add_continuous_metrics(metrics: pd.DataFrame, comparison: pd.DataFrame) -> pd.DataFrame:
    metrics = metrics.copy()
    metrics["pearson_r"] = comparison["wes_segmean"].corr(
        comparison["method_value"], method="pearson"
    )
    metrics["spearman_r"] = comparison["wes_segmean"].corr(
        comparison["method_value"], method="spearman"
    )
    return metrics


def _evaluate_sensitivity(
    *,
    wes,
    profiles: dict[str, pd.DataFrame],
    wes_cfg: dict,
    output_dir: Path,
) -> None:
    sensitivity_cfg = wes_cfg.get("sensitivity", {})
    if not bool(sensitivity_cfg.get("enabled", False)) or not profiles:
        return

    bin_sizes = [int(value) for value in sensitivity_cfg.get(
        "bin_sizes_bp", [5_000_000, 10_000_000, 20_000_000]
    )]
    thresholds = [float(value) for value in sensitivity_cfg.get(
        "wes_thresholds", [0.05, 0.075, 0.10, 0.125, 0.15, 0.175, 0.20]
    )]
    min_events = int(sensitivity_cfg.get("min_truth_events_per_class", 10))
    min_genes = int(wes_cfg.get("min_genes_per_bin", 5))
    primary_bin_value = wes_cfg.get("bin_size_bp", 20_000_000)
    primary_bin = int(primary_bin_value) if primary_bin_value is not None else None
    primary_threshold = wes_cfg.get("fixed_wes_threshold")

    metric_rows = []
    support_rows = []
    for bin_size in bin_sizes:
        comparisons = {}
        for method, profile in profiles.items():
            comparison, _ = build_wes_insitu_comparison_table(
                wes=wes,
                insitu=profile,
                bin_size_bp=bin_size,
                min_genes_per_bin=min_genes,
            )
            if comparison.empty:
                continue
            comparisons[method] = comparison.rename(columns={"insitu_value": "method_value"})
        if not comparisons:
            continue

        key_columns = ["mode", "chr_num", "start", "end"]
        common_keys = set.intersection(
            *(
                set(map(tuple, frame[key_columns].itertuples(index=False, name=None)))
                for frame in comparisons.values()
            )
        )
        if not common_keys:
            continue
        key_frame = pd.DataFrame(sorted(common_keys), columns=key_columns)
        common = {
            method: frame.merge(key_frame, on=key_columns, how="inner", validate="one_to_one")
            .sort_values(key_columns)
            .reset_index(drop=True)
            for method, frame in comparisons.items()
        }
        truth_values = next(iter(common.values()))["wes_segmean"]
        bin_support = []
        for truth_threshold in thresholds:
            truth = classify_symmetric(truth_values, truth_threshold)
            n_gain = int(np.sum(truth == 1))
            n_loss = int(np.sum(truth == -1))
            n_neutral = int(np.sum(truth == 0))
            passes = n_gain >= min_events and n_loss >= min_events
            support = {
                "bin_size_bp": bin_size,
                "wes_threshold": truth_threshold,
                "n_common_bins": len(key_frame),
                "n_truth_gain": n_gain,
                "n_truth_neutral": n_neutral,
                "n_truth_loss": n_loss,
                "min_truth_events_per_class": min_events,
                "passes_min_event_support": passes,
                "is_primary_bin_size": primary_bin is not None and bin_size == primary_bin,
                "is_configured_primary_threshold": (
                    primary_bin is not None
                    and bin_size == primary_bin
                    and primary_threshold is not None
                    and np.isclose(truth_threshold, float(primary_threshold))
                ),
            }
            bin_support.append(support)

            for method, frame in common.items():
                values = frame["method_value"].to_numpy(dtype=float)
                auc_gain = safe_auc((truth == 1).astype(int), values)
                auc_loss = safe_auc((truth == -1).astype(int), -values)
                auc_values = np.asarray([auc_gain, auc_loss], dtype=float)
                auc_mean = float(np.nanmean(auc_values)) if np.any(np.isfinite(auc_values)) else np.nan
                pred_grid = _prediction_grid(
                    frame,
                    truth_threshold=truth_threshold,
                    pred_min_threshold=float(wes_cfg.get("method_min_threshold", 0.0001)),
                    pred_max_threshold=float(wes_cfg.get("method_max_threshold", 1.0)),
                )
                metric_rows.append(
                    {
                        "method": method,
                        "bin_size_bp": bin_size,
                        "wes_threshold": truth_threshold,
                        "n_common_bins": len(key_frame),
                        "n_truth_gain": n_gain,
                        "n_truth_neutral": n_neutral,
                        "n_truth_loss": n_loss,
                        "passes_min_event_support": passes,
                        "auc_gain": auc_gain,
                        "auc_loss": auc_loss,
                        "auc_mean": auc_mean,
                        "pearson_r": frame["wes_segmean"].corr(frame["method_value"], method="pearson"),
                        "spearman_r": frame["wes_segmean"].corr(frame["method_value"], method="spearman"),
                        "fitted_method_threshold": float(pred_grid.iloc[0]["method_threshold"]),
                        "fitted_f1_mean": float(pred_grid.iloc[0]["f1_mean"]),
                    }
                )
        eligible = [row["wes_threshold"] for row in bin_support if row["passes_min_event_support"]]
        selected = max(eligible) if eligible else None
        for row in bin_support:
            row["selected_by_event_support_rule"] = (
                selected is not None and np.isclose(row["wes_threshold"], selected)
            )
        support_rows.extend(bin_support)

    if not metric_rows:
        return
    metrics = pd.DataFrame(metric_rows)
    support = pd.DataFrame(support_rows)
    metrics.to_csv(output_dir / "wes_sensitivity_metrics.tsv", sep="\t", index=False)
    support.to_csv(output_dir / "wes_truth_event_support.tsv", sep="\t", index=False)

    unique_bins = sorted(metrics["bin_size_bp"].unique())
    fig, axes = plt.subplots(
        len(unique_bins), 1, figsize=(8.5, 3.2 * len(unique_bins)), squeeze=False
    )
    for ax, bin_size in zip(axes[:, 0], unique_bins):
        subset = metrics[metrics["bin_size_bp"] == bin_size]
        for method, method_df in subset.groupby("method", sort=True):
            ax.plot(method_df["wes_threshold"], method_df["auc_mean"], marker="o", label=method)
        unsupported = support[
            (support["bin_size_bp"] == bin_size) & ~support["passes_min_event_support"]
        ]["wes_threshold"]
        for threshold in unsupported:
            ax.axvline(threshold, color="#dddddd", linewidth=0.6, zorder=0)
        ax.set_ylim(0, 1)
        ax.set_title(f"{bin_size / 1_000_000:g} Mb common bins")
        ax.set_ylabel("mean gain/loss AUC")
        ax.grid(alpha=0.2)
        ax.legend(frameon=False, ncol=3)
    axes[-1, 0].set_xlabel("absolute WES seg.mean threshold")
    fig.tight_layout()
    fig.savefig(output_dir / "wes_threshold_bin_size_sensitivity.pdf", bbox_inches="tight")
    plt.close(fig)


def evaluate(config_path: Path) -> Path:
    config_path = Path(config_path).expanduser().resolve()
    cfg = yaml.safe_load(config_path.read_text())
    config_file_dir = config_path.parent
    runtime = cfg.get("_runtime", {})
    config_dir = (
        _resolve_path(runtime["config_dir"], config_file_dir)
        if runtime.get("config_dir") else config_file_dir
    )
    wes_cfg = cfg.get("wes", {})
    if not bool(wes_cfg.get("enabled", False)):
        raise ValueError("WES evaluation is disabled in the benchmark config.")

    results_dir = _resolve_path(cfg.get("results_dir", "./results"), config_dir)
    sample_id = str(cfg["sample_id"])
    run_root = (
        _resolve_path(runtime["run_root"], config_file_dir)
        if runtime.get("run_root") else None
    )
    output_dir = (
        run_root / "summary" / "wes"
        if run_root else results_dir / sample_id / "summary" / "wes"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    wes_path = _resolve_path(wes_cfg["path"], config_dir)
    if not wes_path.exists():
        raise FileNotFoundError(f"WES file not found: {wes_path}")
    wes_sample_id = wes_cfg.get("sample_id") or resolve_wes_sample_id(sample_id, wes_path)
    wes = load_wes_segments(wes_path, wes_sample_id)
    if not wes:
        raise ValueError(f"No WES segments found for sample_id={wes_sample_id!r}.")

    metric_frames = []
    truth_grid_frames = []
    pred_grid_frames = []
    profile_status = []
    comparison_frames = {}
    profile_frames = {}
    for method, method_cfg in cfg.get("methods", {}).items():
        if not bool(method_cfg.get("enabled", False)):
            continue
        profile_setting = method_cfg.get("gene_profile")
        result_name = str(method_cfg.get("result_name", method))
        profile_path = (
            _resolve_path(profile_setting, config_dir)
            if profile_setting
            else (
                run_root / "methods" / result_name / "gene_profile.tsv"
                if run_root else results_dir / sample_id / result_name / "gene_profile.tsv"
            )
        )
        if not profile_path.exists():
            profile_status.append({
                "method": method, "status": "missing", "path": str(profile_path),
                "comparison_tier": method_cfg.get("comparison_tier"),
                "support_class": method_cfg.get("support_class"),
            })
            continue

        profile = load_gene_cnv_values(profile_path, value_col="CNV_value")
        profile_frames[method] = profile
        comparison, _ = build_wes_insitu_comparison_table(
            wes=wes,
            insitu=profile,
            bin_size_bp=wes_cfg.get("bin_size_bp", 20_000_000),
            min_genes_per_bin=int(wes_cfg.get("min_genes_per_bin", 5)),
        )
        if comparison.empty:
            profile_status.append({"method": method, "status": "no_overlap", "path": str(profile_path)})
            continue
        comparison = comparison.rename(columns={"insitu_value": "method_value"})
        comparison_frames[method] = comparison.copy()
        truth_thr, pred_thr, truth_grid, pred_grid = _select_thresholds(comparison, wes_cfg)
        metrics, truth_labels, pred_labels = compute_validation_metrics(
            metric_df=comparison,
            truth_thr=truth_thr,
            pred_thr=pred_thr,
            truth_col="wes_segmean",
            pred_col="method_value",
            metadata={
                "sample_id": sample_id,
                "wes_sample_id": wes_sample_id,
                "method": method,
                "profile_path": str(profile_path),
                "bin_size_bp": wes_cfg.get("bin_size_bp", 20_000_000),
            },
        )
        metrics = metrics.rename(columns={
            "truth_threshold": "wes_threshold",
            "pred_threshold": "method_threshold",
        })
        metrics["n_truth_gain"] = int(np.sum(truth_labels == 1))
        metrics["n_truth_neutral"] = int(np.sum(truth_labels == 0))
        metrics["n_truth_loss"] = int(np.sum(truth_labels == -1))
        metrics = _add_continuous_metrics(metrics, comparison)
        metrics["comparison_tier"] = method_cfg.get("comparison_tier", "unspecified")
        metrics["support_class"] = method_cfg.get("support_class", "unspecified")
        comparison = comparison.copy()
        comparison["truth"] = truth_labels
        comparison["pred"] = pred_labels
        comparison.to_csv(output_dir / f"{method}__comparison_rows.tsv", sep="\t", index=False)
        counts, row_pct = build_confusion_tables(truth_labels, pred_labels)
        counts.to_csv(output_dir / f"{method}__confusion_counts.tsv", sep="\t")
        row_pct.to_csv(output_dir / f"{method}__confusion_proportions.tsv", sep="\t")

        truth_grid["method"] = method
        pred_grid["method"] = method
        metric_frames.append(metrics)
        truth_grid_frames.append(truth_grid)
        pred_grid_frames.append(pred_grid)
        profile_status.append({
            "method": method,
            "status": "evaluated",
            "path": str(profile_path),
            "n_available_bins": int(len(comparison)),
            "comparison_tier": method_cfg.get("comparison_tier"),
            "support_class": method_cfg.get("support_class"),
        })

    if not metric_frames:
        raise ValueError("No enabled method had an evaluable gene_profile.tsv.")

    metrics = pd.concat(metric_frames, ignore_index=True)
    truth_grids = pd.concat(truth_grid_frames, ignore_index=True)
    pred_grids = pd.concat(pred_grid_frames, ignore_index=True)
    metrics.to_csv(output_dir / "wes_method_metrics.tsv", sep="\t", index=False)
    truth_grids.to_csv(output_dir / "wes_threshold_auc_grid.tsv", sep="\t", index=False)
    pred_grids.to_csv(output_dir / "method_threshold_f1_grid.tsv", sep="\t", index=False)
    _plot_metric_summary(metrics, output_dir / "wes_method_metrics.pdf")

    # The all-available table above measures every method on all bins it can
    # cover. This second table restricts every method to the exact same genomic
    # rows, preventing different gene coverage from changing the test set.
    key_columns = ["mode", "chr_num", "start", "end"]
    common_keys = set.intersection(
        *(
            set(map(tuple, frame[key_columns].itertuples(index=False, name=None)))
            for frame in comparison_frames.values()
        )
    )
    if not common_keys:
        raise ValueError("Enabled method profiles have no common WES comparison bins.")
    common_key_df = pd.DataFrame(sorted(common_keys), columns=key_columns)
    common_metric_frames = []
    common_rows = []
    for method, comparison in comparison_frames.items():
        common = comparison.merge(common_key_df, on=key_columns, how="inner", validate="one_to_one")
        common = common.sort_values(key_columns).reset_index(drop=True)
        truth_thr, pred_thr, _, _ = _select_thresholds(common, wes_cfg)
        common_metrics, truth_labels, pred_labels = compute_validation_metrics(
            metric_df=common,
            truth_thr=truth_thr,
            pred_thr=pred_thr,
            truth_col="wes_segmean",
            pred_col="method_value",
            metadata={
                "sample_id": sample_id,
                "wes_sample_id": wes_sample_id,
                "method": method,
                "comparison_set": "common_bins",
                "bin_size_bp": wes_cfg.get("bin_size_bp", 20_000_000),
            },
        )
        common_metrics = common_metrics.rename(columns={
            "truth_threshold": "wes_threshold",
            "pred_threshold": "method_threshold",
        })
        common_metrics["n_truth_gain"] = int(np.sum(truth_labels == 1))
        common_metrics["n_truth_neutral"] = int(np.sum(truth_labels == 0))
        common_metrics["n_truth_loss"] = int(np.sum(truth_labels == -1))
        common_metrics = _add_continuous_metrics(common_metrics, common)
        method_cfg = cfg.get("methods", {}).get(method, {})
        common_metrics["comparison_tier"] = method_cfg.get("comparison_tier", "unspecified")
        common_metrics["support_class"] = method_cfg.get("support_class", "unspecified")
        common_metric_frames.append(common_metrics)
        common = common.copy()
        common.insert(0, "method", method)
        common["truth"] = truth_labels
        common["pred"] = pred_labels
        common_rows.append(common)

    common_metrics = pd.concat(common_metric_frames, ignore_index=True)
    common_rows_df = pd.concat(common_rows, ignore_index=True)
    common_metrics.to_csv(
        output_dir / "wes_method_metrics_common_bins.tsv", sep="\t", index=False
    )
    common_metrics.loc[
        common_metrics["comparison_tier"].eq("xenium_relevant")
    ].to_csv(output_dir / "wes_method_metrics_xenium_relevant.tsv", sep="\t", index=False)
    common_metrics.loc[
        common_metrics["comparison_tier"].eq("compatibility")
    ].to_csv(output_dir / "wes_method_metrics_compatibility.tsv", sep="\t", index=False)
    common_rows_df.to_csv(
        output_dir / "common_bin_method_values.tsv", sep="\t", index=False
    )
    _plot_metric_summary(
        common_metrics, output_dir / "wes_method_metrics_common_bins.pdf"
    )

    status_df = pd.DataFrame(profile_status)
    status_df["n_common_bins"] = status_df["status"].map(
        lambda value: len(common_key_df) if value == "evaluated" else np.nan
    )
    status_df.to_csv(output_dir / "method_profile_status.tsv", sep="\t", index=False)
    _evaluate_sensitivity(
        wes=wes,
        profiles=profile_frames,
        wes_cfg=wes_cfg,
        output_dir=output_dir,
    )
    return output_dir / "wes_method_metrics.tsv"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    output = evaluate(Path(args.config))
    print(f"[wes] done: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
