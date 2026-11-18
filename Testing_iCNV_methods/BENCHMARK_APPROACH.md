# CNV inference from iST data: method comparison — approach and adaptations

Sample: breast cancer patient 1, baseline (Xenium 5K targeted panel)
WES: matched tumour WES of the same patient (PureCN)

This benchmark compares InSituCNV against the other
CNV-inference tools that can be run on the same data, so a reader can see the
trade-offs (data reformatting, supervision, compute, retention) and each method's
agreement with WES. It does not rank methods or declare a winner. Quantitative
results live in `analysis/quantitative_comparison_cnv_methods_vs_WES.ipynb` and
its exports.

It separates three things that must not be conflated:

1. **Format adaptation** — file layout, identifiers, or coordinate representation
   changed so a method can read the data. Does not change inferred CNVs.
2. **Method configuration** — settings that can change the biological result
   (smoothing, clone count, reference cells, filtering). Kept at documented
   defaults unless explicitly declared as a separate sensitivity analysis.
3. **Evaluation configuration** — WES binning and thresholds, applied only after
   inference. Never changes any method's inferred CNVs.

## Shared design

### Shared input

The canonical input is the immutable
`../Breast_cancer_Xenium5K/01_InSituCNV/data/1105_BL.h5ad` — 19,413 cells ×
5,099 genes, integer counts in `layers["raw_counts"]`. The source h5ad is never
edited. Each run derives a private prepared copy under
`results/1105BL/runs/<run-id>/work/prepared/`:

- `1105BL.input.h5ad` — prepared AnnData;
- `1105BL.counts.tsv.gz` — genes × cells, from `raw_counts`;
- `1105BL.obs.tsv.gz`, `1105BL.var.tsv.gz` — cell / gene metadata. The source
  panel has gene symbols only, so preparation adds a `gene_ids` Ensembl column by
  mapping symbols through `maynard2020_3k.h5ad`
  (`benchmark_annotation.gene_annotation_h5ad`); 5,090 / 5,099 map, 9 recorded as
  unmapped in `preparation.json`.

A run-private `benchmark_status` annotation is derived once, **without WES**:
`cell_type_oct25 == "Epithelial"` → `tumor` (evaluation compartment; 6,056
cells), every non-epithelial type → `normal` (reference compartment; 13,357
cells). The common evaluation profile is the mean signal over `tumor` cells.

### Fair-comparison rules

- InSituCNV, infercnvpy and SpatialInferCNV use the non-epithelial cells as a
  known-normal reference (required inferCNV-style input, not a tuned parameter).
- CopyKAT-Python, CopyKAT-R and SCEVAN run unsupervised — no known-normal vector.
- STmut-hires receives expression clusters and cluster-level tumour/normal
  labels because its documented workflow requires them. Its optional bulk-DNA
  CNV input is omitted (supplying WES to one method would leak the truth).
- CPU affinity (`0-23`), a 4-thread limit, and output locations are the only
  computational settings changed. Method thread/process parameters are recorded.
- The common tumour profile is assembled after inference. The profile-selection
  label is not used to tune inference.

The comparison is fair at a shared gene-profile / WES endpoint. Methods are not
forced to identical internals — they keep their own assumptions, reference
strategies, filters, and native analysis units.

### Methods not included

- **CaSpER, Numbat, CONICSmat** — require full-transcript reads or allele
  frequencies that image-based ST does not provide.

## Standardized outputs

Every method that completes writes:

```text
gene_profile.tsv
gene  chromosome  start  end  CNV_value  [n_profile_cells | n_profile_units …]
```

`CNV_value` is centred so negative = relative loss, positive = relative gain. The
scale is method-specific, so WES evaluation emphasises rank / discrimination
(AUC, correlation) over absolute agreement.

Methods with native categorical calls also write `cell_calls.tsv`
(`cell_id  cnv_call  [native_call]  [clone_id]`). No clone label is fabricated
for a method that does not natively report one. STmut's supplied tumour/normal
labels are supervision and are not counted as predicted calls.

## How each method works and what was adapted

### InSituCNV
inferCNV-style expression residuals relative to known normal cells, genes ordered
along chromosomes and smoothed over a genomic window, then clustered.
**Config:** 60-gene window, step 10, `lfc_clip=4`, 100-neighbour expression
smoothing, non-epithelial reference. **Adaptation:** none — this is the native
method. The adapter reproduces the established notebook for this sample.

### infercnvpy
The `infercnvpy` package's `cnv.tl.infercnv` is the engine InSituCNV is built on:
inferCNV-style expression residuals relative to known-normal cells, ordered and
windowed along chromosomes. Run here through the same adapter
(`run_insitucnv.py --method infercnvpy --no-smoothing`) but with **infercnvpy's
own package defaults** — `window_size=100`, `step=10`, `lfc_clip=3`,
`dynamic_threshold=1.5`, chrX/chrY excluded — and no smoothing. The non-epithelial
reference is required input, not a tuned parameter.

### CopyKAT-Python
Official source `github.com/navinlabcode/copykat` (Python port, v1.0.0, "under
internal testing"). Infers large-scale aneuploidy from adjacent-gene expression;
estimates a normal baseline, smooths/segments, classifies cells aneuploid /
diploid. No spatial input. **Format adaptation:** common gene-by-cell integer
matrix passed as the raw matrix; native calls mapped `aneuploid→tumor`,
`diploid→normal`, else `unassigned`. Gene profile = mean of CopyKAT-Python's
on-disk gene-level CNA matrix over predeclared `tumor` cells. **Parameters:**
sample name and `n_cores=4` only; biological defaults retained.

### CopyKAT-R
Official source `github.com/navinlabcode/copykat`, pinned
`01924c09…`, CopyKAT 1.2.5. Same algorithm as above. **Format adaptation:**
gene-by-cell integer matrix as an R matrix; same label mapping. Gene profile =
row means of CopyKAT's `*_raw_results_gene_by_cell.txt` over `tumor` cells.
**Parameters:** sample name and `n.cores=4` only.

### SCEVAN
Official source `github.com/AntonioDeFalco/SCEVAN`, pinned `5a49b88a…`,
SCEVAN 1.0.3. Automatically separates malignant from non-malignant cells,
multichannel segmentation, subclone characterisation. **Format adaptation:**
gene-by-cell integer matrix as an R matrix; no coordinates, normals, cell types,
or WES. Native `tumor`/`normal` retained, removed cells → `unassigned`; native
subclone IDs kept. The standardizer accepts both `CNA_mtx` and `CNA_mtx_relat`
(the branch-specific object name when a non-malignant reference is inferred).
**Parameters:** `pipelineCNA()` defaults; only sample label and `par_cores=4`.

### STmut-hires
Official source `github.com/limin321/stmut-hires`, pinned `5ad72063…`,
stmut-hires 0.1.0. Groups neighbouring high-resolution barcodes until enough
expressed-gene support accrues, runs a CNVkit-based RNA→CNV workflow, smooths,
clusters. Requires pre-existing expression clusters and cluster-level
tumour/normal labels. **Format adaptation:** AnnData converted to a VisiumHD
input contract (`filtered_feature_bc_matrix.h5`, `Graph-Based.csv`,
`tissue_positions.parquet`, `annotate.csv`); reversible non-numeric `istcell_…`
barcodes so numeric Xenium IDs don't change type between the CSV and HDF5
readers; symbols mapped to Ensembl IDs via `maynard2020_3k.h5ad` (5,090/5,099
map; 9 unmapped genes recorded and dropped only from the STmut matrix). Gene
profile derives coordinates by matching the `.cdt` `NAME` symbol to the bundled
hg38 annotation. **Two runs:**
- `stmut_native` — unchanged native automatic KDE filtering (retains ≈ 128 /
  19,413 cells on this panel);
- `stmut_panel200` — documented `manual_cutoff=200` detected genes, chosen from
  the input distribution without WES (retains ≈ 15,046 cells). A declared
  panel-adapted sensitivity analysis, not the native-default outcome.

### SpatialInferCNV
Official source `github.com/aerickso/SpatialInferCNV`, pinned `b131e666…`,
R 4.1.2 + infercnv 1.10.0. Extends inferCNV-style CNV inference to barcoded
spatial observations; the documented original-ST workflow produces denoised
per-cell HMM states. **Format adaptation:** documented ≥ 500-counts-per-cell QC;
symbols → Ensembl from the prepared `var["gene_ids"]`, intersected with the repo gene-order
file; one sample annotation for every cell (no cell-type supervision); no
reference group; mitochondrial chromosome excluded. **Parameters:** user-guide
settings (`cutoff=0.1`, `cluster_by_groups=TRUE`, `denoise=TRUE`, `HMM=TRUE`,
`analysis_mode="cells"`, `HMM_report_by="cell"`). Run as a separate `--phase
spatial` job. **Run outcome:** the per-cell HMM completed (9,096 cells
passed the ≥ 500-count QC, ~5,156 epithelial) but inferCNV's optional Bayesian CNV
filter exhausted memory (~126 GiB) after ~10 h; `run_spatialinfercnv.R` tolerates
that late failure and the profile is built from the unfiltered HMM output. Kept in
the comparison with this computational caveat.

### highSpaClone
Official source `github.com/CZang409/highSpaClone`, pinned `78cf16f8…`,
highSpaClone 1.0.0. Citation: Zang C (2025). highSpaClone: Copy Number Alteration
Inference and Tumor Subclone Analysis for High-Resolution Spatial Transcriptomics.
R package version 1.0.0, https://github.com/CZang409/highSpaClone. Smooths
expression along the genome relative to reference cells and calls tumour cells and
subclones with a model that combines CNA profiles and spatial proximity.
**Format adaptation:** counts, cell coordinates and cell-type annotation as plain
files (`scripts/prepare_spatial_r_input.py`); built-in hg38 gene order; no Tangram
imputation (no matched scRNA-seq). **Parameters:** package defaults; reference =
the non-epithelial cell types.

### SlideCNA
Official source `github.com/dkzhang777/SlideCNA`, pinned `2ade0c63…`, SlideCNA
0.1.1. Designed for Slide-seq: smooths expression along the genome and groups cells
into spatio-molecular bins to boost the signal. **Format adaptation:** counts and
cell coordinates as plain files; each cell pre-labelled Malignant / Normal by the
benchmark tumour status, as SlideCNA requires. **Parameters:** package defaults.

## WES evaluation

The orchestrator's built-in check (`scripts/evaluate_wes.py`, written to
`summary/wes/`) uses fixed 10 Mb bins, `abs(seg.mean) >= 0.10` and a bin-size /
threshold sensitivity grid. (It still writes two historical
`wes_method_metrics_*` split TSVs keyed on the config's `comparison_tier` field;
those are not used by the notebook or this document.)

The **manuscript comparison** (`analysis/` notebook) applies the study's shared
two-stage framework used by the other WES validations:

- truth = PureCN `seg.mean`; symmetric loss / neutral / gain labels;
- granularities: **per gene** and **20 Mb bins** (≥ 5 panel genes per bin);
- WES threshold chosen to maximise mean gain/loss ROC-AUC (falls back to 0.10
  where a granularity has too few truth events); method threshold chosen to
  maximise mean F1;
- metrics: per-class + mean AUC, precision, recall, F1; 3-class confusion;
  Pearson / Spearman of the two continuous signals;
- each method scored on the genes/bins it retains — the strict all-method bin
  intersection is too small for stable per-class F1.

AUC and correlation are the scale-free summaries; fitted F1 is descriptive, not
out-of-sample. Both granularities are reported side by side.

**Profile accuracy is not the whole picture.** The WES comparison rates a
method's *mean* CNV profile over all 6,056 epithelial cells; it is not weighted
by how many cells contributed and says nothing about locating malignant cells in
the tissue (no ground truth here). The report therefore also reports **coverage**
— what fraction of the epithelial cells and panel genes each method retains
through its own QC (`1105BL__coverage`), a coverage-vs-WES-agreement scatter
per granularity (`1105BL__coverage_vs_accuracy_per_gene` /
`…_20Mb_bins`), and spatial maps of the retained vs QC-dropped
epithelial cells (`1105BL__spatial_coverage`). The per-cell input is
`analysis/data/cell_coverage.tsv.gz`, built by `scripts/export_cell_coverage.py`.

## Provenance and reproducibility

Each run has a unique immutable directory with `config.resolved.yaml`,
`run_manifest.json` (config + input + adapter + external-source checksums),
per-stage logs, process-tree runtime/memory samples, warning counts, and
standardized status/failure tables. `continue_on_error: true` proceeds past a
single method failure. `--resume-run` re-verifies all checksums and repeats only
failed / invalid stages; it refuses if any adapter file changed.

The quantitative notebook reads a snapshot in `analysis/data/` (each method's
`gene_profile.tsv`, `computational_resources.tsv`,
`method_adaptations_and_retention.tsv`, and `cell_coverage.tsv.gz` +
`cell_coverage_provenance.json`) instead of the `results/` tree. Both folders are
kept locally and are not in the repository (patient-derived).
