# Methods and parameters

One paragraph per method: how it infers CNVs, the parameters that matter for a
CNV comparison (window size, filtering thresholds, references), and how the data
were put into the method's input format. Companion to
`BENCHMARK_APPROACH.md`; exact per-run values are in each run's
`summary/` and `methods/<m>/*metadata.json`.

Shared input to every method: the same 19,413-cell × 5,099-gene panel,
integer counts. `benchmark_status` (Epithelial → `tumor` / evaluation
compartment; all other types → `normal` / reference compartment) is derived
without WES.

Every method's `n_profile_cells` / `n_profile_genes` are also reported in the
quantitative notebook as **tissue-coverage fractions** (of the 6,056 epithelial
cells and 5,099 panel genes) plus spatial maps of the retained cells — a method
can match WES on the mean profile while covering only a small patch of the
section. Note for STmut-hires: it works on spatially merged units, so its
`n_profile_cells` counts every cell in a tumour-status unit (stromal neighbours
included); the coverage figures count only the epithelial ones.

---

## InSituCNV

**How it infers CNVs.** inferCNV-style method built on `infercnvpy`. Counts are
library-size normalised, then each cell's expression is replaced by a
nearest-neighbour–weighted average of its neighbours (`icv.tl.smooth_data_for_cnv`,
connectivity smoothing — the step that adapts inferCNV to sparse iST data),
re-normalised and log-transformed. Genes are ordered along chromosomes; a moving
average over a fixed gene window, taken relative to the mean of known-normal
cells and clipped, gives the per-cell CNV signal. The signal is PCA→kNN→Leiden
clustered into CNV clones. The tumour profile is the mean gene-level CNV over
`benchmark_status == tumor` cells.

**Key parameters (as configured here).** gene window **60**, step **10**,
`lfc_clip` **4**, smoothing `n_neighbors` **100**, reference = the eight
non-epithelial `cell_type_oct25` categories, `target_sum` 10,000.

## infercnvpy

**How it infers CNVs.** The engine InSituCNV is built on: `infercnvpy.tl.infercnv`
— library-size normalise, log1p, order genes by position, moving average over a
gene window relative to a known-normal reference, clip. No expression smoothing,
no spatial term.

**Key parameters (as configured here).** Run with **infercnvpy's own package
defaults**: `window_size` **100**, `step` **10**, `lfc_clip` **3**,
`dynamic_threshold` **1.5**, chrX/chrY excluded — and no smoothing
(`run_insitucnv.py --method infercnvpy --no-smoothing`). The non-epithelial
reference cell types are required input, not a tuned parameter.

## CopyKAT-Python

Official port of CopyKAT, v1.0.0 (`external/Copykat_python`, "under internal
testing"), env `copykat-py`.

**How it infers CNVs.** Estimates a diploid baseline from the highest-confidence
cells, DLM-smooths and segments per-cell expression along the genome (Poisson-Gamma
windows), then classifies each defined cell as **aneuploid** or **diploid** by a
KS test against the baseline. Unsupervised — no reference supplied. The tumour
profile is the mean of CopyKAT's gene-by-cell CNA matrix over the predeclared
`tumor` cells that survived CopyKAT.

**Key parameters (package defaults).** `ngene_chr` 5, `min.gene.per.cell` 200,
`LOW.DR` 0.05, `UP.DR` 0.10, `win.size` **25** genes, `KS.cut` 0.10,
`distance` euclidean, `genome` hg20, `id_type` symbol. Only `sam_name` and
`n_cores` (4) are set. Cell calls are mapped `aneuploid→tumor`, `diploid→normal`,
else `unassigned`.

## CopyKAT-R

Original CopyKAT, R package 1.2.5 (`external/copykat`), env `cnv-r-methods`.
Same algorithm and the **same defaults** as CopyKAT-Python above
(`ngene.chr=5, min.gene.per.cell=200, LOW.DR=0.05, UP.DR=0.1, win.size=25,
KS.cut=0.1, distance="euclidean", genome="hg20"`); only `sam.name` and
`n.cores=4` are set.

## SCEVAN

R package 1.0.3 (`external/SCEVAN`), env `cnv-r-methods`.

**How it infers CNVs.** From a raw count matrix, automatically identifies a
confident normal-cell set, builds a synthetic baseline, applies multi-channel
(VegaMC) joint segmentation to get relative CNA per gene per cell, classifies
malignant vs non-malignant, and resolves subclones. Unsupervised; no
known-normals supplied.

**Key parameters (package defaults).** `beta_vega` **0.5** (segmentation
coarseness), `SUBCLONES=TRUE`, `ngenes_chr` 5, `perc_genes` 10 %,
`organism="human"`, `SCEVANsignatures=TRUE`. `pipelineCNA()` is called with only
`sample`, `output_dir` and `par_cores=4`. The standardizer accepts either native
object name (`CNA_mtx` / `CNA_mtx_relat`).

## STmut-hires (default) and (manual-cutoff200)

`external/stmut-hires`, rev `5ad72063`, env `stmut-hires`. A spatial CNV tool
designed for VisiumHD / Atera; the AnnData is reshaped into its VisiumHD input
contract (below).

**How it infers CNVs.** Groups neighbouring high-resolution spatial barcodes
until each group has enough detected genes, runs a CNVkit-based RNA→CNV workflow
per group against cluster-level normal references, smooths the per-bin log-ratios,
and clusters the spatial analysis units. Requires pre-existing expression
clusters and cluster-level tumour/normal labels (supplied from `cell_type_oct25`
— supervision, not counted as predicted calls).

**Key defaults.** grouping `cutoff` **1000** detected genes per grouped spot
(default), grouping `window` **100** nearest-neighbour spots (default). For the
per-cell low-count filter STmut-hires offers **two documented, mutually exclusive
modes** (its help text: *"You either set `--manual_cutoff` manually or provide
`--bw_method` to automatically predict a value"*): an explicit `manual_cutoff`
value, or automatic KDE valley detection (`bw_method` 0.1). `manual_cutoff`
defaults to `None`, which selects the automatic mode.

**Two runs — one per documented cell-filter mode:**

| run | cell-filter mode | cutoff | cells retained |
|---|---|---|---|
| `stmut_native` | automatic (KDE) | picks **≈ 1,133** detected genes | **128 / 19,413** |
| `stmut_panel200` | manual (`--manual_cutoff`) | **200** detected genes | **15,046 / 19,413** |

`manual_cutoff` is a documented parameter and the manual/automatic choice is
offered by the method itself. The panel-200 run is a **pre-declared** panel-adapted sensitivity analysis: this
targeted 5K panel has a median of 343 detected genes per cell, so the automatic
≈ 1,133 cutoff leaves too few cells to be usable; 200 was chosen from the input
distribution **without looking at WES**. Grouping cutoff (1000) and window (100)
are at their defaults in both runs.

**Input format.** `istcell_…` reversible barcodes (numeric-ID type bug), symbols
mapped to Ensembl via `maynard2020_3k.h5ad` (9
unmapped genes carry a blank shared `gene_ids` and are dropped by the adapter),
bulk-DNA CNV input omitted (would leak WES).

## SpatialInferCNV

`external/SpatialInferCNV`, rev `b131e666`, env `SpatialInferCNV`
(R 4.1.2 + inferCNV 1.10.0). The original-ST inferCNV workflow, run as a separate
`--phase spatial` job. Kept in the comparison **with a computational caveat** —
see "Run outcome" below.

**How it infers CNVs.** inferCNV applied to barcoded spatial observations:
expression residuals versus a reference, ordered and windowed along chromosomes,
denoised, then a 6-state Hidden Markov Model assigns a discrete CNV state per
gene per cell.

**Key parameters — SpatialInferCNV documented "original-ST per-cell" settings.**
QC ≥ **500 counts / cell**; `cutoff` **0.1** (min mean expression; inferCNV's 10x
recommendation), `analysis_mode="cells"`, `HMM=TRUE`, `HMM_report_by="cell"`,
`denoise=TRUE`, `cluster_by_groups=TRUE`, mitochondrial chromosome excluded, one
shared sample label (no cell-type supervision), **no reference group**. inferCNV
gene window is its default (**101 genes**).

`denoise`, `HMM` and `analysis_mode="cells"` are part of the SpatialInferCNV
user-guide workflow.

**Input format.** Xenium counts are supplied
through the original-ST count-matrix interface; symbols mapped to Ensembl
(`var["gene_ids"]`, added during shared preparation) and intersected with the
repository gene-order file.

**Run outcome.** The per-cell HMM step completed (9,096 / 19,413 cells
passed the ≥ 500-count QC; 5,156 of them epithelial). inferCNV's optional
post-hoc Bayesian-network CNV filter then exhausted memory (~126 GiB) after ~10 h;
the standardized profile is built from the completed unfiltered HMM output. The
adapter now tolerates a late inferCNV failure once the HMM output exists.

---

## highSpaClone

`external/highSpaClone`, rev `78cf16f8`, env `highspaclone`.

**How it infers CNVs.** Spatial CNA inference for high-resolution spatial
transcriptomics: expression is smoothed along the genome in gene windows,
expressed as a ratio to the reference cells, and tumour cells and subclones are
called by a model that combines the CNA profiles with spatial proximity
(`createObject` → `smooth_expr` → `FindTumor`).

**Key parameters (package defaults).** `min_avg_expression` **0.01**,
`min_gene_counts` **100**, `window_size` **101**, `step` **50**, `K` **2**,
`lambda` **0.001**, `chunk_size` 5,000 (computational); built-in hg38 gene order;
reference = the eight non-epithelial `cell_type_oct25` categories.

The tutorial's Tangram imputation is not used (no matched scRNA-seq).

**Tumour profile.** The tumour profile is log2 of the mean ratio over the
benchmark tumour cells; each gene takes the value of the nearest bin centre
(`scripts/standardize_spatial_r_methods.py`).

## SlideCNA

`external/SlideCNA`, rev `2ade0c63`, env `slidecna`.

**How it infers CNVs.** Designed for Slide-seq: expression is smoothed along the
genome and cells are grouped into spatio-molecular bins to boost the signal; CNA
scores are computed per bin relative to the normal cells.

**Key parameters (package defaults).** `spatial = TRUE`, `roll_mean_window`
**101**, `avg_bead_per_bin` **12**, `pos = TRUE`, `pos_k` **55**, `ex_k` **1**.

SlideCNA requires each cell to be labelled Malignant or Normal beforehand; the
label is the benchmark tumour status (cell type only).

**Tumour profile.** The tumour profile is the cell-weighted mean over the Malignant bins,
log2 (`scripts/standardize_spatial_r_methods.py`).

## Parameter summary

| Method | Settings |
|---|---|
| InSituCNV | window 60, step 10, `lfc_clip` 4, smoothing `n_neighbors` 100 |
| infercnvpy | package defaults (window 100, step 10, `lfc_clip` 3), no smoothing |
| CopyKAT-Python | package defaults |
| CopyKAT-R | package defaults |
| SCEVAN | package defaults |
| STmut-hires (default) | package defaults (automatic cell filter) |
| STmut-hires (manual-cutoff200) | package defaults, `--manual_cutoff` 200 |
| SpatialInferCNV | SpatialInferCNV user-guide workflow |
| highSpaClone | package defaults, no Tangram imputation |
| SlideCNA | package defaults, cells pre-labelled Malignant / Normal by tumour status |

All methods: thread/core count 4, CPU affinity 0–23, own output paths. No code
inside any external method checkout is modified.
